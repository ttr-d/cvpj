# LidarStylize: milestones 1–4

A starter iPhone app for porting `textfix` to real time. It shows the camera image and LiDAR depth, and
**reprojects the previous frame into the current one using depth plus the camera pose**. That replaces RAFT
(`s3a_flow.py`) for flow, warping and occlusion.

## Run it

1. Install **Xcode 16 or newer** from the App Store. Then point the command-line tools at it:
   `sudo xcode-select -s /Applications/Xcode.app`
2. Open `LidarStylize.xcodeproj`.
3. Select the **LidarStylize** target → *Signing & Capabilities*:
   - **Team:** your Apple ID (a free personal team works).
   - **Bundle Identifier:** change `com.example.LidarStylize` to something unique, such as `com.<yourname>.LidarStylize`.
4. Plug in an iPhone **with LiDAR** (12 Pro or later Pro models, or an iPad Pro), select it as the run destination, and press ⌘R.
   On first launch, trust the developer profile on the phone (*Settings → General → VPN & Device Management*).
   The Simulator won't work, because it has no camera or LiDAR.

## Style models (AesFA on Core ML)

The models aren't in git (about 5 MB each). Build them once from the repo root:

```bash
python -m venv --system-site-packages ios/tools/.venv && ios/tools/.venv/bin/pip install "coremltools>=8,<9"
ios/tools/.venv/bin/python ios/tools/export_coreml.py --check-vectors   # optional: compare with textfix/release/test_vectors
ios/tools/.venv/bin/python ios/tools/export_coreml.py --size 288 384 --tag-size   # 6 styles at the real-time size
ios/tools/.venv/bin/python ios/tools/export_coreml.py                   # 6 styles, 720×960 (slow, for comparison)
```

The script reuses `AesFABaked` from `textfix/src/s8_export_mobile.py` and the committed style codes. It produces
RGB image in / RGB image out at the camera's 4:3 aspect ratio. Xcode picks up everything in `Models/` automatically.

- **Check against the test vectors:** PyTorch matches DCT's `aesfa_<t>.png` exactly. Core ML fp16 is 0.4 levels
  off on average.
- **fp16 speckles:** run on the GPU or Neural Engine, fp16 leaves about 0.2 % of pixels more than 10 levels off,
  as scattered speckles. On the CPU, or with `--fp32`, the output matches.
  Compare on the phone with the **Compute** menu (Auto / ANE / GPU / CPU).

**Speed on an iPhone 17 Pro** (Great Wave, fp16, model time per frame, median of 20 after 3 warm-up runs):

| Input (H×W) | GPU | Neural Engine | Auto |
|---|---|---|---|
| 288×384 | **29 ms (~30 fps)** | 45 ms | — |
| 360×480 | 57 ms | 98 ms | — |
| 528×704 | 84 ms | not measured | — |
| 720×960 | 160 ms | 254 ms | 240 ms |

- The GPU is fastest at every size, and Auto picks the slower Neural Engine path, so the app defaults to
  **288×384 on the GPU**. Why the Neural Engine is slow is still open (likely ops that fall back to the CPU;
  Xcode's Core ML performance report on the device shows which).
- Text comes out unreadable at 288×384, but that's by design: M2g repairs text from the full-resolution camera image.
- No fp16 speckles were visible on the phone at any size.

**Style tab:**
- The stylized camera image. It runs only while this tab is selected.
- The model runs on its own queue. When it's slower than the camera, the stylized image updates less
  often, but the app never stalls.
- The readout shows `ms/frame` (model time) and `stylized fps`. The target is 30 fps, about 33 ms.

## Text repair (M2g)

Step 2 of the release pipeline (**AesFA → M2g → temporal**). AesFA at 288×384 turns text into unreadable texture;
M2g puts it back from the full-resolution camera image. It runs at the working resolution, 960×720, so text comes
out sharper than the stylised image around it.

Per stylised frame (`TextRepair.swift`, on its own queue, overlapping the next AesFA run):
1. Upsample the AesFA output to 960×720.
2. For each tracked text box:
   - **gate α** from the box's readability `r` (`M2g.Gate`, per box id);
   - **stroke mask** from the original frame's lightness inside the box (Otsu or adaptive threshold, then cleanup);
   - **M2g:** `L = Gauss(L_styl, σ) + k·(L_orig − Gauss(L_orig, σ))` inside the feathered mask, blended by α. Colour (a, b) is kept.

Text boxes (`TextTracker.swift`, a background queue, whenever the previous run has finished):
- **Vision** (`VNRecognizeTextRequest`, accurate) reads the original frame, and then the stylised one.
  `r = 1 − NED(stylised text, original text)`: low when the style made the text unreadable, which turns the gate on.
- **3D anchoring** replaces `s3b_tracks.propagate`. A new box's corners are lifted onto a plane fitted to the LiDAR
  depth inside it, then projected into every later frame with that frame's pose. Boxes stay put between OCR runs
  and keep their id, so each id keeps its own gate state.

The phone is held upright but the camera image is landscape, so text runs vertically in it. Vision is told the
orientation (`.right`), and M2g works on an upright view of the frame, so text heights mean what they did in Python.

**Checks on the Mac:**
```bash
ios/tools/.venv/bin/python ios/tools/check_m2g.py
```
This runs `M2g.swift` on `textfix/release/test_vectors` (4 frames, 3 signs, Great Wave). The stroke masks are
identical to `strokes.stroke_mask`, and the output is within 1 level of `common/m2g_<t>.png`. Also checked once
(not in a script):
- Vision on a test frame rotated the way the camera delivers it: it reads all three signs, and the boxes land on the
  right text.
- The rotated view: M2g still within 1 level.
- Lifting onto a tilted depth plane: corners on the plane, reprojecting to the same pixels.

**Differences from the Python reference, on purpose:**
- `L_orig` comes from the camera's luma (Y) plane, treated as a grey level. That avoids copying the RGB image back
  from the GPU. It is exact for grey pixels and close for coloured ones.
- Pixels outside the feathered mask are left as they are (Python converted the whole crop to Lab and back,
  which can move them by 1 level).
- `r` comes from Apple's OCR, not the research OCR, so the gate may switch at slightly different points.
- Vision detects the language itself (`automaticallyDetectsLanguage`). With its English-only default, Korean lines
  were not found at all, and "#원경" was read as "#÷Z".
- The NED behind `r` compares letters and digits of any script. `common.norm_text` keeps only a–z and 0–9, which
  turns Korean text into an empty string, so it always scored as perfectly readable and the gate never repaired it.
  English text gives the same NED as in Python.

**On the phone:** **Text fix** switches the repair off and on, to compare. **Boxes** draws the tracked boxes:

| Outline | Meaning |
|---|---|
| green | repaired |
| yellow | gate off: the stylised text already reads like the original |
| red | no usable stroke mask (too few or too many stroke pixels) |
| white | repair switched off |

The readout adds `text … ms` (M2g time per frame) and an `OCR …` line (time per run, boxes found, boxes without
depth, tracks, mean r).

The Debug build uses `-O` (project setting `SWIFT_OPTIMIZATION_LEVEL`). M2g is plain Swift loops, and on the Mac
`-Onone` made them several times slower.

## Temporal step: Lai

Step 3 of the release pipeline, after the text repair. It uses DCT's trained network
(`textfix/release/models/transformnet.pth`, the same weights as `lai_step_360x640.pt`). It runs at the camera's 4:3
shape instead of 16:9, because the network is fully convolutional.

```bash
ios/tools/.venv/bin/python ios/tools/export_lai.py --check-vectors   # optional: compare with test_vectors
ios/tools/.venv/bin/python ios/tools/export_lai.py                   # -> Models/Lai_720x960.mlpackage
```

- **Low-resolution mode is inside the model.** Lai runs at 360×480 on `p_low` (P'_t averaged 2×2) and the half-size
  camera frame. Only its correction is upsampled: `O_t = P'_t + upsample(o_low − p_low)`. The repaired text keeps its
  full-resolution detail.
- **State:** `o_low`, `i_low`, `h`, `c` come out of each prediction and go straight back in as the next frame's
  inputs (all float32, no conversion).
- **First frame:** output = P'_t, `o_prev = p_low`, state = 0. That also happens after a style change and after a
  gap of more than a second.
- **Checks:**
  - The same wrapper at 720×1280 is within 1 level of `test_vectors/great_wave_lai_360x640/final_<t>.png`.
  - At 720×960, Core ML is within 1 level of PyTorch over 6 chained frames.
- **On the phone:** the menu next to the toggles picks **Lai ANE** (default), **Lai GPU** or **No Lai**. On the
  Neural Engine, Lai can run while AesFA uses the GPU. The readout shows `Lai … ms/frame`.

## What you'll see

| Tab | Shows | What to check |
|---|---|---|
| **RGB** | Camera image (960×720 working resolution) | Fills the screen in portrait, not stretched |
| **Depth** | LiDAR depth, blue = near → red = 4 m | Smooth; objects have the right shapes |
| **Mix** | 50/50 blend of the two | Depth edges sit on object edges (alignment check) |
| **Warp** | Previous frame warped into the current one; magenta = occluded or unreliable | Looks like RGB; magenta appears at the edges you move toward and behind objects |
| **Err** | \|current − warped previous\| | **Mostly dark** while you move slowly around a still scene |
| **Err0** | \|current − previous\| with no motion compensation | Bright edges while moving. This is what warping removes. |

The HUD prints `mean |Δ| warp … · no warp …` (0–255 scale, over unoccluded pixels). Pan the phone slowly
across a still scene. **The warp number should be several times smaller than the no-warp number.** If it isn't, the
pose or intrinsics are wrong.

The *Smoothed depth* toggle switches to ARKit's time-smoothed depth (`smoothedSceneDepth`). It is usually more stable but lags behind fast motion.

## Files

| File | Role | Corresponds to |
|---|---|---|
| `Renderer.swift` | ARSession and per-frame Metal work, keeps the previous frame's RGB, depth and pose | `runner.py` loop |
| `Shaders.metal` → `ycbcrToRGB` | Camera YCbCr → RGB at half resolution | `imread` of the frame PNGs |
| `Shaders.metal` → `reproject` | Lift pixel with depth → move into previous camera → project; depth occlusion test | `s3a_flow.warp`, `s3a_flow.occlusion` |
| `Shaders.metal` → `displayFragment` | Debug views | `s3b_tracks.visualize` |
| `Stylizer.swift` | AesFA on Core ML, off the render loop | `s2_stylize.py` |
| `M2g.swift` | Stroke mask, M2g repair, gate, NED | `strokes.py`, `methods.m2`, `methods.Gate`, `common.ned` |
| `TextTracker.swift` | Vision OCR, readability r, boxes anchored in 3D | `s1_detect.py`, `s3b_tracks.py` |
| `TextRepair.swift` | Per-frame text repair, box outlines | `reference_pipeline.repair` |
| `AppState.swift`, `ContentView.swift` | UI | — |

The math, written out in `reproject`:
```
X      = z · K⁻¹ · [u, v, 1]                        (z = LiDAR depth, CV axes: y down, z forward)
X_prev = flip · T_prev⁻¹ · T_now · flip · X          (T = ARKit camera→world, flip = diag(1, −1, −1, 1))
p_prev = K_prev · X_prev / X_prev.z
occluded if: no depth | confidence < medium | outside frame | |depth_prev(p_prev) − X_prev.z| > 5 % + 2 cm
```

## Known limitations (expected at this stage)

- **Moving objects** (people, cars) smear and show up in *Err*, because reprojection assumes a still scene.
  The `T2` blending weight drops automatically where `err` is large, so this is partly handled already.
- **Depth is 256×192.** Thin structures and object edges are coarse. Depth is sampled with *nearest* on purpose
  (blending across an edge invents depths in mid-air). Next step: upsample the depth guided by the RGB image,
  reusing the M4 guided filter from `methods.py`.
- **Exposure changes** between frames show up as uniform error. That's harmless for checking alignment.
- Intrinsics are scaled from ARKit's full image (1920×1440) by a factor of exactly 0.5. Subpixel offsets are ignored.

## Next steps

The specification is `textfix/release/README.md` (section 4) and `textfix/release/reference_pipeline.py`.
Per frame: **AesFA → M2g → Lai**, in that order.

1. **Export the models to match the camera.** ARKit frames are 4:3 (1920×1440), while the default export is 16:9.
   On a Mac, from `textfix/`:
   ```bash
   python src/s8_export_mobile.py --size 720 960 --lai-size 360 480 --coreml
   ```
   Then drag the `.mlpackage` files into the Xcode project. They are git-ignored, so rebuild them from the `.pt` files.
   Check correctness against `test_vectors/` with the **default** 720×1280 export first, since the expected
   outputs were made at that size.
2. ~~**Stylize**~~: done (see "Style models" above): 288×384 on the GPU, ~30 fps.
3. ~~**Text boxes**~~ and 4. ~~**M2g repair**~~: done (see "Text repair" above). Still to measure on the phone:
   M2g ms per frame, OCR time, and how well boxes stay on the text while moving.
5. **Temporal step:** Lai is done (see "Temporal step: Lai" above). Still to do:
   - **T2**, using this app's reprojection as the flow. `errTex.r` is already `err / 255` from `methods.t2_alpha`,
     so `a = 0.6 · exp(−255 · err / 8)`, with `a = 0` where occluded.
   - **Per-frame reprojection** of the newest output, so motion looks smooth at 60 fps even when the model runs slower.
   The release README asks to keep both and compare them on the device.
