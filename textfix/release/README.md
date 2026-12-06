# Text-readable, flicker-free street-scene style transfer — mobile release

Pipeline, per video frame:

```
camera frame I_t ──► AesFA (style baked in) ──► P_t
                 └─► text boxes + stroke masks (from I_t) ──► M2g text repair on P_t ──► P'_t
P'_t, O_{t-1}, I_t, I_{t-1}, LSTM state ──► Lai temporal network ──► O_t (shown)
```

The order matters: run the text repair **before** the Lai network, never after it.

## 1. What to put on GitHub

Make a **new repository** for this. The existing `cs180` repo is a course-website repo, and its `.gitignore` drops every `*.md`.

| Path | Size | Why it is needed |
|---|---|---|
| `src/*.py`, `run_all.py` | 0.3 MB | the full research pipeline (stylise, text repair, evaluation, training, export) |
| `styles/*.jpg`, `styles/SOURCES.md` | 4 MB | the 6 style paintings (all public domain, sources listed) |
| `release/README.md` (this file) | – | build instructions |
| `release/params.json` | 3 KB | **every parameter the phone code needs** (section 2) |
| `release/styles/style_codes.npz` | 58 KB | the baked AesFA style codes (section 3) |
| `release/models/transformnet.pth` | 12 MB | trained Lai temporal network (weights only) |
| AesFA code + `AesFA/ckpt/main.pth` | 38 MB | stylisation network. MIT licence (Sooyoung Kim, 2023): keep its `LICENSE` file, or link the authors' download instead of copying it |
| `release/models/*.pt`, `reference_pipeline.py`, `test_vectors/` | 84 MB + 29 MB | TorchScript models (`aesfa_<style>_720x1280.pt`, `lai_step_<H>x<W>.pt`), the reference pipeline and its expected outputs, for the iOS developer (section 4) |
| `.gitignore` | – | keeps the large folders below out |

**Do not upload:**
- `work/`: 30+ GB of cached frames, flows and Lai training data. It can all be regenerated.
- `datasets/`: Total-Text and COCO keep their own licences, so point to their official pages instead.
- The source street videos (`video/`) and `results/videos*`, which contain those videos: upload them only if you own the footage.
- `AesFA/vgg_normalised.pth` (80 MB): only needed for training. Link the [AdaIN release](https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0) instead.
- `logs/`.

Credit both upstream projects in your README. The Lai network is re-implemented from [fast_blind_video_consistency](https://github.com/phoenix104104/fast_blind_video_consistency), which is MIT-licensed.

## 2. Parameters to keep (all in `params.json`)

**AesFA**
- Input is RGB in [0,1].
- ImageNet mean/std normalisation is done *inside* the exported model.
- The style image is resized to 256 before encoding.

**M2g text repair** (per style)

| style | k | sig_rel | dil | fea |
|---|---|---|---|---|
| composition_vii | 2.0 | 0.15 | 1 | 1.0 |
| grande_jatte | 1.0 | 0.15 | 1 | 1.0 |
| great_wave | 1.5 | 0.15 | 1 | 1.0 |
| starry_night | 1.0 | 0.15 | 1 | 1.0 |
| the_scream | 0.5 | 0.15 | 2 | 1.0 |
| water_lilies | 0.5 | 0.15 | 2 | 1.0 |
| *generic (new style)* | 1.0 | 0.15 | 1 | 1.0 |

How the repair works:
- It changes only the Lab lightness L, inside the feathered stroke mask of each text box:
  - `L_new = Gauss(L_styl, σ) + k·(L_orig − Gauss(L_orig, σ))`, with `σ = max(0.8, sig_rel · text_height)`.
  - `L_out = (1−w)·L_styl + w·L_new`, with `w = feather(mask, dil, fea) · α`.
- `k` flips sign when the stylised text has the opposite polarity to the original.

**Gate** (decides how strongly α repairs each tracked text box)
- Settings, the same for every style: `enter 0.9, exit 1.0, floor 0.4, beta 0.6`.
- `r = 1 − NED(OCR(stylised crop), OCR(original crop))`.
- The gate switches on when r < enter and off when r > exit.
- `α = beta·α_prev + (1−beta)·target`, where `target = floor + (1−floor)·clip((exit − r)/exit, 0, 1)` while the gate is on.

**Stroke mask** (`src/strokes.py`, `eta_min 0.45`)
- Otsu threshold on the original L inside the text quad.
- Polarity comes from the border band.
- Falls back to an adaptive threshold when Otsu separates poorly.

**Lai network**
- Settings: nf 32, 5 residual blocks, ConvLSTM state of 128 channels at 1/4 resolution.
- On the first frame and after a scene cut: output = input, state = 0.

## 3. Why styles are "baked"

AesFA has a style encoder, plus a kernel predictor that turns the style code into convolution weights. Both depend only on the painting, not on the camera frame.

`src/s8_export_mobile.py`:
- Runs them once per style, giving two tensors of 1×128×3×3 per style.
- Freezes the result into one model per style (`aesfa_<style>.pt`).

The phone then runs only the content encoder and generator, with plain constant-weight convolutions. That is faster on the Neural Engine than computing convolution weights at run time. Switching style means loading a different model, which is about 10 MB, or 5 MB in fp16.

To add a new style:
1. Put the image in `styles/`.
2. Re-run the export.
3. Use the `generic` M2 parameters, or tune them with `src/s5_tune.py`.

## 4. For the iOS developer: start here

The app can be built now. The Lai network is still being retrained for 360p / 720p, but a retrained model is a **drop-in replacement**: same file name pattern, same inputs and outputs. Only `models/lai_step_<H>x<W>.pt` (and its `.mlpackage`) changes.

**Already in this folder**

| File | What it is |
|---|---|
| `models/aesfa_<style>_720x1280.pt` (6 styles) | AesFA with the style baked in. In: `image` (1,3,720,1280) RGB [0,1]. Out: stylised image, same shape |
| `models/lai_step_360x640.pt` | Lai at 360p, the recommended low-resolution mode. In: `p_t, o_prev, i_t, i_prev` (1,3,360,640) RGB [0,1], `h, c` (1,128,90,160). Out: `o_t, h, c` |
| `models/lai_step_720x1280.pt` | Lai at full 720p, for comparison. State is (1,128,180,320) |
| `params.json` | every parameter: M2g per style, gate, stroke mask, Lai, T2 |
| `reference_pipeline.py` | **the spec**: the whole per-frame pipeline in about 150 lines of Python, using only the files above |
| `test_vectors/` | 4 synthetic frames with three text signs: inputs, boxes, and expected AesFA / M2g / final outputs for Lai 360p, Lai 720p and T2 |

**Steps**
1. **Convert the models to Core ML.** On a Mac:
   ```bash
   pip install coremltools
   python src/s8_export_mobile.py --size 720 1280 --lai-size 360 640 --coreml
   ```
   This writes `.mlpackage` files: fp16, iOS 17, fixed input size.
2. **Port `reference_pipeline.py`**:
   - `PhonePipeline.stylise` → Core ML.
   - `repair` → Swift + Accelerate/Metal. Port `src/strokes.py: stroke_mask` and `src/methods.py: m2, Gate`; these are small per-box image operations.
   - `lai_step` (or `t2_step`) → Core ML + Metal. The text boxes come from Apple Vision (`VNRecognizeTextRequest`) instead of the test file.
3. **Check against `test_vectors/`.** Feed `common/input_<t>.png` with the boxes in `cases.json` and compare:
   - `common/aesfa_<t>.png` and `common/m2g_<t>.png`;
   - `<case>/final_<t>.png`.

   fp16 Core ML should agree within a few levels; the T2 case also depends on the optical flow used.
4. **Measure on the device.** Use Xcode's Core ML performance report. Target 30 fps.

**Rules that are easy to get wrong**
- Colour: models take **RGB** in [0,1], NCHW. Camera buffers are usually BGRA, so convert first.
- Order: AesFA → M2g → Lai. The text repair must run before Lai.
- Lai, first frame of a video and after a scene cut:
  - output = M2g frame;
  - `h = c = 0`;
  - don't call the network.
- Low-resolution Lai:
  - `O_t = P_t + upsample(o_low − p_low)`;
  - keep `o_low`, **not** `O_t`, as `o_prev` for the next frame;
  - downsample with area averaging, upsample bilinearly.
- Gate:
  - `r = 1 − NED(text read on the stylised crop, text read on the original crop)`;
  - one gate state per tracked text box, so keep box ids stable across frames;
  - Vision can run every few frames, reusing the last `r` in between.

**Speed: measured on an RTX 5060 laptop GPU, not on an iPhone**

| Step | Time per frame |
|---|---|
| AesFA, 720p fp16 | 54 ms |
| AesFA, 540p fp16 | 30 ms |
| Lai network, 1080p bf16 | ~200 ms |
| M2g | 22–43 ms on CPU |

Real-time on a phone therefore needs 540p–720p for AesFA and Lai. Measure on the device before committing to a resolution.

## 5. Choosing the temporal step: Lai or T2

Keep both in the app and compare them on the device. `params.json` → `temporal_alternatives`.

- **Lai** (`lai_step_<H>x<W>.pt`): no optical flow needed. Export it at a lower resolution than AesFA, e.g. `--size 720 1280 --lai-size 360 640`. Each frame:
  1. Shrink `P_t` and `I_t` to the Lai size.
  2. Run Lai.
  3. Upsample only the correction `o_low − p_low` and add it to the full-resolution `P_t`.
  4. Keep `o_low` for the next frame.

  Text sharpness comes from the full-resolution `P_t`. Lai can only change things coarser than its own pixel grid.
- **T2:** `O_t = a·warp(O_{t−1}) + (1−a)·P_t`, using optical flow between the original frames. On iPhone, Vision's `VNGenerateOpticalFlowRequest` provides it. Cheap, but it leaves ghosting on moving people.

## 6. Retraining

See the main `README.md`, section "Retrain the Lai temporal network (GPU server)": which files to copy, the commands for 360p and 720p, and the measured GPU memory.
