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
| `release/models/*.pt` *(optional)* | 10–12 MB each | TorchScript models at 720×1280, ready for Core ML conversion. Better as GitHub *Release* assets than in git |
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

## 4. Building the iPhone models

```bash
# on any machine with the cvpj environment
python src/s8_export_mobile.py --size 720 1280            # TorchScript + params.json + style codes
# on a Mac (Core ML conversion only runs on macOS/Linux): pip install coremltools
python src/s8_export_mobile.py --size 720 1280 --coreml   # adds release/models/*.mlpackage (fp16, iOS 17)
```

- The export checks every traced model against PyTorch on frames it was not traced with. The current export shows a difference of 0.
- Height and width must be multiples of 8.
- The Core ML models have a fixed input size. Export once per resolution you need.

**App side.** This is not written yet. Implement it in Swift and Metal:
1. Camera frame → `aesfa_<style>.mlpackage`.
2. Text boxes: Apple Vision `VNRecognizeTextRequest` gives boxes and strings. Use it in place of the RapidOCR used in research.
   - Run it every few frames, and track boxes in between.
   - The gate's readability score r compares the recognised text of the stylised crop with that of the original crop.
3. M2g: Lab conversion, Gaussian blur, stroke mask and feathering are all small per-box image operations. Write them as Metal or Accelerate (vImage) kernels.
4. `lai_step.mlpackage`, feeding back `o_t`, `h`, `c`.

**Speed: measured on an RTX 5060 laptop GPU, not on an iPhone**

| Step | Time per frame |
|---|---|
| AesFA, 720p fp16 | 54 ms |
| AesFA, 540p fp16 | 30 ms |
| Lai network, 1080p bf16 | ~200 ms |
| M2g | 22–43 ms on CPU |

Real-time on a phone therefore needs 540p–720p for AesFA and Lai. Measure on the device before committing to a resolution.

## 5. Retraining the Lai network on a bigger GPU

The current model was trained on an 8 GB GPU with bf16, 7-frame sequences, 192-pixel crops and 20k iterations. Its colours fade a little: about 14% less saturation, and the image differs from AesFA by 11.5 on average outside text boxes. The training script now has options for a more exact run.

```bash
# training data already exists in work/lai (else: python src/s7a_lai_data.py, ~2 h)
python src/s7b_lai_train.py --out work/lai/transformnet_v2.pth --precision fp32 \
    --seq 11 --crop 256 --bs 8 --iters 60000 --vgg-w 30 --lowfreq-w 10 --flow raft_large --workers 8
```

| option | report run | suggested | effect |
|---|---|---|---|
| `--precision` | bf16 | fp32 (or fp16) | fp32 is the most exact and needs about 1.7× the memory of bf16 |
| `--seq` | 7 | 11 (paper) | longer sequences train the long-term temporal loss better |
| `--crop` / `--bs` | 192 / 4 | 256 / 8 | more context per sample |
| `--iters` | 20 000 | 60 000–100 000 | the paper uses about 100k |
| `--vgg-w` | 10 | 30 | stronger perceptual term, keeps the style |
| `--lowfreq-w` | 0 | 10 | L1 between 8×-pooled output and input. It targets the colour fading directly |
| `--flow` | raft_small | raft_large | more exact occlusion masks in the loss (weights already cached) |

- Memory, measured with batch 2, 256 crop, 11 frames: fp32 3.1 GB, bf16/fp16 1.9 GB. Batch 8 in fp32 therefore needs roughly 12 GB, so use a GPU with 16 GB or more.
- Use `--resume` to continue after an interruption. A checkpoint is written every `--save-every` iterations.
- The run's configuration is stored inside the checkpoint.

**Evaluate the new model** against the current one, without overwriting anything:

```powershell
$env:LAI_CKPT = "work/lai/transformnet_v2.pth"
python src/s4_eval.py --variants T0_M0 T0_M2g T2_M2g L_M0 L_M2g --tag _lai_v2 --procs 1
```

Then export it with `python src/s8_export_mobile.py --lai-ckpt work/lai/transformnet_v2.pth`.
