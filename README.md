# cvpj — readable text and less flicker in real-time street-scene style transfer

Street videos stylised with [AesFA](https://github.com/Sooyyoungg/AesFA) lose their text, and they flicker. This project adds two things on top of AesFA, without retraining it:

1. **M2g text repair:** restores the lightness detail of text strokes inside detected text boxes, with a readability gate.
2. **Lai temporal network:** a blind video temporal-consistency network (Lai et al., ECCV 2018), re-implemented and trained here. It runs after the repair and removes flicker without optical flow at inference time.

Results, on 6 styles × 6 street clips: `textfix/results/REPORT.md` (Chinese), and `textfix/results/lai/tables_lai.md`.
Mobile export, parameters and the iPhone plan: `textfix/release/README.md`.

## Layout

```
AesFA/                    upstream AesFA (unmodified, MIT) + pre-trained ckpt/main.pth
textfix/src/              pipeline: s1 clip selection … s6 report, s7 Lai data/train/report, s8 mobile export
textfix/styles/           6 public-domain style paintings (sources in SOURCES.md)
textfix/work/             best_params.json (tuned repair / gate parameters), clips.json (evaluation clips)
textfix/release/          params.json, baked style codes, trained Lai weights (models/transformnet.pth)
ios/LidarStylize/         iPhone app (ARKit + LiDAR + Metal), work in progress: see ios/LidarStylize/README.md
video/Street_View_Outdoor/   your input videos (*.mp4), not included
datasets/                 Total-Text, COCO val2017, not included
```

## Setup

```bash
conda create -n cvpj python=3.11 && conda activate cvpj      # 3.10-3.13 all work; results were made with 3.13
# PyTorch built for your CUDA version (https://pytorch.org/get-started/locally/), e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt          # or, on a training server, only: pip install -r requirements-train.txt
```

`requirements.txt` gives minimum versions. The exact versions the results were made with are listed next to them.

For training, also put `vgg_normalised.pth` into `AesFA/` (from the [AdaIN release](https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0), or copy it from a PC that has it).

**Offline server.** Training needs the RAFT optical-flow weights:
- `raft_large_C_T_SKHT_V2-ff5fadd5.pth` with `--flow raft_large`;
- `raft_small_C_T_V2-01064c6d.pth` with the default `--flow raft_small`.

Copy the file from a machine that has it; on Windows that is `%USERPROFILE%/.cache/torch/hub/checkpoints/`. Then either put it in the folder printed by `python -c "import torch; print(torch.hub.get_dir())"` followed by `/checkpoints/`, or pass `--raft-weights /path/to/the.pth`. Without it, the training script stops with a message naming the missing file.

## Use the trained model

```bash
cd textfix
python src/s8_export_mobile.py --size 720 1280 --lai-ckpt release/models/transformnet.pth   # TorchScript models + params.json
```

## Retrain the Lai temporal network (GPU server)

The network should be trained at the resolution the phone will use. AesFA's brush strokes are a fixed size in pixels, so a frame stylised at 360p looks different from a 1080p result scaled down.

The plan:
- fine-tune the current model (`release/models/transformnet.pth`) on data made at that resolution;
- reuse the synthetic COCO sequences, whose resolution doesn't matter.

### 1. Files to put on the server

| What | Where in the clone | Size | Source |
|---|---|---|---|
| this repository | `cvpj/` | 54 MB | `git clone https://github.com/ttr-d/cvpj.git` |
| AesFA weights `main.pth`, Lai weights `transformnet.pth` | already in the repo | – | – |
| `vgg_normalised.pth` | `cvpj/AesFA/vgg_normalised.pth` | 80 MB | [AdaIN release](https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0), or copy from your PC |
| street videos `*.mp4` | `cvpj/video/Street_View_Outdoor/` | 57 MB | copy from your PC (not on GitHub) |
| synthetic sequences `synth/` (with `index.json`) | `cvpj/textfix/work/lai/synth/` | 1.4 GB | copy from your PC `textfix/work/lai/synth` |
| RAFT-large weights | `~/.cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth` | 20 MB | downloaded automatically on first use; copy it there if the server is offline |

**More training videos (recommended).** Just put every video you have anywhere under `cvpj/video/`, for example the whole DSText V2 download with its scene folders. Nothing needs to be marked.

`s7a_lai_data.py` scans `video/` recursively:
- **The 6 evaluation videos** (listed in `work/clips.json`) contribute only the frames outside their evaluation clips.
- **Every other video** contributes its first `--max-extra-frames` (600) frames.
- **A file name seen twice** is used once.
- **The evaluation set itself** stays the 6 videos in `clips.json`, however many videos are in the folder.

Further options:
- `--extra-videos DIR ...` adds folders that are outside `video/`.
- `--styles-per-video 6` stylises each video with all 6 styles; the default is 3.

Use continuous handheld or driving shots. Leave out game or sports-broadcast footage with on-screen graphics or frequent cuts.

Disk: about 1.8 MB per frame at 360p with 3 styles, or about 3 MB with 6 styles; roughly 4× that at 720p. DSText is for research use: keep it on the server, not in this repository (`video/` is git-ignored).

**Not needed:** `work/lai/real` (11 GB). That is native-resolution data, used only to train a 1080p model. The 360p / 720p real data is generated on the server from the videos in step 2, in a few minutes.

### 2. Commands

```bash
git clone https://github.com/ttr-d/cvpj.git && cd cvpj
# copy the files from the table above, set up the environment (see Setup), then:
cd textfix

# --- 360p model ---
python src/s7a_lai_data.py --height 360                       # -> work/lai_360p/real
python src/s7b_lai_train.py --out work/lai/transformnet_360p.pth --real-dir work/lai_360p/real     --init release/models/transformnet.pth --iters 10000 --lr 5e-5     --precision fp32 --seq 11 --crop 256 --bs 8 --vgg-w 30 --lowfreq-w 10 --flow raft_large --workers 8

# --- 720p model ---
python src/s7a_lai_data.py --height 720                       # -> work/lai_720p/real
python src/s7b_lai_train.py --out work/lai/transformnet_720p.pth --real-dir work/lai_720p/real     --init release/models/transformnet.pth --iters 10000 --lr 5e-5     --precision fp32 --seq 11 --crop 384 --bs 4 --vgg-w 30 --lowfreq-w 10 --flow raft_large --workers 8
```

- Run long jobs inside `tmux` or with `nohup ... &`.
- If training stops, run the same command again with `--resume` added. A checkpoint is written every 1000 iterations.
- The loss log is `logs/s7b_lai_train_transformnet_360p.csv`:
  - `st` and `lt` (flicker) should fall;
  - `vgg` and `lowfreq` (style and colour) should not keep rising.
- To train from scratch instead of fine-tuning, leave out `--init` and use `--iters 60000 --lr 1e-4`.

**GPU memory.** Measured peak memory, 11-frame sequences. It grows about linearly with the batch size. If your GPU is too small, add `--grad-ckpt`: gradients are identical, it uses about 1/5 of the memory, and it is somewhat slower.

| setting | normal | with `--grad-ckpt` |
|---|---|---|
| fp32, crop 256 (360p), per sample | ~4.2 GB | ~0.8 GB |
| fp32, crop 384 (720p), per sample | ~9.3 GB | ~1.9 GB |
| bf16, crop 256, per sample | ~2.5 GB | ~1.0 GB |
| bf16, crop 384, per sample | ~5.8 GB | ~2.2 GB |

So the commands above need:
- **360p** (fp32, batch 8): about 34 GB, or about 7 GB with `--grad-ckpt`;
- **720p** (fp32, batch 4): about 37 GB, or about 8 GB with `--grad-ckpt`.

On a 24 GB card, add `--grad-ckpt`; on a 40–80 GB card it is not needed.

### 3. Bring the model back and compare

Copy `work/lai/transformnet_360p.pth` back to the PC that has the frame caches, and evaluate it there next to the current model:

```powershell
$env:LAI_CKPT = "work/lai/transformnet_360p.pth"
python src/s4_eval.py --variants T0_M0 T0_M2g T2_M2g L_M2g --tag _lai_360p --procs 1
python src/s8_export_mobile.py --size 720 1280 --lai-size 360 640 --lai-ckpt work/lai/transformnet_360p.pth
```

The export runs AesFA at 720p and Lai at 360p. The app adds Lai's upsampled correction onto the 720p frame, so text keeps its full resolution (see `release/README.md`).

## Credits and licences

- AesFA: © 2023 Sooyoung Kim, MIT (`AesFA/LICENSE`).
- Lai et al., *Learning Blind Video Temporal Consistency*, ECCV 2018. The network is re-implemented from [phoenix104104/fast_blind_video_consistency](https://github.com/phoenix104104/fast_blind_video_consistency) (MIT).
- Style paintings: public domain, via Wikimedia Commons (`textfix/styles/SOURCES.md`).
- RAFT optical flow: torchvision's pre-trained weights.
