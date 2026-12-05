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
video/Street_View_Outdoor/   your input videos (*.mp4), not included
datasets/                 Total-Text, COCO val2017, not included
```

## Setup

```bash
conda create -n cvpj python=3.13 && conda activate cvpj
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130   # match your CUDA
pip install -r requirements.txt
```

For training only, also download `vgg_normalised.pth` from the [AdaIN release](https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0) into `AesFA/`.

## Use the trained model

```bash
cd textfix
python src/s8_export_mobile.py --size 720 1280 --lai-ckpt release/models/transformnet.pth   # TorchScript models + params.json
```

## Retrain the Lai temporal network

**1. Training data.** This is about 12.4 GB, in `textfix/work/lai/`. Choose one:
- Copy the folder `textfix/work/lai/` (`real/`, `synth/`) from the machine that already has it. That is all the training step reads.
- Or regenerate it, which takes about 2 h on an 8 GB GPU:
  - Put the street videos in `video/Street_View_Outdoor/`, and COCO val2017 in `datasets/coco_val2017/val2017/`.
  - Run `python src/s7a_lai_data.py`.
  - It uses only frames outside the evaluation clips listed in `work/clips.json`.

**2. Train.** Pick the line that fits your GPU:

```bash
cd textfix
# same settings as the report (8 GB GPU, bf16, ~2 h on an RTX 5060)
python src/s7b_lai_train.py --out work/lai/transformnet_v1.pth
# more exact run for a 16-24 GB GPU (fp32, paper-length sequences, stronger style/colour terms)
python src/s7b_lai_train.py --out work/lai/transformnet_v2.pth --precision fp32 --seq 11 --crop 256 --bs 8 \
    --iters 60000 --vgg-w 30 --lowfreq-w 10 --flow raft_large --workers 8
```

- If training stops, run the same command with `--resume` added. A checkpoint is written every 1000 iterations.
- The loss log is `logs/s7b_lai_train_<name>.csv`. Watch the columns `st`/`lt` (temporal, should fall) and `vgg`/`lowfreq` (style and colour, should not keep rising).

**3. Evaluate and export.** The evaluation needs the frame caches from `run_all.py` (stages s1–s3):

```bash
LAI_CKPT=work/lai/transformnet_v2.pth python src/s4_eval.py --variants T0_M0 T0_M2g T2_M2g L_M0 L_M2g --tag _lai_v2 --procs 1
python src/s8_export_mobile.py --lai-ckpt work/lai/transformnet_v2.pth
```

On Windows PowerShell, set the checkpoint first with `$env:LAI_CKPT = "work/lai/transformnet_v2.pth"`. Use `--procs 1` on an 8 GB GPU; a 1080p Lai pass needs about 4 GB per process.

## Credits and licences

- AesFA: © 2023 Sooyoung Kim, MIT (`AesFA/LICENSE`).
- Lai et al., *Learning Blind Video Temporal Consistency*, ECCV 2018. The network is re-implemented from [phoenix104104/fast_blind_video_consistency](https://github.com/phoenix104104/fast_blind_video_consistency) (MIT).
- Style paintings: public domain, via Wikimedia Commons (`textfix/styles/SOURCES.md`).
- RAFT optical flow: torchvision's pre-trained weights.
