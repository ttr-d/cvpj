# Remote evaluation: learned-skip stages S0 / S1 vs. M2 repair (multi-GPU Linux)

Measures text preservation of `T0_M2g` (AesFA + gated M2 repair), `S0_M2g` (learned high-frequency skips,
`textfix/release/models/aesfa_hfskip.pth`) and `S1_M2g` (same architecture, second checkpoint
`aesfa_hfskip_real.pth`, or the file named by `HFSKIP_S1_CKPT`) on the 6 DSText clips x 6 styles.

## Steps

On the Mac (from the repo root):

    bash remote/sync_to.sh cs180-l40s       # ~57 MB: code, AesFA, styles, models, work/clips.json + best_params.json;
                                            # videos / RAFT weights only if missing there. No --delete; .venv excluded.

If `aesfa_hfskip_real.pth` is trained on the remote box, copy it to `~/cvpj/textfix/release/models/` there
(or `export HFSKIP_S1_CKPT=/path/to/aesfa_hfskip_real.pth`).

All ssh/rsync use `-T -o ControlMaster=no -o ControlPath=none` (the default ControlMaster config fails).
On the remote box (default python: ~/cvpj/.venv/bin/python; override with PY=...):

    ssh -T -o ControlMaster=no -o ControlPath=none cs180-l40s \
        'cd ~/cvpj && nohup bash remote/run_eval_8gpu.sh > eval_hf.out 2>&1 < /dev/null &'
    ssh -T -o ControlMaster=no -o ControlPath=none cs180-l40s 'tail -n 40 ~/cvpj/eval_hf.out'

Back on the Mac:

    bash remote/fetch_from.sh cs180-l40s    # -> remote/fetched/<host>/{results/hfskip, work/metrics_hf, logs}

## What `run_eval_8gpu.sh` does

0. preflight: CUDA torch, pip-installs missing eval packages (pandas, rapidocr==3.10.0, onnxruntime,
   opencv-python-headless, imageio-ffmpeg, pillow; `SKIP_PIP=1` to skip), checks inputs, loads both
   skip checkpoints (warns if S1 == S0), warms up RapidOCR (model download) once.
1. `s1_detect.py`: keyframe OCR (CPU) + frame extraction of the fixed clips in `work/clips.json`.
2. in parallel: `s2_stylize.py --modes T0 S0 S1 --shard i --nshards N` on every GPU, and
   `s3a_flow.py` (GPU 0) followed by `s3b_tracks.py --procs 6`; then checks that every frame exists.
3. `s4_eval.py --variants T0_M2g S0_M2g S1_M2g --tag _hf --procs min(36, nproc/4)` (CPU; 16 on 64 vCPUs, OCR_THREADS=4).
4. `s9_hfskip_table.py` -> `textfix/results/hfskip/tables_hfskip.md` (also printed).

Logs: `textfix/logs/eval_hf/*.log`; each stage prints its duration. Re-running resumes (finished outputs
are skipped). Env overrides: `PY`, `NGPU`, `EVAL_PROCS`, `CPU_PROCS`, `OCR_THREADS`, `HFSKIP_S1_CKPT`.

## Local smoke test

`TEXTFIX_WORK=/some/scratch/work` redirects all caches; `EVAL_MAX_T=6` limits s4 to the first frames.
