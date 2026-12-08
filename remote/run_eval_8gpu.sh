#!/usr/bin/env bash
# Text-preservation evaluation of the learned-skip stages S0 / S1 against the M2 repair (T0_M2g)
# on a Linux box with N CUDA GPUs (default: all visible, e.g. 8x L40S).
#
#   cd ~/cvpj && bash remote/run_eval_8gpu.sh            # with the torch+CUDA python env active
#
# Env overrides: PY (python), NGPU, EVAL_PROCS (s4 processes), CPU_PROCS (s1/s3b processes),
#   HFSKIP_S1_CKPT (S1 weights, default textfix/release/models/aesfa_hfskip_real.pth), SKIP_PIP=1.
# Stages are resumable: finished outputs under textfix/work are skipped when re-run.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TF="$REPO/textfix"
PY="${PY:-$HOME/cvpj/.venv/bin/python}"
LOG="$TF/logs/eval_hf"
mkdir -p "$LOG"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
# CPU stages run many processes: keep BLAS/OpenMP from oversubscribing the cores
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OCR_THREADS="${OCR_THREADS:-4}"   # onnxruntime is CPU-only: s4 procs x OCR_THREADS ~ vCPUs
export HFSKIP_S1_CKPT="${HFSKIP_S1_CKPT:-$TF/release/models/aesfa_hfskip_real.pth}"

die() { echo "ERROR: $*" >&2; exit 1; }
T_ALL=$(date +%s)
stage() { STAGE="$1"; T0=$(date +%s); echo; echo "=== [$(date +%H:%M:%S)] $1"; }
done_stage() { echo "=== $STAGE done in $(( $(date +%s) - T0 )) s"; }
run() {  # run <logname> <cmd...>: log to file, show the tail and fail on error
    local name="$1"; shift
    echo "  \$ $*   (log: $LOG/$name.log)"
    if ! "$@" > "$LOG/$name.log" 2>&1; then
        tail -n 30 "$LOG/$name.log" >&2; die "$name failed (full log: $LOG/$name.log)"
    fi
}

cd "$TF"
NCPU=$(nproc)
NGPU="${NGPU:-$( (nvidia-smi -L 2>/dev/null || true) | wc -l)}"
[ "$NGPU" -ge 1 ] || die "no GPU found (nvidia-smi -L)"
EVAL_PROCS="${EVAL_PROCS:-$(( NCPU / 4 > 36 ? 36 : (NCPU / 4 < 1 ? 1 : NCPU / 4) ))}"   # 36 = 6 styles x 6 videos
CPU_PROCS="${CPU_PROCS:-6}"                                                             # 6 videos
[ -z "${EVAL_MAX_T:-}" ] || die "EVAL_MAX_T is set (debug frame limit): unset it for the real run"
echo "repo $REPO | python $(command -v "$PY") | $NCPU CPUs | $NGPU GPUs | s4 procs $EVAL_PROCS | logs $LOG"

# ---------------------------------------------------------------- 0. environment + inputs
stage "0 preflight"
"$PY" -c "import torch, torchvision; assert torch.cuda.is_available(), 'torch has no CUDA'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.device_count(), 'GPUs:', torch.cuda.get_device_name(0))" \
    || die "python env needs torch + torchvision with CUDA (activate it, or set PY=...)"
if [ "${SKIP_PIP:-0}" != 1 ]; then
    need=()
    for spec in "pandas:pandas>=2.0" "rapidocr:rapidocr==3.10.0" "onnxruntime:onnxruntime>=1.16" \
                "cv2:opencv-python-headless>=4.8" "imageio_ffmpeg:imageio-ffmpeg>=0.4.9" "PIL:pillow>=9.0"; do
        "$PY" -c "import ${spec%%:*}" 2>/dev/null || need+=("${spec#*:}")
    done
    if [ ${#need[@]} -gt 0 ]; then run pip "$PY" -m pip install "${need[@]}"; fi
fi
"$PY" - <<'EOF' || die "package check failed"
import importlib.metadata as m
for p in ('torch', 'numpy', 'pandas', 'rapidocr', 'onnxruntime', 'opencv-python-headless', 'pillow'):
    try: print('  %-24s %s' % (p, m.version(p)))
    except m.PackageNotFoundError: print('  %-24s (not found under this name)' % p)
if m.version('rapidocr') != '3.10.0':
    print('  WARNING: the team results were made with rapidocr 3.10.0; other versions may shift 1-NED')
EOF
for f in work/clips.json work/best_params.json ../AesFA/ckpt/main.pth release/models/aesfa_hfskip.pth "$HFSKIP_S1_CKPT"; do
    [ -s "$f" ] || die "missing input: $f"
done
"$PY" - <<'EOF' || die "input check failed (see above)"
import os, sys, json
sys.path.insert(0, 'src')
from common import VIDEO_DIR, WORK, styles
clips = json.load(open(os.path.join(WORK, 'clips.json')))
bad = [v for v in clips if not os.path.isfile(os.path.join(VIDEO_DIR, v + '.mp4'))
       or os.path.getsize(os.path.join(VIDEO_DIR, v + '.mp4')) < 10000]
assert not bad, 'missing / broken videos in %s: %s' % (VIDEO_DIR, bad)
assert len(styles()) == 6, styles()
print('  %d videos, %d styles, WORK=%s' % (len(clips), len(styles()), WORK))
# both learned-skip checkpoints load (key format) and differ
import torch
from hfskip import HFSkipAesFA, stage_ckpt
a, b = (HFSkipAesFA(ckpt=stage_ckpt(s)).state_dict() for s in ('S0', 'S1'))
same = all(torch.equal(a[k], b[k]) for k in a)
print('  S0:', stage_ckpt('S0')); print('  S1:', stage_ckpt('S1'))
if same:
    print('  WARNING: S1 weights are identical to S0')
EOF
# warm-up: RapidOCR fetches its model files on first use; do it once before many processes start
run ocr_warmup "$PY" -c "import sys, numpy as np, cv2; sys.path.insert(0, 'src'); from common import recognize, get_ocr
im = np.full((48, 200, 3), 255, np.uint8); cv2.putText(im, 'HELLO', (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
print(recognize([im])); print(get_ocr()(im).txts)"
done_stage

# ---------------------------------------------------------------- 1. keyframe OCR (CPU) + clip frames
stage "1 s1 keyframe OCR + frame extraction (fixed clips from work/clips.json)"
run s1_detect "$PY" src/s1_detect.py --procs "$CPU_PROCS"
done_stage

# ---------------------------------------------------------------- 2. GPU: stylisation (all GPUs) || flow (GPU 0) -> tracks (CPU)
stage "2 s2 stylise T0 S0 S1 on $NGPU GPUs  ||  s3a flow (GPU 0) -> s3b tracks/masks"
pids=(); names=()
for i in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$i "$PY" src/s2_stylize.py --modes T0 S0 S1 --shard "$i" --nshards "$NGPU" \
        > "$LOG/s2_shard$i.log" 2>&1 &
    pids+=($!); names+=("s2_shard$i")
done
( CUDA_VISIBLE_DEVICES=0 "$PY" src/s3a_flow.py > "$LOG/s3a_flow.log" 2>&1 \
  && "$PY" src/s3b_tracks.py --procs "$CPU_PROCS" > "$LOG/s3b_tracks.log" 2>&1 ) &
pids+=($!); names+=("s3a_flow+s3b_tracks")
fail=0
for k in "${!pids[@]}"; do
    if ! wait "${pids[$k]}"; then echo "FAILED: ${names[$k]}" >&2; fail=1; fi
done
[ $fail = 0 ] || { tail -n 20 "$LOG"/s2_shard*.log "$LOG"/s3*.log >&2; die "stage 2 failed (logs in $LOG)"; }
"$PY" - <<'EOF' || die "stylised frames incomplete"
import os, sys, json
sys.path.insert(0, 'src')
from common import WORK, styles, frame_path
clips = json.load(open(os.path.join(WORK, 'clips.json')))
miss = [(m, s, v) for m in ('T0', 'S0', 'S1') for s in styles() for v, c in clips.items()
        if not all(os.path.exists(frame_path('aesfa_' + m, v, i, s)) for i in range(c['end'] - c['start']))]
assert not miss, ('incomplete', miss[:5], len(miss))
for v in clips:
    assert os.path.exists(os.path.join(WORK, 'tracks', v + '.json')), ('no tracks', v)
print('  all stylised frames and tracks present')
EOF
grep -h "median" "$LOG"/s2_shard*.log | sort | awk '{print "  " $0}' | head -n 200 > "$LOG/s2_timing.txt" || true
done_stage

# ---------------------------------------------------------------- 3. evaluation (CPU)
stage "3 s4 eval T0_M2g S0_M2g S1_M2g ($EVAL_PROCS processes)"
run s4_eval "$PY" src/s4_eval.py --variants T0_M2g S0_M2g S1_M2g --tag _hf --procs "$EVAL_PROCS"
n=$(find work/metrics_hf -name '*__inst.csv.gz' 2>/dev/null | wc -l)
[ "$n" -ge 36 ] || die "expected 36 finished (style, video) jobs in work/metrics_hf, found $n"
done_stage

# ---------------------------------------------------------------- 4. table
stage "4 table"
run s9_table "$PY" src/s9_hfskip_table.py --tag _hf
cat results/hfskip/tables_hfskip.md
cp -f work/aesfa_timing.json results/hfskip/ 2>/dev/null || true
done_stage

echo; echo "ALL DONE in $(( $(date +%s) - T_ALL )) s. Table: $TF/results/hfskip/tables_hfskip.md  logs: $LOG"
