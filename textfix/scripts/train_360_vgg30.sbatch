#!/bin/bash
#SBATCH --job-name=lai360
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=lai360_%j.out
##SBATCH --partition=<your partition>      # remove one '#' and fill in if your cluster needs a partition
#
# One job: fine-tune the Lai network on the 360p data (perceptual weight 30), 1 GPU.
# Submit:   sbatch train_360_vgg30.sbatch
# Progress: lai360_<jobid>.out (checks) and $REPO/logs/train_360_vgg30.log (training)
# Resubmit the same file to continue after an interruption (resumes from the last checkpoint).
set -u

# Slurm jobs may run with a different HOME / XDG_CACHE_HOME (e.g. under /var/lib), which moves PyTorch's cache.
REAL_HOME=$(getent passwd "$(id -un)" | cut -d: -f6)
export TORCH_HOME=$REAL_HOME/.cache/torch

# ======== edit these paths ========
REPO=$REAL_HOME/cvpj/textfix                               # the textfix folder of the clone
PY=$REAL_HOME/miniconda3/envs/cvpj/bin/python              # full path: `conda activate cvpj; which python`
RAFT_WEIGHTS=$REAL_HOME/.cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth
WORKERS=6                                                  # data-loading processes (~ cpus-per-task - 2)
# ==================================

echo "== $(date)  host $(hostname)  job ${SLURM_JOB_ID:-none}"
echo "== HOME=${HOME:-unset}  XDG_CACHE_HOME=${XDG_CACHE_HOME:-unset}  -> TORCH_HOME=$TORCH_HOME"
echo "== CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

fail() { echo "ERROR: $*"; exit 1; }

# ---- checks: every problem is printed here instead of a silent exit 126 ----
[ -x "$PY" ] || fail "python not executable: $PY  (ls -l: $(ls -l "$PY" 2>&1))"
"$PY" --version || fail "cannot run $PY (wrong CPU architecture or noexec disk?)  file: $(file -L "$PY")"
"$PY" -c "import torch, cv2, numpy; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || fail "torch / cv2 / numpy not usable in $PY"
cd "$REPO" || fail "no folder $REPO"
mkdir -p logs work/lai
"$PY" src/s7b_lai_train.py --help | grep -q -- --grad-ckpt || fail "code too old (no --grad-ckpt): update the repository first"
[ -f ../AesFA/vgg_normalised.pth ] || fail "missing $REPO/../AesFA/vgg_normalised.pth"
[ -f work/lai/synth/index.json ] || fail "missing work/lai/synth (copy textfix/work/lai/synth from the PC)"
[ -f work/lai_360p/real/index.json ] || fail "missing work/lai_360p/real (run: python src/s7a_lai_data.py --height 360)"
[ -f "$RAFT_WEIGHTS" ] || fail "missing RAFT weights: $RAFT_WEIGHTS"
HUB=$("$PY" -c "import torch; print(torch.hub.get_dir())")/checkpoints
echo "== PyTorch cache: $HUB"
if [ ! -f "$HUB/raft_large_C_T_SKHT_V2-ff5fadd5.pth" ]; then      # older code reads RAFT from the cache only
    mkdir -p "$HUB" && cp "$RAFT_WEIGHTS" "$HUB/" || fail "cannot put RAFT weights into $HUB"
fi
RW=""; "$PY" src/s7b_lai_train.py --help | grep -q -- --raft-weights && RW="--raft-weights $RAFT_WEIGHTS"
echo "== checks passed ${RW:+(using $RW)}"

OUT=work/lai/t360_vgg30.pth
R=""; [ -f "$OUT" ] && R="--resume" && echo "== $OUT exists: resuming"
echo "== training start $(date)  (log: $REPO/logs/train_360_vgg30.log)"
"$PY" -u src/s7b_lai_train.py --out "$OUT" --real-dir work/lai_360p/real \
    --init release/models/transformnet.pth --iters 10000 --lr 5e-5 --precision fp32 --seq 11 \
    --crop 256 --bs 8 --grad-ckpt --vgg-w 30 --lowfreq-w 10 --flow raft_large --workers $WORKERS $RW $R \
    > logs/train_360_vgg30.log 2>&1
code=$?
echo "== training exit $code  $(date)"
tail -3 logs/train_360_vgg30.log
ls -l "$OUT" 2>/dev/null
exit $code
