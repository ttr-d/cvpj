#!/bin/bash
#SBATCH --job-name=lai3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=lai3_%j.out
##SBATCH --partition=<your partition>      # remove one '#' and fill in if your cluster needs a partition
#
# 3 GPU jobs in one allocation:
#   GPU A: make the 720p training data, then train the 720p model
#   GPU B: train the 360p model, perceptual weight 30
#   GPU C: train the 360p model, perceptual weight 50
# Submit from anywhere:  sbatch train_3gpu.sbatch
# Overall progress: lai3_<jobid>.out (in the folder you submitted from); per-job logs: $REPO/logs/
set -u

# ======== edit these paths ========
REPO=$HOME/cvpj/textfix                                   # the textfix folder of the clone
PY=$HOME/miniconda3/envs/cvpj/bin/python                  # full path: `conda activate cvpj; which python`
RAFT_WEIGHTS=$HOME/weights/raft_large_C_T_SKHT_V2-ff5fadd5.pth   # local copy (no internet on the node)
WORKERS=4                                                 # data-loading processes per job (~ cpus-per-task / 4)
# ==================================

echo "== $(date)  host $(hostname)  job ${SLURM_JOB_ID:-none}"
echo "== CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

fail() { echo "ERROR: $*"; exit 1; }

# ---- checks: every failure is printed here instead of a silent exit 126 ----
[ -x "$PY" ] || fail "python not executable: $PY  (ls -l: $(ls -l "$PY" 2>&1))"
"$PY" --version || fail "cannot run $PY (wrong CPU architecture or noexec disk?)  file: $(file -L "$PY")"
"$PY" -c "import torch, cv2, numpy; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'GPUs', torch.cuda.device_count())" \
    || fail "torch / cv2 / numpy not usable in $PY"
cd "$REPO" || fail "no folder $REPO"
mkdir -p logs work/lai
"$PY" src/s7b_lai_train.py --help | grep -q -- --grad-ckpt || fail "code too old (no --grad-ckpt): update the repository first"
[ -f ../AesFA/vgg_normalised.pth ] || fail "missing $REPO/../AesFA/vgg_normalised.pth"
[ -f work/lai/synth/index.json ] || fail "missing work/lai/synth (copy textfix/work/lai/synth from the PC)"
[ -f work/lai_360p/real/index.json ] || fail "missing work/lai_360p/real (360p data)"
HUB=$("$PY" -c "import torch; print(torch.hub.get_dir())")/checkpoints
mkdir -p "$HUB"
if [ ! -f "$HUB/raft_large_C_T_SKHT_V2-ff5fadd5.pth" ]; then
    [ -f "$RAFT_WEIGHTS" ] || fail "missing RAFT weights: neither $HUB/raft_large_C_T_SKHT_V2-ff5fadd5.pth nor $RAFT_WEIGHTS"
    cp "$RAFT_WEIGHTS" "$HUB/" || fail "cannot copy RAFT weights to $HUB"
fi
echo "== checks passed"

# ---- the 3 GPUs Slurm gave us (their ids may not be 0,1,2) ----
IFS=',' read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
[ ${#G[@]} -ge 3 ] || fail "need 3 GPUs, got: ${CUDA_VISIBLE_DEVICES:-none}"

COMMON="--init release/models/transformnet.pth --iters 10000 --lr 5e-5 --precision fp32 --seq 11 \
--grad-ckpt --lowfreq-w 10 --flow raft_large --workers $WORKERS"

# GPU A: 720p data, then 720p training (resumes automatically if a checkpoint exists)
(
  export CUDA_VISIBLE_DEVICES=${G[0]}
  echo "[A] 720p data start $(date)"
  "$PY" -u src/s7a_lai_data.py --height 720 > logs/data720.log 2>&1 || { echo "[A] data FAILED, see logs/data720.log"; exit 1; }
  echo "[A] 720p data done $(date)"
  R=""; [ -f work/lai/t720_vgg30.pth ] && R="--resume"
  "$PY" -u src/s7b_lai_train.py --out work/lai/t720_vgg30.pth --real-dir work/lai_720p/real \
      --crop 384 --bs 4 --vgg-w 30 $COMMON $R > logs/train_720_vgg30.log 2>&1
  echo "[A] 720p training exit $? $(date)"
) &
PA=$!

# GPU B: 360p, vgg 30
(
  export CUDA_VISIBLE_DEVICES=${G[1]}
  R=""; [ -f work/lai/t360_vgg30.pth ] && R="--resume"
  "$PY" -u src/s7b_lai_train.py --out work/lai/t360_vgg30.pth --real-dir work/lai_360p/real \
      --crop 256 --bs 8 --vgg-w 30 $COMMON $R > logs/train_360_vgg30.log 2>&1
  echo "[B] 360p vgg30 training exit $? $(date)"
) &
PB=$!

# GPU C: 360p, vgg 50
(
  export CUDA_VISIBLE_DEVICES=${G[2]}
  R=""; [ -f work/lai/t360_vgg50.pth ] && R="--resume"
  "$PY" -u src/s7b_lai_train.py --out work/lai/t360_vgg50.pth --real-dir work/lai_360p/real \
      --crop 256 --bs 8 --vgg-w 50 $COMMON $R > logs/train_360_vgg50.log 2>&1
  echo "[C] 360p vgg50 training exit $? $(date)"
) &
PC=$!

echo "== started: A=$PA (GPU ${G[0]})  B=$PB (GPU ${G[1]})  C=$PC (GPU ${G[2]})"
sleep 300
echo "== after 5 min:"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv || true
grep -h "max mem" logs/train_*.log 2>/dev/null | tail -3
wait $PA $PB $PC
echo "== all finished $(date)"
ls -l work/lai/t*_vgg*.pth
