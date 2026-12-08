#!/usr/bin/env bash
# Copy what the evaluation needs to HOST:~/cvpj (code, AesFA + main.pth, styles, the hfskip checkpoints,
# work/clips.json + work/best_params.json). Kept small (slow uplink): no .git, no work/ caches, no mobile
# exports / test vectors. Videos and RAFT weights are copied only if missing on HOST. No --delete, and the
# remote ~/cvpj/.venv is excluded (never touched).
#   bash remote/sync_to.sh cs180-l40s          (REMOTE_DIR=cvpj by default, relative to the remote home)
set -euo pipefail
HOST="${1:?usage: sync_to.sh HOST}"
RD="${REMOTE_DIR:-cvpj}"
SSH_OPTS="-T -o ControlMaster=no -o ControlPath=none"      # the default (brev) ControlMaster config fails here
ssh_() { ssh $SSH_OPTS "$HOST" "$@"; }
RSYNC=(rsync -az -e "ssh $SSH_OPTS")
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
M=textfix/release/models
[ -s "$M/aesfa_hfskip.pth" ] || { echo "missing $M/aesfa_hfskip.pth" >&2; exit 1; }
[ -s "$M/aesfa_hfskip_real.pth" ] || echo "NOTE: $M/aesfa_hfskip_real.pth not here: put it on $HOST:$RD/$M/ (or set HFSKIP_S1_CKPT there) before running"

ssh_ "mkdir -p $RD/video/Street_View_Outdoor $RD/textfix/work"
"${RSYNC[@]}" --stats \
    --exclude=/.venv/ --exclude=.git/ --exclude=__pycache__/ --exclude='*.pyc' --exclude=.DS_Store \
    --exclude=/video/ --exclude=/datasets/ --exclude=/AesFA/data/ \
    --exclude=/remote/fetched/ --exclude=/textfix/logs/ \
    --exclude=/textfix/results/mask_check/ --exclude='/textfix/results/videos*/' \
    --exclude=/textfix/release/test_vectors/ --exclude='/textfix/release/models/*_720x1280.pt' \
    --exclude='/textfix/release/models/*_360x640.pt' --exclude='/textfix/release/models/*.mlpackage/' \
    --include=/textfix/work/ --include=/textfix/work/clips.json --include=/textfix/work/best_params.json \
    --exclude='/textfix/work/*' \
    ./ "$HOST:$RD/"

# evaluation videos (only those in clips.json, symlinks dereferenced) - skipped if already on HOST
VIDS=$(python3 -c "import json; print(' '.join(json.load(open('textfix/work/clips.json'))))")
FILES=()
for v in $VIDS; do
    ssh_ "test -s $RD/video/Street_View_Outdoor/$v.mp4" || FILES+=("video/Street_View_Outdoor/$v.mp4")
done
if [ ${#FILES[@]} -gt 0 ]; then "${RSYNC[@]}" -L "${FILES[@]}" "$HOST:$RD/video/Street_View_Outdoor/"
else echo "videos already on $HOST"; fi

# RAFT weights (s3a) - only if missing on HOST (assumes no TORCH_HOME there)
RAFT="$HOME/.cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
if ! ssh_ "test -s .cache/torch/hub/checkpoints/$(basename "$RAFT")" && [ -s "$RAFT" ]; then
    { ssh_ "mkdir -p .cache/torch/hub/checkpoints" && "${RSYNC[@]}" "$RAFT" "$HOST:.cache/torch/hub/checkpoints/"; } \
        || echo "NOTE: could not copy the RAFT weights (s3a will download them)"
fi
echo "synced to $HOST:$RD   next: ssh $SSH_OPTS $HOST 'cd $RD && nohup bash remote/run_eval_8gpu.sh > eval_hf.out 2>&1 &'"
