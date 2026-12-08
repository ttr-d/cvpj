#!/usr/bin/env bash
# Pull the evaluation results back from HOST:~/cvpj into remote/fetched/<HOST>/ (never into textfix/work).
#   bash remote/fetch_from.sh cs180-l40s
# Re-make the table locally:  TEXTFIX_WORK=remote/fetched/<HOST>/work python textfix/src/s9_hfskip_table.py --out ...
set -euo pipefail
HOST="${1:?usage: fetch_from.sh HOST}"
RD="${REMOTE_DIR:-cvpj}"
RSYNC=(rsync -az -e "ssh -T -o ControlMaster=no -o ControlPath=none")
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$HERE/fetched/${HOST//[^A-Za-z0-9._-]/_}"
mkdir -p "$D/results/hfskip" "$D/work/metrics_hf" "$D/logs"
"${RSYNC[@]}" "$HOST:$RD/textfix/results/hfskip/" "$D/results/hfskip/"
"${RSYNC[@]}" "$HOST:$RD/textfix/work/metrics_hf/" "$D/work/metrics_hf/"
"${RSYNC[@]}" "$HOST:$RD/textfix/work/clips.json" "$HOST:$RD/textfix/work/aesfa_timing.json" "$D/work/" || true
"${RSYNC[@]}" "$HOST:$RD/textfix/logs/eval_hf/" "$D/logs/"
"${RSYNC[@]}" "$HOST:$RD/eval_hf.out" "$D/logs/" || true
echo "fetched into $D"; ls "$D"/results/hfskip
