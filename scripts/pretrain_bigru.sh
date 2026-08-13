#!/usr/bin/env bash
# Pre-train the frozen BiGRU context encoder on train-only indexed transcripts.
set -euo pipefail

root=${DEEPSOLO_SEM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PYTHONPATH="$root/code:${PYTHONPATH:-}"

if [[ $# -eq 0 ]]; then
  cat >&2 <<'EOF'
Usage:
  bash scripts/pretrain_bigru.sh \
    --train-json /path/to/train_records.json \
    --base-checkpoint /path/to/visual_initialization.pth \
    --output-dir /path/to/output \
    --num-classes 38 --blank-index 37 --sequence-length 25 \
    --mask-ratio 0.35

Use --train-json more than once to combine train-only sources. The command
writes a standalone BiGRU context checkpoint and a merged training initializer.
EOF
  exit 2
fi

python "$root/code/tools/pretrain_softchar_denoiser.py" "$@"
