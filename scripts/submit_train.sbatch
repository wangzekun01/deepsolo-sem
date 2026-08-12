#!/usr/bin/env bash
#SBATCH -J deepsolo_sem
#SBATCH -p normal
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00

set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: sbatch $0 {totaltext|icdar2015|ctw1500} [seed]" >&2
  exit 2
fi

: "${DEEPSOLO_SEM_ROOT:=$(cd "$(dirname "$0")/.." && pwd)}"
: "${DEEPSOLO_SEM_DATASETS:?export DEEPSOLO_SEM_DATASETS before sbatch}"
: "${DEEPSOLO_SEM_INIT_DIR:?export DEEPSOLO_SEM_INIT_DIR before sbatch}"
export DEEPSOLO_SEM_GPUS=8

source "${CONDA_ROOT:-$HOME/anaconda3}/etc/profile.d/conda.sh"
conda activate "${DEEPSOLO_SEM_CONDA_ENV:-deepsolo}"
export CUDA_HOME="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"

bash "$DEEPSOLO_SEM_ROOT/scripts/train_main.sh" "$@"
