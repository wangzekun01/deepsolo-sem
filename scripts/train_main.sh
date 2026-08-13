#!/usr/bin/env bash
# Train the released DeepSolo-Sem method from a published training initializer.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  bash scripts/train_main.sh --dataset {totaltext|icdar2015|ctw1500} \
    --init-checkpoint /path/to/train_init_<dataset>.pth \
    [--seed N] [--num-gpus N] [--output-dir PATH]

Before running, set DEEPSOLO_SEM_DATASETS to a DeepSolo-style dataset root.
EOF
}

root=${DEEPSOLO_SEM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
data_root=${DEEPSOLO_SEM_DATASETS:?Set DEEPSOLO_SEM_DATASETS to the dataset root.}
dataset=""
init_checkpoint=""
seed=1
gpus=${DEEPSOLO_SEM_GPUS:-8}
output_dir=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) dataset=${2:?missing dataset}; shift 2 ;;
    --init-checkpoint) init_checkpoint=${2:?missing checkpoint}; shift 2 ;;
    --seed) seed=${2:?missing seed}; shift 2 ;;
    --num-gpus) gpus=${2:?missing GPU count}; shift 2 ;;
    --output-dir) output_dir=${2:?missing output directory}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

case "$dataset" in
  totaltext) dataset_dir=totaltext ;;
  icdar2015) dataset_dir=ic15 ;;
  ctw1500) dataset_dir=ctw1500 ;;
  *) usage; exit 2 ;;
esac

config="$root/configs/$dataset.yaml"
[[ -f "$config" ]] || { echo "Missing config: $config" >&2; exit 1; }
[[ -f "$init_checkpoint" ]] || { echo "Missing initialization: $init_checkpoint" >&2; exit 1; }
[[ -d "$data_root/$dataset_dir/train_images" ]] || {
  echo "Missing train_images under $data_root/$dataset_dir" >&2; exit 1;
}

dataset_link="$root/code/datasets"
if [[ ! -e "$dataset_link" ]]; then
  ln -s "$data_root" "$dataset_link"
fi
[[ "$(readlink -f "$dataset_link")" == "$(readlink -f "$data_root")" ]] || {
  echo "code/datasets points to a different dataset root: $dataset_link" >&2; exit 1;
}

if [[ -z "$output_dir" ]]; then
  output_dir="$root/outputs/$dataset/seed_$seed"
fi
[[ ! -e "$output_dir" ]] || {
  echo "Refusing to overwrite existing output directory: $output_dir" >&2; exit 1;
}

mkdir -p "$output_dir"
export PYTHONPATH="$root/code:$root:${PYTHONPATH:-}"
export PYTHONHASHSEED="$seed"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd "$root/code"
python tools/train_net.py \
  --num-gpus "$gpus" \
  --config-file "$config" \
  MODEL.WEIGHTS "$init_checkpoint" \
  SEED "$seed" \
  OUTPUT_DIR "$output_dir" \
  SOLVER.AMP.ENABLED True \
  TEST.EVAL_PERIOD 0

[[ -f "$output_dir/model_final.pth" ]] || {
  echo "Training completed without model_final.pth" >&2; exit 1;
}
echo "Final checkpoint: $output_dir/model_final.pth"
