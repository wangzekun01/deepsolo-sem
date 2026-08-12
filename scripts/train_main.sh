#!/usr/bin/env bash
# Train and export the submitted DeepSolo-Sem main method for one dataset.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 {totaltext|icdar2015|ctw1500} [seed]" >&2
  exit 2
fi

dataset=$1
seed=${2:-20260723}
root=${DEEPSOLO_SEM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
data_root=${DEEPSOLO_SEM_DATASETS:?Set DEEPSOLO_SEM_DATASETS to the DeepSolo dataset root.}
init_dir=${DEEPSOLO_SEM_INIT_DIR:?Set DEEPSOLO_SEM_INIT_DIR to the frozen BiGRU initialization directory.}
gpus=${DEEPSOLO_SEM_GPUS:-8}
output_root=${DEEPSOLO_SEM_OUTPUT_ROOT:-$root/outputs}

case "$dataset" in
  totaltext)
    dataset_dir=totaltext; expected_train=1255; expected_test=300
    init="$init_dir/totaltext_b2_context_init.pth"
    ;;
  icdar2015)
    dataset_dir=ic15; expected_train=1000; expected_test=500
    init="$init_dir/icdar2015_b2_context_init.pth"
    ;;
  ctw1500)
    dataset_dir=ctw1500; expected_train=1000; expected_test=500
    init="$init_dir/ctw1500_b2_context_init.pth"
    ;;
  *)
    echo "unsupported dataset: $dataset" >&2; exit 2
    ;;
esac

config="$root/configs/$dataset.yaml"
run="$output_root/$dataset/seed_$seed"
[[ -f "$config" ]] || { echo "missing config: $config" >&2; exit 1; }
[[ -f "$init" ]] || { echo "missing initialization: $init" >&2; exit 1; }
[[ -d "$data_root/$dataset_dir/train_images" && -d "$data_root/$dataset_dir/test_images" ]] || {
  echo "missing train_images or test_images under: $data_root/$dataset_dir" >&2; exit 1;
}
[[ ! -e "$run" ]] || { echo "refusing to overwrite existing run: $run" >&2; exit 1; }

if [[ ! -e "$root/code/datasets" ]]; then
  ln -s "$data_root" "$root/code/datasets"
fi

train_count=$(find -L "$data_root/$dataset_dir/train_images" -maxdepth 1 -type f | wc -l)
test_count=$(find -L "$data_root/$dataset_dir/test_images" -maxdepth 1 -type f | wc -l)
[[ "$train_count" == "$expected_train" && "$test_count" == "$expected_test" ]] || {
  echo "unexpected image counts: train=$train_count/$expected_train test=$test_count/$expected_test" >&2; exit 1;
}
if [[ "$dataset" == "icdar2015" ]] && readlink -f "$data_root/ic15/test_images" | grep -qi 's3'; then
  echo "ICDAR 2015 test_images resolves to a diagnostic S3 path, not the clean test set" >&2; exit 1
fi

python "$root/scripts/verify_release.py" --dataset "$dataset" --init "$init"
mkdir -p "$run"
export PYTHONPATH="$root/code:$root:${PYTHONPATH:-}"
export PYTHONHASHSEED="$seed"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd "$root/code"
python tools/train_net.py --num-gpus "$gpus" --config-file "$config" \
  MODEL.WEIGHTS "$init" SEED "$seed" OUTPUT_DIR "$run" \
  SOLVER.AMP.ENABLED True TEST.EVAL_PERIOD 0

checkpoint="$run/model_final.pth"
[[ -f "$checkpoint" ]] || { echo "training finished without $checkpoint" >&2; exit 1; }
python tools/train_net.py --num-gpus "$gpus" --eval-only --config-file "$config" \
  MODEL.WEIGHTS "$checkpoint" SEED "$seed" OUTPUT_DIR "$run" \
  SOLVER.AMP.ENABLED True TEST.EVAL_PERIOD 0

echo "Prediction JSON: $run/inference/text_results.json"
