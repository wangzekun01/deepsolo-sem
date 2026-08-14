# DeepSolo-Sem: Lightweight Semantic Context for Scene Text Spotting

This repository provides the implementation of **DeepSolo-Sem**, a semantic
extension of DeepSolo for end-to-end scene text spotting. It augments the
original visual pathway with a BiGRU-based VSAM semantic branch and an
entropy-conditioned AMGFN fusion module.

## Installation

**Python 3.8.20 + PyTorch 1.9.0 + CUDA 11.1 + Detectron2 0.6**

```bash
git clone https://github.com/wangzekun01/deepsolo-sem.git
cd deepsolo-sem

conda create -n deepsolo-sem python=3.8 -y
conda activate deepsolo-sem

pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install detectron2==0.6+cu111 -f \
  https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.9/index.html
pip install -r code/requirements.txt
pip install -e code
```

The tested environment is documented in [`environment/README.md`](environment/README.md).

## Model Weights

### DeepSolo-Sem checkpoints

| Dataset | Configuration | Checkpoint | Download |
| --- | --- | --- | --- |
| Total-Text | `configs/totaltext.yaml` | `deepsolo_sem_totaltext_iter250.pth` | [Main checkpoints](https://pan.baidu.com/s/1yUCv1DTkxDk9lgYWVIImyQ?pwd=5g65) |
| ICDAR 2015 | `configs/icdar2015.yaml` | `deepsolo_sem_icdar2015_iter1000.pth` | [Main checkpoints](https://pan.baidu.com/s/1yUCv1DTkxDk9lgYWVIImyQ?pwd=5g65) |
| CTW1500 | `configs/ctw1500.yaml` | `deepsolo_sem_ctw1500_iter3000.pth` | [Main checkpoints](https://pan.baidu.com/s/1yUCv1DTkxDk9lgYWVIImyQ?pwd=5g65) |

The access code for `DeepSolo-Sem_main_checkpoints.tar` is `5g65`.
For an exact reported-checkpoint evaluation, use the released final checkpoints.

### Training initializations

The dataset-specific training initializations and standalone BiGRU states are
available in [DeepSolo-Sem_training_initializations.tar](https://pan.baidu.com/s/1EUjCY9d37xucsqi--S6qNw?pwd=8ewi).
The access code is `8ewi`. See [`models/MODEL_ZOO.md`](models/MODEL_ZOO.md) for
the archive contents.

## Datasets

Download the benchmark images and annotations under their original licences.
The expected layout follows the DeepSolo data convention:

```text
${DEEPSOLO_SEM_DATASETS}/
├── totaltext/{train_images,test_images,...}
├── ic15/{train_images,test_images,...}
└── ctw1500/{train_images,test_images,...}
```

Set the dataset location once before training or evaluation:

```bash
export DEEPSOLO_SEM_ROOT=$PWD
export DEEPSOLO_SEM_DATASETS=/path/to/DeepSolo/datasets
ln -s "$DEEPSOLO_SEM_DATASETS" "$DEEPSOLO_SEM_ROOT/code/datasets"
```

## Evaluation

Run the released model with the dataset-specific configuration. For example,
evaluate Total-Text as follows:

```bash
cd "$DEEPSOLO_SEM_ROOT/code"
python tools/train_net.py --num-gpus 1 --eval-only \
  --config-file ../configs/totaltext.yaml \
  MODEL.WEIGHTS /path/to/deepsolo_sem_totaltext_iter250.pth \
  OUTPUT_DIR ../outputs/totaltext
```

For reference evaluation, set the local evaluator path and run:

```bash
cd "$DEEPSOLO_SEM_ROOT"
export DEEPSOLO_SEM_BRIDGE_ROOT=/path/to/Bridging-Text-Spotting

python evaluation/evaluate.py --dataset totaltext \
  --prediction-json outputs/totaltext/inference/text_results.json \
  --output-dir outputs/totaltext/official_eval \
  --bridge-root "$DEEPSOLO_SEM_BRIDGE_ROOT"
```

The evaluator reports None/Full for Total-Text and CTW1500, and
Strong/Weak/Generic/None for ICDAR 2015.

## Training

Extract `DeepSolo-Sem_training_initializations.tar`, then train the released
method using the corresponding initialization. For example:

```bash
bash scripts/train_main.sh \
  --dataset totaltext \
  --init-checkpoint /path/to/train_init_totaltext.pth \
  --seed 1 --num-gpus 8 \
  --output-dir outputs/totaltext/run_1
```

Replace `totaltext` with `icdar2015` or `ctw1500` and use the matching
`train_init_*.pth` file. The final checkpoint is saved as `model_final.pth`.

## BiGRU Pre-training

The released training initializations already include the frozen BiGRU state.
The following optional steps reproduce a compatible semantic encoder from
train-only, DeepSolo-format annotations.

```bash
python scripts/prepare_softchar_corpus.py \
  --annotation-json /path/to/train_annotations.json \
  --output data/softchar_train_38.json \
  --num-classes 38 --blank-index 37 --sequence-length 25

bash scripts/pretrain_bigru.sh \
  --train-json data/softchar_train_38.json \
  --base-checkpoint /path/to/train_init_totaltext.pth \
  --output-dir outputs/bigru_38class \
  --num-classes 38 --blank-index 37 --sequence-length 25 \
  --mask-ratio 0.35
```

For CTW1500, use the 97-class vocabulary settings:
`--num-classes 97 --blank-index 96 --sequence-length 50 --max-position 64`.

## Acknowledgements

This project is built upon [DeepSolo](https://github.com/ViTAE-Transformer/DeepSolo)
and AdelaiDet. Please cite the corresponding work and the benchmark datasets
when using this repository.

## License

Please see [`UPSTREAM_AND_LICENSES.md`](UPSTREAM_AND_LICENSES.md) for the
upstream code and data licences.
