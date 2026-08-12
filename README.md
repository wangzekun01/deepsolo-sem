# DeepSolo-Sem reproducibility package

This release contains the code path for the manuscript's final **DeepSolo-Sem** model only:

> the original DeepSolo visual pathway + a BiGRU-based VSAM semantic branch + entropy-conditioned AMGFN fusion.

The semantic branch converts the detached visual character posterior to continuous expected character embeddings, encodes them with a frozen two-layer BiGRU, projects the resulting context to the visual feature space, and fuses it through AMGFN.  The only additional training loss in this release is the semantic CTC term with `LAMBDA_SEM=0.05`.

## What is included

| Path | Purpose |
| --- | --- |
| `code/` | Minimal DeepSolo/AdelaiDet snapshot and the final BiGRU-based VSAM + AMGFN implementation. |
| `configs/` | One final-method configuration per benchmark. |
| `evaluation/` | Prediction formatting, lexicon handling, and official-evaluator wrapper. |
| `models/MODEL_ZOO.md` | Released main evaluation checkpoints and evaluation commands. |
| `environment/` | Tested Linux environment specification. |

## Main evaluation checkpoints

The three main evaluation checkpoints are available as
[DeepSolo-Sem_main_checkpoints.tar](https://pan.baidu.com/s/1yUCv1DTkxDk9lgYWVIImyQ?pwd=5g65).
The Baidu Netdisk access code is `5g65`.

## Scope and expected data

This repository does not redistribute benchmark images or annotations. Obtain
them under their original licences, then point the package to the following
DeepSolo-style dataset root:

```text
<DEEPSOLO_SEM_DATASETS>/
├── totaltext/{train_images,test_images,...}
├── ic15/{train_images,test_images,...}
└── ctw1500/{train_images,test_images,...}
```

The released checkpoints are evaluated on the manuscript's corresponding test
splits: Total-Text (300 images), ICDAR 2015 (500 images), and CTW1500 (500
images).

## Environment

The release was tested on Linux with Python 3.8.20, PyTorch 1.9.0+cu111, torchvision 0.10.0+cu111, and Detectron2 0.6.  Start with `environment/README.md`; build and install the local package from the release root:

```bash
pip install -r code/requirements.txt
pip install -e code
```

## Checkpoint evaluation

1. Download and extract the three released checkpoints listed in
   `models/MODEL_ZOO.md`.
2. Set the package, data, and reference-evaluator locations:

```bash
export DEEPSOLO_SEM_ROOT=$PWD
export DEEPSOLO_SEM_DATASETS=/path/to/DeepSolo/datasets
export DEEPSOLO_SEM_BRIDGE_ROOT=/path/to/Bridging-Text-Spotting
ln -s "$DEEPSOLO_SEM_DATASETS" "$DEEPSOLO_SEM_ROOT/code/datasets"
```

3. Generate predictions by passing the released checkpoint directly to the
   dataset-specific configuration. For example, on Total-Text:

```bash
cd "$DEEPSOLO_SEM_ROOT/code"
python tools/train_net.py --num-gpus 1 --eval-only \
  --config-file ../configs/totaltext.yaml \
  MODEL.WEIGHTS /path/to/deepsolo_sem_totaltext_iter250.pth \
  OUTPUT_DIR ../outputs/totaltext
```

4. Evaluate the exported `inference/text_results.json` with the
   dataset-specific reference protocol:

```bash
python evaluation/evaluate.py --dataset totaltext \
  --prediction-json outputs/totaltext/inference/text_results.json \
  --output-dir outputs/totaltext/official_eval \
  --bridge-root "$DEEPSOLO_SEM_BRIDGE_ROOT"
```

The evaluator reports `None`/`Full` for Total-Text, `Strong`/`Weak`/`Generic`/`None` for ICDAR 2015, and `None`/`Full` for CTW1500.  CTW1500 is evaluated with `word_spotting=False`, which is the manuscript protocol.

## Upstream code and data

The model builds on the DeepSolo/AdelaiDet codebase.  See `UPSTREAM_AND_LICENSES.md` before redistribution.  Cite DeepSolo, ViTAEv2, TextOCR, and the benchmark datasets in addition to this work.
