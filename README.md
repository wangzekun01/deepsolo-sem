# DeepSolo-Sem reproducibility package

This release contains the code path for the manuscript's final **DeepSolo-Sem** model only:

> the original DeepSolo visual pathway + a BiGRU-based VSAM semantic branch + entropy-conditioned AMGFN fusion.

The semantic branch converts the detached visual character posterior to continuous expected character embeddings, encodes them with a frozen two-layer BiGRU, projects the resulting context to the visual feature space, and fuses it through AMGFN.  The only additional training loss in this release is the semantic CTC term with `LAMBDA_SEM=0.05`.

This package deliberately excludes experimental routers, alternative language models, SCR, post-processing modules, ablation launchers, diagnostic exports, saved predictions, and historical result folders.  It is therefore a compact code release for reproducing the submitted main method, not an archive of development experiments.

## What is included

| Path | Purpose |
| --- | --- |
| `code/` | Minimal DeepSolo/AdelaiDet snapshot and the final BiGRU-based VSAM + AMGFN implementation. |
| `configs/` | One final-method configuration per benchmark. |
| `scripts/train_main.sh` | Distributed training entry point. |
| `scripts/submit_train.sbatch` | Eight-GPU Slurm example. |
| `evaluation/` | Prediction formatting, lexicon handling, and official-evaluator wrapper. |
| `models/MODEL_ZOO.md` | Required official and BiGRU initialization artifacts, checksums, and provenance. |
| `environment/` | Tested Linux environment specification. |

## Scope and expected data

The release does not redistribute benchmark images, annotations, TextOCR records, or model weights.  Obtain them under their original licences, then point the package to the following DeepSolo-style dataset root:

```text
<DEEPSOLO_SEM_DATASETS>/
├── totaltext/{train_images,test_images,...}
├── ic15/{train_images,test_images,...}
└── ctw1500/{train_images,test_images,...}
```

The package uses the manuscript's train/test splits: Total-Text 1,255/300, ICDAR 2015 1,000/500, and CTW1500 1,000/500.  `scripts/train_main.sh` checks these image counts before launching.

## Environment

The release was tested on Linux with Python 3.8.20, PyTorch 1.9.0+cu111, torchvision 0.10.0+cu111, and Detectron2 0.6.  Start with `environment/README.md`; build and install the local package from the release root:

```bash
pip install -r code/requirements.txt
pip install -e code
```

## Final-method reproducibility

1. Put the three frozen BiGRU context initializations listed in `models/MODEL_ZOO.md` under a directory such as `weights/`.
2. Set the package, data, initialization, and reference-evaluator locations:

```bash
export DEEPSOLO_SEM_ROOT=$PWD
export DEEPSOLO_SEM_DATASETS=/path/to/DeepSolo/datasets
export DEEPSOLO_SEM_INIT_DIR=/path/to/weights
export DEEPSOLO_SEM_BRIDGE_ROOT=/path/to/Bridging-Text-Spotting
```

3. Verify that the frozen initialization, final-only configuration, and dataset tree are consistent:

```bash
python scripts/verify_release.py --dataset totaltext --init "$DEEPSOLO_SEM_INIT_DIR/totaltext_b2_context_init.pth"
```

4. Run one complete training trajectory (the default seed is `20260723`):

```bash
bash scripts/train_main.sh totaltext 20260723
bash scripts/train_main.sh icdar2015 20260723
bash scripts/train_main.sh ctw1500 20260723
```

The release uses the manuscript's selected iteration budgets: 250 for Total-Text, 1,000 for ICDAR 2015, and 3,000 for CTW1500.  The scripts use AMP and accept `DEEPSOLO_SEM_GPUS` (default: 8).  A Slurm cluster can use `sbatch scripts/submit_train.sbatch <dataset> <seed>`.

5. Evaluate the exported `inference/text_results.json` with the same dataset-specific reference protocol:

```bash
python evaluation/evaluate.py --dataset totaltext \
  --prediction-json outputs/totaltext/seed_20260723/inference/text_results.json \
  --output-dir outputs/totaltext/seed_20260723/official_eval \
  --bridge-root "$DEEPSOLO_SEM_BRIDGE_ROOT"
```

The evaluator reports `None`/`Full` for Total-Text, `Strong`/`Weak`/`Generic`/`None` for ICDAR 2015, and `None`/`Full` for CTW1500.  CTW1500 is evaluated with `word_spotting=False`, which is the manuscript protocol.

## Reproduction expectations

The original reported aggregates are multi-seed results.  Distributed CUDA training is stochastic; a fresh run should be assessed against the reported multi-seed mean and standard deviation rather than expected to reproduce every decimal from a historical run.  For an exact reported checkpoint evaluation, use the released final checkpoint and its corresponding prediction file when these artifacts are deposited.

## Upstream code and data

The model builds on the DeepSolo/AdelaiDet codebase.  See `UPSTREAM_AND_LICENSES.md` before redistribution.  Cite DeepSolo, ViTAEv2, TextOCR, and the benchmark datasets in addition to this work.
