# Model and initialization manifest

The code archive intentionally excludes large weight files.  A complete training run requires one **merged initialization** per dataset: the matching official DeepSolo visual checkpoint plus the frozen, denoising-pretrained BiGRU VSAM context tensors.  The training script verifies the SHA-256 digest before use.

Place the following files in the directory passed as `DEEPSOLO_SEM_INIT_DIR`.

| Dataset | Expected file | SHA-256 | Base backbone | Main training budget |
| --- | --- | --- | --- | --- |
| Total-Text | `totaltext_b2_context_init.pth` | `a4a0c1bd5f1deddb0c71df73c5c7f8be37ab6c26949a925ae0bfa40409171bbd` | official ViTAEv2-S/TextOCR | 250 iterations |
| ICDAR 2015 | `icdar2015_b2_context_init.pth` | `5bbdcbeb11cc60d09c43ac94faa5e92b85a02ee5f6a0c14532b4e2f269524596` | official ViTAEv2-S/TextOCR | 1,000 iterations |
| CTW1500 | `ctw1500_b2_context_init.pth` | `4d30bf901b879b709133883875c02349b0f17240709e72c50bbb3db1e6d776e0` | official ResNet-50 | 3,000 iterations |

Each merged initialization contains 24 keys below `detection_transformer.semantic_fusion.*`, including `char_embedding`, positional prompts, the two-layer bidirectional GRU, its projection, and the semantic classifier.  The visual component is initialized from the matching official DeepSolo checkpoint; the BiGRU context is frozen during the downstream benchmark run.

## Recreating an initialization from public ingredients

`code/tools/pretrain_softchar_denoiser.py` implements the denoising pretraining procedure and merges the selected frozen semantic tensors into a supplied official DeepSolo checkpoint.  It consumes train-only encoded transcription annotations; it never reads benchmark test annotations.

For the 38-class ViTAEv2-S variants, use the TextOCR training transcriptions together with the Total-Text training transcriptions, matching the manuscript disclosure.  For CTW1500, use a train-only transcription JSON encoded in the 97-class CTW vocabulary.  The relevant invocation has the following form:

```bash
python code/tools/pretrain_softchar_denoiser.py \
  --train-json /path/to/train_only_transcriptions.json \
  --official-checkpoint /path/to/official_deepsolo_checkpoint.pth \
  --output-dir weights/context_pretrain \
  --num-classes 38 --blank-index 37 --sequence-length 25 \
  --steps 5000 --seed 20260719
```

For CTW1500 use `--num-classes 97 --blank-index 96 --sequence-length 50`.  The script writes `official_plus_softchar_text_denoiser.pth`; rename it to the corresponding filename in the table only after confirming its SHA-256 against the released artifact.  A future public checkpoint deposit should distribute the three immutable merged initialization files and the final seed checkpoints alongside this code.

## Official source checkpoints

The merged initializations originate from the official DeepSolo checkpoints:

- Total-Text: `tt_vitaev2-s_finetune_synth-tt-mlt-13-15-textocr.pth`;
- ICDAR 2015: `ic15_vitaev2-s_finetune_synth-tt-mlt-13-15-textocr.pth`;
- CTW1500: the official ResNet-50 CTW1500 initialization used by the published DeepSolo configuration.

Obtain the official weights from the original DeepSolo project under its terms.  Do not substitute a different backbone, language model, router, or post-processing module for the submitted-method reproduction.
