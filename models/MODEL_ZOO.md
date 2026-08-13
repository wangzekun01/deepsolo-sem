# Released checkpoints and training initializations

The archives linked in the repository README contain the main evaluation
checkpoints and the dataset-specific training initializations. Use each
evaluation checkpoint directly with its corresponding configuration.

| Dataset | Configuration | Checkpoint | Expected official evaluation |
| --- | --- | --- | --- |
| Total-Text | `configs/totaltext.yaml` | `deepsolo_sem_totaltext_iter250.pth` | None / Full |
| ICDAR 2015 | `configs/icdar2015.yaml` | `deepsolo_sem_icdar2015_iter1000.pth` | Strong / Weak / Generic / None |
| CTW1500 | `configs/ctw1500.yaml` | `deepsolo_sem_ctw1500_iter3000.pth` | None / Full |

Run the model in `--eval-only` mode with `MODEL.WEIGHTS` set to the released
checkpoint. The command and dataset-specific evaluator invocation are given in
the README.

## Training initializations

`DeepSolo-Sem_training_initializations.tar` contains the following files:

| File | Purpose |
| --- | --- |
| `train_init_totaltext.pth` | Visual-model and 38-class BiGRU initialization for Total-Text. |
| `train_init_icdar2015.pth` | Visual-model and 38-class BiGRU initialization for ICDAR 2015. |
| `train_init_ctw1500.pth` | Visual-model and 97-class BiGRU initialization for CTW1500. |
| `bigru_38class.pth` | Standalone 38-class BiGRU context state for inspection or re-creation. |
| `bigru_97class.pth` | Standalone 97-class BiGRU context state for inspection or re-creation. |

Pass the dataset-specific `train_init_*.pth` to `scripts/train_main.sh`. The
standalone BiGRU files are not required for downstream training because their
states are already included in the corresponding merged initialization.
