# Main evaluation checkpoints

Download the released checkpoint archive from the link in the repository
README and use each checkpoint directly for evaluation with its corresponding
configuration.

| Dataset | Configuration | Checkpoint | Expected official evaluation |
| --- | --- | --- | --- |
| Total-Text | `configs/totaltext.yaml` | `deepsolo_sem_totaltext_iter250.pth` | None / Full |
| ICDAR 2015 | `configs/icdar2015.yaml` | `deepsolo_sem_icdar2015_iter1000.pth` | Strong / Weak / Generic / None |
| CTW1500 | `configs/ctw1500.yaml` | `deepsolo_sem_ctw1500_iter3000.pth` | None / Full |

Run the model in `--eval-only` mode with `MODEL.WEIGHTS` set to the released
checkpoint. The command and dataset-specific evaluator invocation are given in
the README.
