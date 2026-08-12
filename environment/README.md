# Tested software environment

The submitted-method release was run on Linux with:

| Component | Tested version |
| --- | --- |
| Python | 3.8.20 |
| PyTorch | 1.9.0+cu111 |
| torchvision | 0.10.0+cu111 |
| CUDA runtime | 11.1 |
| Detectron2 | 0.6+cu111 |
| fvcore / iopath / yacs | 0.1.5.post20221221 / 0.1.9 / 0.1.8 |

`conda-linux-64-explicit.txt` is the exact Conda package export from the tested server.  Create a clean Linux environment from it when its package URLs remain available:

```bash
conda create --name deepsolo-sem --file environment/conda-linux-64-explicit.txt
conda activate deepsolo-sem
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install detectron2==0.6+cu111 -f \
  https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.9/index.html
pip install -r code/requirements.txt
pip install -e code
```

If the cluster uses a different CUDA toolchain, rebuild Detectron2 and the local AdelaiDet extension against the installed PyTorch/CUDA combination before running `scripts/verify_release.py`.

The local extension compilation also requires the system C development header
`crypt.h` (for example, the `libcrypt-dev` package on Debian/Ubuntu systems).
If a restricted cluster omits that header, ask the administrator to provide the
development package rather than copying a compiled extension from a different
system.  The release archive intentionally does not ship architecture-specific
binary extensions.
