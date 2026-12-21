# Physics-Informed Residual Flows

[![ICML 2026](https://img.shields.io/badge/ICML-2026-blue.svg)](https://proceedings.mlr.press/v306/abijuru26a.html)
[![PMLR](https://img.shields.io/badge/PMLR-v306-4b44ce.svg)](https://proceedings.mlr.press/v306/abijuru26a.html)
[![PDF](https://img.shields.io/badge/PDF-Download-b31b1b.svg)](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abijuru26a/abijuru26a.pdf)

**Jephte Abijuru, Mayank Nagda, Phil Ostheimer, Sebastian Josef Vollmer, Marius Kloft, Sophie Fellenz**

Official JAX implementation of *Physics-Informed Residual Flows* (ICML 2026).

## Installation

```bash
git clone https://github.com/jeph864/resflows.git
cd resflows
pip install -e .
```

For GPU acceleration, install the CUDA-enabled JAX wheel matching your environment. Run `pytest` to verify the setup.

## Reproducing Experiments

Run any benchmark config with `experiments/sweep_train.py`:

```bash
# O-PINN
python experiments/sweep_train.py --config experiments/configs/node_convection.yaml
python experiments/sweep_train.py --config experiments/configs/node_wave.yaml
python experiments/sweep_train.py --config experiments/configs/node_reaction.yaml

# ResPINN
python experiments/sweep_train.py --config experiments/configs/respinn_convection.yaml
```

Pass `--device cuda:0` (or `cpu`) to override the default device.

## Results

Relative $L_1$ / $L_2$ errors ($d = 64$, `float32`, `optax.lbfgs`, $101 \times 101$ collocation grid, $401 \times 401$ evaluation grid):

| Model | Params | Convection ($c = 50$) | Wave ($c = 3$) | Reaction ($c = 5$) |
| :--- | ---: | :---: | :---: | :---: |
| ResPINN | 25,413 | 0.0016 / 0.0018 | 0.0043 / 0.0044 | 0.0011 / 0.0025 |
| O-PINN (single) | 8,833 | 0.0061 / 0.0073 | 0.0043 / 0.0045 | 0.0031 / 0.0065 |
| O-PINN (coupled) | 7,105 | 0.0005 / 0.0006 | 0.0024 / 0.0025 | 0.0041 / 0.0090 |

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@InProceedings{pmlr-v306-abijuru26a,
  title     = {Physics-Informed Residual Flows},
  author    = {Abijuru, Jephte and Nagda, Mayank and Ostheimer, Phil and Vollmer, Sebastian Josef and Kloft, Marius and Fellenz, Sophie},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {185--210},
  year      = {2026},
  volume    = {306},
  month     = {July},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/abijuru26a.html}
}
```
