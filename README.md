# Kernel-based estimation of functional causal effects with nuisance phase variation

For trajectories compared at common times, KRR-ID estimates the mean curve under each treatment. KRR-AD selects an output operator by validation. When timing is a nuisance, the KRR quotient estimator finds an amplitude center by minimizing the adjusted mean squared Fisher–Rao distance.

## Getting started

Run from the repository root in a Python environment with the [listed dependencies](requirements.txt). We used Python 3.13.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests
```

[The demo](demo.py) estimates a common-time effect curve and a two-peak amplitude contrast. For a binary treatment, the same covariate sample is used to estimate both mean curves.

```python
from KernelRidgeRegressionCausalEstimator import KernelRidgeRegressionCausalEstimator

# X contains baseline covariates, D the treatment and Y one trajectory per row.
model = KernelRidgeRegressionCausalEstimator(lambd1=0.001, treatment="discrete")
model.fit(X, D=D, Y=Y)
mu0, mu1 = model.partial_mean([0, 1])
delta = mu1 - mu0
```

For continuous treatment, use `treatment="continuous"` and pass the desired doses to `partial_mean`. For amplitude estimation, `causal_risk` applies the fitted weights to candidate losses. The general `quotient_center` solver uses numerical alignment. The two-peak examples use exact four-run distances and a constrained numerical search.

## Reproducing the experiments

Run `python examples/reproduce.py` from the repository root for all synthetic studies. Add `--include-wearable` to include the [Parkinson@Home](data%20-%20PD%40Home/) analysis. Results are saved under `results/`.

| Experiment | Command |
| --- | --- |
| Binary treatment and output regularization | `python examples/binary_common.py` |
| Two-peak amplitude recovery and timing-only effects (cross-validated KRR) | `python examples/two_peak.py` |
| Continuous treatment with functional covariates | `python examples/continuous.py` |
| Parkinson@Home gait and tremor | `python examples/parkinsons.py` |
| Global and local DR-GATE compared with KRR | `python examples/calibration.py` |
| Amplitude estimation under increasing phase variation | `python examples/registration.py` |
| Two-peak baseline with fixed KRR penalties | `python examples/two_peak_baseline.py` |

`two_peak.py` also reports the error of the [phase-centered curve contrast](https://arxiv.org/abs/2610.35180) against its own population reference.

## Citing This Work

If you use these estimators in your research, please cite the paper below.

Yordan P. Raykov, Hengrui Luo, Justin D. Strait and Wasiur R. KhudaBukhsh (2025). *Kernel-based estimation of functional causal effects with nuisance phase variation*. [arXiv:2503.05024](https://arxiv.org/abs/2503.05024).

### Parkinson@Home validation study

Evers, L.J., Raykov, Y.P., Krijthe, J.H., Silva de Lima, A.L., Badawy, R., Claes, K., Heskes, T.M., Little, M.A., Meinders, M.J. and Bloem, B.R. (2020). *Real-life gait performance as a digital biomarker for motor fluctuations: the Parkinson@Home validation study*. **Journal of Medical Internet Research**, 22(10), p.e19068.

### Scalar kernel ridge regression for causal effects

Singh, R., Xu, L., & Gretton, A. (2024). *Kernel methods for causal functions: dose, heterogeneous and incremental response curves*. **Biometrika**, 111(2), 497–516.


[GNU General Public License v3](LICENSE)
