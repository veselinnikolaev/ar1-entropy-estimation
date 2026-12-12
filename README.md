# Observation Frequency and Entropy Estimation for a Gaussian AR(1) Process

[![tests](https://github.com/veselinnikolaev/ar1-entropy-estimation/actions/workflows/tests.yml/badge.svg)](https://github.com/veselinnikolaev/ar1-entropy-estimation/actions/workflows/tests.yml)

BSP3, University of Luxembourg. Studies how thinning (recording every k-th value)
affects nearest-neighbour entropy estimation for a stationary Gaussian AR(1) process with
known marginal entropy h(X) = 0.5 ln(2*pi*e*sigma^2).

## Layout
- `docs/`: project brief, research notes (Parts A-G) and the report (`report.tex`, `report.pdf`)
- `src/generator.py`: stationary AR(1) simulation and thinning
- `src/theory.py`: true entropy, integrated autocorrelation time, entropy rate
- `src/estimator.py`: estimator registry (`ESTIMATORS`) with the one-dimensional Kozachenko-Leonenko estimator (Eq. 34 of the notes)
- `src/experiment.py`: grid runner (bias, RMSE, std over R trajectories, with iid controls)
- `src/iid.py`: matched iid comparison tables
- `src/analysis.py`: bootstrap intervals and plug-in diagnostics from the per-trajectory NPZ
- `src/plots.py`: figures from the result CSVs
- `experiments/run_simulation.py`: command-line entry point for the grid
- `experiments/run_iid_sanity.py`: iid N(0,1) sanity check of the estimator
- `tests/`: estimator, generator, and experiment tests
- `results/<run>/<seed>/`: summary CSV, metadata JSON, per-trajectory NPZ, and derived bootstrap and diagnostics tables
- `results/iid_sanity/`: output of the iid sanity check
- `figures/`: generated plots

## Setup
```bash
uv sync
```

## Experimental design
- phi in {0, 0.5, 0.9, 0.99}, k in {1, 2, 5, 10, 20, 50}, sigma = 1, R = 500 trajectories per cell
- Estimator: one-dimensional Kozachenko-Leonenko with k_nn = 4, the same for every cell
- `fixed_n`: N = 1000 retained points (simulate N*k steps)
- `fixed_L`: total length L = 20000 (retain L/k points)
- Each trajectory is paired with an iid N(0, sigma^2) control of the same retained size
- Per-cell random streams are spawned from `SeedSequence(seed)`; full runs use seeds 0, 1, 2...

## Reproducing the results

From the repository root:

```bash
uv sync
uv run pytest
uv run python -m experiments.run_simulation --estimator kl --k_nn 4 --seed 0
uv run python -m src.analysis --trajectories results/full_kl_k4/seed0/full_kl_k4_seed0_trajectories.npz
uv run python -m src.plots --pattern "results/full_kl_k4/seed0/full_kl_k4_seed0.csv"
uv run python -m experiments.run_iid_sanity
uv run python -m experiments.run_simulation --validate-results
```

A quick smoke run (small R, two values each of phi and k) is available with
`uv run python -m experiments.run_simulation --quick`; it is not used in the report.

Each results CSV has a same-stem metadata JSON recording the run timestamp, git commit,
whether the working tree was dirty, estimator and parameters, k_nn, seed, R, the phi and
k grids, the design sizes, and library versions. The seed-0 run also writes
`<name>_trajectories.npz` (one row per trajectory), which `src.analysis` uses to produce
`<name>_bootstrap.csv` and `<name>_diagnostics.csv`.

Reference environment: Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, pandas 3.1.1.
Re-running seed 0 reproduces `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` exactly
(SHA256 `C7CEFFFC26F6A48F5747D40961FDC004A0C965AD1C72AF6F0668DB7031C5F6DC`).

`--validate-results` is a read-only check: every summary CSV under `results/` must have a
same-stem metadata JSON and a header containing the columns the grid runner emits. Derived
tables (`*_bootstrap.csv`, `*_diagnostics.csv`) are excluded. It exits 0 only if at least
one CSV was checked and nothing was flagged.

## Per-trajectory NPZ

Arrays: `estimator, design, phi, k, L, n_ret, kind, r, estimate, sample_var, target,
plugin_error`. `r` is the trajectory index, `target` the true marginal entropy,
`sample_var` the retained-sample variance (`ddof=1`), and `plugin_error` the Gaussian
plug-in error.

```python
import numpy as np

with np.load(
    "results/full_kl_k4/seed0/full_kl_k4_seed0_trajectories.npz", allow_pickle=False
) as data:
    estimates = data["estimate"]  # shape (48000,)
```

## License
MIT, see `LICENSE`. Citation metadata is in `CITATION.cff`.