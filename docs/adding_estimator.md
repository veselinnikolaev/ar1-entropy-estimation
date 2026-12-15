# Adding an entropy estimator

Estimators live in `src/estimator.py`. The registry `ESTIMATORS` maps a short
name to a plain function, and the command line selects that name with
`--estimator`.

## Contract

A registered function has the signature

```python
def my_estimator(values, **params) -> float: ...
```

* `values` is a one-dimensional NumPy array of the retained observations, in
  time order. The runner passes only these values: no time index, sampling
  interval, dependence parameter, or true entropy is supplied.
* `params` are optional keyword arguments such as `k_nn`.
* The return value is the estimated differential entropy in nats.

The runner supplies the true marginal entropy separately from `src.theory`;
it always targets `h(X) = 0.5 ln(2 pi e sigma^2)`, because thinning preserves
the Gaussian marginal distribution.

## Registration

Register the function with the decorator:

```python
from src.estimator import register_estimator


@register_estimator("my_estimator")
def my_estimator(values, *, k_nn=4): ...
```

Names must be unique. Restarting Python or importing a module that applies the
decorator is enough; no other file needs editing. The CLI choice list and the
result metadata are derived from `ESTIMATORS`.

## Running it

```bash
uv run python -m experiments.run_simulation --estimator my_estimator --k_nn 4 --seed 0
```

The summary CSV contains an `estimator` column with the registered name, and
the companion JSON records `estimator`, the parameters actually passed to the
function, any ignored runner options, and the git commit plus whether the
working tree was dirty before the run wrote its outputs. A per-trajectory NPZ
file is written next to the summary.

## Parameters

`make_estimator(name, params)` passes `params` through to the keyword arguments
declared by the function. A function with `**kwargs` receives all of them. A
function without `**kwargs` receives only its declared parameters. The
runner-level options in `RUNNER_OPTIONS` (currently `k_nn`, because the CLI
always supplies `--k_nn` with a default) are dropped if the function does not
declare them; the runner prints a warning and records them under
`ignored_runner_options` in the metadata JSON. Any other parameter the function
does not accept raises `ValueError` instead of being silently dropped, so a typo
in the configuration fails loudly. Keep defaults in the function signature so
the runner can omit a parameter.

## Tests

Add a small deterministic test in `tests/`. A dummy estimator that records the
arrays it receives is a useful check that the runner passes one-dimensional
retained values only. Run the suite with:

```bash
uv run pytest
```
