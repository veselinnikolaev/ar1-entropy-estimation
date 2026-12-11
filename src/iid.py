"""Matched-IID controls and the IID N(0, 1) estimator sanity check.

The experiment runner already pairs every AR(1) trajectory with an independent
Gaussian sample of the same retained size and the same marginal variance
``sigma**2``. This module adds two reusable pieces on top of that design:

* :func:`iid_gaussian_estimates` draws IID ``N(0, 1)`` samples and evaluates the
  registered Kozachenko-Leonenko estimator on each one.
* :func:`sanity_summary` summarises those estimates against the theoretical
  entropy ``0.5 * ln(2 * pi * e)`` with a percentile-bootstrap interval.
* :func:`matched_iid_table` condenses the per-trajectory AR(1) and IID controls
  into the bias/RMSE/std comparison table used in the report.

Everything is deterministic for a fixed seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.estimator import kozachenko_leonenko
from src.theory import theoretical_marginal_entropy

BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE_LEVEL = 0.95
SANITY_BOOTSTRAP_SEED = 20261211


def iid_gaussian_estimates(
    n: int, replications: int, *, k_nn: int = 4, seed: int = 0
) -> np.ndarray:
    """Estimate the entropy of ``replications`` IID ``N(0, 1)`` samples of size ``n``.

    The samples and their estimates are drawn sequentially from one
    ``SeedSequence(seed)`` stream, so the result is reproducible. ``k_nn`` is
    used for every replication; it is not varied between samples.
    """
    if n <= k_nn:
        raise ValueError(f"n={n} must be strictly greater than k_nn={k_nn}")
    if replications < 1:
        raise ValueError(f"replications must be >= 1, got {replications}")
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return np.array(
        [
            kozachenko_leonenko(rng.normal(0.0, 1.0, n), k_nn=k_nn)
            for _ in range(replications)
        ]
    )


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int | np.random.SeedSequence = SANITY_BOOTSTRAP_SEED,
    level: float = CONFIDENCE_LEVEL,
) -> tuple[float, float]:
    """Percentile-bootstrap interval for the mean of ``values``."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("values must be a one-dimensional array with >= 2 entries")
    rng = np.random.default_rng(
        np.random.SeedSequence(seed) if isinstance(seed, int) else seed
    )
    size = values.size
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        means[i] = values[rng.integers(0, size, size)].mean()
    alpha = (1.0 - level) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)


def sanity_summary(
    estimates: np.ndarray,
    *,
    n: int,
    k_nn: int,
    seed: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    level: float = CONFIDENCE_LEVEL,
) -> dict[str, float | int]:
    """Summarise IID ``N(0, 1)`` estimates against the theoretical entropy."""
    estimates = np.asarray(estimates, dtype=float)
    if estimates.ndim != 1 or estimates.size < 2:
        raise ValueError("estimates must be a one-dimensional array with >= 2 entries")
    theory = float(theoretical_marginal_entropy(1.0))
    average = float(estimates.mean())
    bias = average - theory
    low, high = bootstrap_mean_interval(
        estimates,
        n_resamples=n_resamples,
        seed=np.random.SeedSequence([seed, SANITY_BOOTSTRAP_SEED]),
        level=level,
    )
    errors = estimates - theory
    return {
        "n": int(n),
        "replications": int(estimates.size),
        "k_nn": int(k_nn),
        "neighbours_used": int(k_nn),
        "seed": int(seed),
        "bootstrap_seed_components": [int(seed), int(SANITY_BOOTSTRAP_SEED)],
        "average": average,
        "theory": theory,
        "bias": bias,
        "bias_ci_low": float(low - theory),
        "bias_ci_high": float(high - theory),
        "average_ci_low": low,
        "average_ci_high": high,
        "std": float(errors.std(ddof=1)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bootstrap_resamples": int(n_resamples),
        "confidence_level": float(level),
    }


def _summary(errors: np.ndarray) -> dict[str, float]:
    errors = np.asarray(errors, dtype=float)
    return {
        "bias": float(errors.mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "std": float(errors.std(ddof=1)),
    }


def matched_iid_table(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Build a bias/RMSE/std table of AR(1) cells against pooled IID controls.

    One row is emitted per ``design/k/metric``. The ``ar1_phi_*`` columns hold
    the AR(1) summary for each dependence strength, and ``iid`` holds the
    matched IID control pooled over the four per-phi control draws (same
    retained size and same marginal variance within a design/k cell).
    """
    required = {"design", "k", "n_ret", "phi", "kind", "estimate", "target"}
    missing = required - set(trajectories.columns)
    if missing:
        raise ValueError(f"missing trajectory columns: {', '.join(sorted(missing))}")

    rows = []
    for (design, k), group in trajectories.groupby(["design", "k"], sort=False):
        ar1 = group[group["kind"] == "ar1"]
        iid = group[group["kind"] == "iid"]
        if ar1.empty or iid.empty:
            continue
        iid_summary = _summary(iid["estimate"].to_numpy() - iid["target"].to_numpy())
        per_phi = {
            float(phi): _summary(
                cell["estimate"].to_numpy() - cell["target"].to_numpy()
            )
            for phi, cell in ar1.groupby("phi", sort=True)
        }
        for metric in ("bias", "rmse", "std"):
            row: dict[str, object] = {
                "design": design,
                "k": int(k),
                "n_ret": int(group["n_ret"].iloc[0]),
                "metric": metric,
                "iid": iid_summary[metric],
            }
            for phi, stats in per_phi.items():
                row[f"ar1_phi_{phi:g}"] = stats[metric]
            rows.append(row)
    columns = ["design", "k", "n_ret", "metric"]
    phi_columns = sorted(
        (name for name in (rows[0] if rows else {}) if name.startswith("ar1_phi_")),
        key=lambda name: float(name.removeprefix("ar1_phi_")),
    )
    return pd.DataFrame(rows, columns=[*columns, *phi_columns, "iid"])
