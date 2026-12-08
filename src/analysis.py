"""Bootstrap intervals and plug-in diagnostics from per-trajectory estimates.

Reads the NPZ written next to a summary CSV and writes two derived tables:

* ``*_bootstrap.csv``: percentile-bootstrap 95% intervals for RMSE and for the
  across-trajectory standard deviation of the error, per design/phi/k/kind.
* ``*_diagnostics.csv``: mean KL error, mean Gaussian plug-in error, the
  residual, and two shares of the mean KL error, per design/phi/k/kind. The
  shares are defined as ``plugin_share = mean_plugin_error / mean_kl_error``
  and ``residual_share = residual / mean_kl_error``; they are signed ratios to
  the mean KL error and sum to one by construction. ``abs_residual_share`` is
  kept as ``|residual| / |mean_kl_error|`` for the originally committed table.

The bootstrap and its seed are fixed so the tables are reproducible from the
stored trajectories.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261207
CONFIDENCE_LEVEL = 0.95
GROUP_COLUMNS = ("design", "phi", "k", "kind")


def load_trajectories(path: Path) -> pd.DataFrame:
    """Load a per-trajectory NPZ into a DataFrame."""
    with np.load(path, allow_pickle=False) as data:
        return pd.DataFrame({name: data[name] for name in data.files})


def bootstrap_intervals(
    errors: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = CONFIDENCE_LEVEL,
) -> dict[str, float]:
    """Percentile-bootstrap intervals for RMSE and the standard deviation."""
    errors = np.asarray(errors, dtype=float)
    rng = np.random.default_rng(seed)
    n = errors.size
    rmse_samples = np.empty(n_resamples)
    std_samples = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = errors[rng.integers(0, n, n)]
        rmse_samples[i] = np.sqrt(np.mean(sample**2))
        std_samples[i] = sample.std(ddof=1)
    alpha = (1.0 - level) / 2.0
    rmse_low, rmse_high = np.percentile(rmse_samples, [100 * alpha, 100 * (1 - alpha)])
    std_low, std_high = np.percentile(std_samples, [100 * alpha, 100 * (1 - alpha)])
    return {
        "n": n,
        "bias": float(errors.mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "rmse_low": float(rmse_low),
        "rmse_high": float(rmse_high),
        "std": float(errors.std(ddof=1)),
        "std_low": float(std_low),
        "std_high": float(std_high),
    }


def bootstrap_table(
    trajectories: pd.DataFrame,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Build the bootstrap table, one row per design/phi/k/kind cell."""
    rows = []
    for group_index, (keys, group) in enumerate(
        trajectories.groupby(list(GROUP_COLUMNS), sort=False)
    ):
        errors = group["estimate"].to_numpy() - group["target"].to_numpy()
        intervals = bootstrap_intervals(
            errors,
            n_resamples=n_resamples,
            seed=np.random.SeedSequence([seed, group_index]),
        )
        design, phi, k, kind = keys
        rows.append(
            {
                "estimator": group["estimator"].iloc[0],
                "design": design,
                "phi": phi,
                "k": k,
                "kind": kind,
                **intervals,
            }
        )
    return pd.DataFrame(rows)


def diagnostics_table(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Decompose the mean KL error into a plug-in part and a residual part.

    The two share columns are ratios to the mean KL error, so they sum to one
    (for a non-zero denominator) and carry the same sign conventions as the
    error itself. A negative mean KL error therefore yields a positive
    plug-in share, not a negative "explained" fraction.
    """
    rows = []
    for keys, group in trajectories.groupby(list(GROUP_COLUMNS), sort=False):
        design, phi, k, kind = keys
        mean_kl_error = float(
            (group["estimate"] - group["target"]).mean()
        )
        mean_plugin_error = float(group["plugin_error"].mean())
        residual = mean_kl_error - mean_plugin_error
        if mean_kl_error != 0:
            plugin_share = mean_plugin_error / mean_kl_error
            residual_share = residual / mean_kl_error
            abs_residual_share = abs(residual) / abs(mean_kl_error)
        else:
            plugin_share = residual_share = abs_residual_share = np.nan
        rows.append(
            {
                "estimator": group["estimator"].iloc[0],
                "design": design,
                "phi": phi,
                "k": k,
                "kind": kind,
                "n": int(group.shape[0]),
                "mean_kl_error": mean_kl_error,
                "mean_plugin_error": mean_plugin_error,
                "residual": residual,
                "plugin_share": float(plugin_share),
                "residual_share": float(residual_share),
                "abs_residual_share": float(abs_residual_share),
            }
        )
    return pd.DataFrame(rows)


def _output_paths(trajectories_path: Path) -> tuple[Path, Path]:
    stem = trajectories_path.stem.removesuffix("_trajectories")
    base = trajectories_path.with_name(stem)
    return (
        base.with_name(f"{base.name}_bootstrap.csv"),
        base.with_name(f"{base.name}_diagnostics.csv"),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectories",
        type=Path,
        default=Path("results/full_kl_k4_seed0_trajectories.npz"),
    )
    parser.add_argument("--bootstrap-out", type=Path)
    parser.add_argument("--diagnostics-out", type=Path)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()

    trajectories = load_trajectories(args.trajectories)
    default_bootstrap, default_diagnostics = _output_paths(args.trajectories)
    bootstrap_out = args.bootstrap_out or default_bootstrap
    diagnostics_out = args.diagnostics_out or default_diagnostics

    bootstrap = bootstrap_table(
        trajectories, n_resamples=args.resamples, seed=args.seed
    )
    diagnostics = diagnostics_table(trajectories)
    bootstrap.to_csv(bootstrap_out, index=False)
    diagnostics.to_csv(diagnostics_out, index=False)
    print("saved", bootstrap_out)
    print("saved", diagnostics_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
