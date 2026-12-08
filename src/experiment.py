import numpy as np
import pandas as pd

from src.generator import generate_ar1_process, thin_series


def gaussian_plugin_error(sample_var, target):
    """Gaussian plug-in error 0.5*ln(2*pi*e*s2) - h, NaN when s2 <= 0."""
    sample_var = np.asarray(sample_var, dtype=float)
    out = np.full(sample_var.shape, np.nan)
    valid = sample_var > 0
    out[valid] = 0.5 * np.log(2.0 * np.pi * np.e * sample_var[valid]) - target
    return out


def one_cell(design, phi, k, size, R, sigma, est, rng):
    """fixed_n: size = retained N (simulate size*k). fixed_L: size = total length."""
    L = size * k if design == "fixed_n" else size
    if design == "fixed_L" and L % k:
        raise ValueError(
            f"fixed_L requires k to divide L, got L={L}, k={k}; "
            "thinning would not retain exactly L/k points"
        )
    h = est.target(sigma, phi)
    ar, iid = np.empty(R), np.empty(R)
    var_ar, var_iid = np.empty(R), np.empty(R)
    trajectory_rows = []
    for r in range(R):
        y = thin_series(generate_ar1_process(L, phi, sigma, rng), k)
        z = rng.normal(0, sigma, len(y))  # matched-size iid control
        ar[r] = est.estimate(y)
        iid[r] = est.estimate(z)
        var_ar[r] = np.var(y, ddof=1)
        var_iid[r] = np.var(z, ddof=1)
        for kind, values, estimate, sample_var in (
            ("ar1", y, ar[r], var_ar[r]),
            ("iid", z, iid[r], var_iid[r]),
        ):
            trajectory_rows.append(
                {
                    "estimator": est.name,
                    "design": design,
                    "phi": phi,
                    "k": k,
                    "L": L,
                    "n_ret": len(values),
                    "kind": kind,
                    "r": r,
                    "estimate": estimate,
                    "sample_var": sample_var,
                    "target": h,
                    "plugin_error": float(
                        gaussian_plugin_error(sample_var, h)
                    ),
                }
            )
    rows = []
    for kind, v in (("ar1", ar), ("iid", iid)):
        e = v - h
        rows.append(
            {
                "estimator": est.name,
                "design": design,
                "phi": phi,
                "k": k,
                "L": L,
                "n_ret": len(y),
                "kind": kind,
                "R": R,
                "bias": e.mean(),
                "rmse": np.sqrt((e**2).mean()),
                "std": e.std(ddof=1),
            }
        )
    return rows, pd.DataFrame(trajectory_rows)


def run_grid(
    est, designs, phis, ks, sizes, R=500, sigma=1.0, seed=0, return_trajectories=False
):
    cells = [(d, p, k) for d in designs for p in phis for k in ks]
    seeds = np.random.SeedSequence(seed).spawn(len(cells))
    rows = []
    trajectory_frames = []
    for (d, p, k), s in zip(cells, seeds):
        cell_rows, cell_trajectories = one_cell(
            d, p, k, sizes[d], R, sigma, est, np.random.default_rng(s)
        )
        rows += cell_rows
        trajectory_frames.append(cell_trajectories)
        print(f"done {d} phi={p} k={k}", flush=True)
    summary = pd.DataFrame(rows)
    if return_trajectories:
        trajectories = pd.concat(trajectory_frames, ignore_index=True)
        return summary, trajectories
    return summary
