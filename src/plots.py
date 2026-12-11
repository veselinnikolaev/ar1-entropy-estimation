import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = [
    ("bias", "Bias (est - true)"),
    ("rmse", "RMSE"),
    ("std", "Std across trajectories"),
]


def _bootstrap_errors(bootstrap, design, estimator, phi, ks, metric, values):
    """Return asymmetric bootstrap error bars aligned with ``ks``, or None."""
    if bootstrap is None:
        return None
    table = bootstrap[
        (bootstrap["design"] == design)
        & (bootstrap["kind"] == "ar1")
        & (bootstrap["estimator"] == estimator)
        & (bootstrap["phi"] == phi)
    ].set_index("k")
    if not set(ks).issubset(table.index):
        return None
    low = table.loc[ks, f"{metric}_low"].to_numpy()
    high = table.loc[ks, f"{metric}_high"].to_numpy()
    return np.vstack([np.maximum(values - low, 0.0), np.maximum(high - values, 0.0)])


def plot_design(df, design, estimator, outdir, bootstrap=None):
    d = df[(df.design == design) & (df.estimator == estimator)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for ax, (col, label) in zip(axes, METRICS):
        for phi, g in d[d.kind == "ar1"].groupby("phi"):
            g = g.sort_values("k")
            if col == "bias":
                se = 1.96 * g["std"] / np.sqrt(g["R"])  # 95% CI of the mean error
                ax.errorbar(
                    g.k, g[col], yerr=se, marker="o", capsize=2, label=f"phi={phi}"
                )
                continue
            yerr = _bootstrap_errors(
                bootstrap,
                design,
                estimator,
                phi,
                g.k.to_numpy(),
                col,
                g[col].to_numpy(),
            )
            if yerr is None:
                ax.plot(g.k, g[col], marker="o", label=f"phi={phi}")
            else:
                ax.errorbar(
                    g.k,
                    g[col],
                    yerr=yerr,
                    marker="o",
                    capsize=2,
                    label=f"phi={phi}",
                )
        # iid control does not depend on phi, so average over phi
        iid = d[d.kind == "iid"].groupby("k")[col].mean().sort_index()
        ax.plot(iid.index, iid.values, "k--", label="iid control")
        ax.set_xscale("log")
        ax.set_xlabel("thinning step k")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        if col == "bias":
            ax.axhline(0, color="gray", lw=0.8)
        else:
            ax.set_yscale("log")
    axes[0].legend()
    fig.suptitle(f"{design} | estimator={estimator}")
    fig.tight_layout()
    out = Path(outdir) / f"{design}_{estimator}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def plot_iid_comparison(df, outdir):
    """Plot AR(1) and matched-IID summaries side by side per interval.

    One panel per design and metric, with the thinning interval ``k`` on the
    horizontal axis. Coloured lines are AR(1) cells for each ``phi``; the heavy
    black dashed line is the matched IID control (same retained size and same
    marginal variance), so the reader can compare the two directly at every
    interval.
    """
    designs = [d for d in ("fixed_n", "fixed_L") if d in set(df.design)]
    if not designs:
        raise SystemExit("no supported design in input")
    fig, axes = plt.subplots(
        len(designs), len(METRICS), figsize=(15, 4 * len(designs)), squeeze=False
    )
    for row, design in enumerate(designs):
        d = df[df.design == design]
        for col, (metric, label) in enumerate(METRICS):
            ax = axes[row, col]
            for phi, g in d[d.kind == "ar1"].groupby("phi"):
                g = g.sort_values("k")
                ax.plot(g.k, g[metric], marker="o", label=f"AR(1) phi={phi}")
            iid = d[d.kind == "iid"].groupby("k")[metric].mean().sort_index()
            ax.plot(
                iid.index,
                iid.values,
                color="black",
                linestyle="--",
                linewidth=2.4,
                marker="s",
                label="IID control",
            )
            ax.set_xscale("log")
            ax.set_xlabel("thinning step k")
            ax.set_ylabel(label)
            ax.set_title(f"{design} | {metric}")
            ax.grid(alpha=0.3)
            if metric == "bias":
                ax.axhline(0, color="gray", lw=0.8)
            else:
                ax.set_yscale("log")
    axes[0, 0].legend(fontsize="small")
    fig.suptitle("AR(1) versus matched IID control by thinning interval")
    fig.tight_layout()
    out = Path(outdir) / "iid_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="results/full_*/*/*.csv")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument(
        "--bootstrap",
        default=None,
        help="bootstrap CSV; by default the same-stem table beside a single input",
    )
    a = ap.parse_args()

    files = sorted(
        path
        for path in Path(".").glob(a.pattern)
        if not path.name.endswith(("_bootstrap.csv", "_diagnostics.csv"))
    )
    if not files:
        raise SystemExit(f"No files match {a.pattern}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    bootstrap_path = a.bootstrap
    if bootstrap_path is None and len(files) == 1:
        candidate = files[0].with_name(f"{files[0].stem}_bootstrap.csv")
        if candidate.is_file():
            bootstrap_path = candidate
    bootstrap = pd.read_csv(bootstrap_path) if bootstrap_path else None
    Path(a.outdir).mkdir(exist_ok=True)
    for est in df.estimator.unique():
        for design in df.design.unique():
            plot_design(df, design, est, a.outdir, bootstrap)
    if len(files) == 1:
        plot_iid_comparison(df, a.outdir)


if __name__ == "__main__":
    main()
