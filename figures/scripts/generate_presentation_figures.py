"""Generate presentation-scale plots from the committed, frozen result files only."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "full_kl_k4"
OUT = ROOT / "figures" / "presentation"
OUT.mkdir(parents=True, exist_ok=True)
PHIS = [0.0, 0.5, 0.9, 0.99]
KS = [1, 2, 5, 10, 20, 50]
COLORS = {0.0: "#C6CDD3", 0.5: "#A6B2BD", 0.9: "#607687", 0.99: "#D5654D"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 16,
        "axes.labelsize": 17,
        "axes.titlesize": 19,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 14,
        "axes.edgecolor": "#536474",
        "axes.linewidth": 1.2,
        "lines.linewidth": 3,
        "savefig.dpi": 220,
    }
)


def matched_iid(design, k):
    fp = RESULTS / "seed0" / "full_kl_k4_seed0_trajectories.npz"
    with np.load(fp, allow_pickle=False) as d:
        m = (d["design"] == design) & (d["k"] == k) & (d["kind"] == "iid")
        e = d["estimate"][m] - d["target"][m]
    return float(np.sqrt(np.mean(e**2)))


def plot_rmse(design, filename):
    df = pd.read_csv(RESULTS / "seed0" / "full_kl_k4_seed0.csv")
    df = df[(df.design == design) & (df.kind == "ar1")]
    fig, ax = plt.subplots(figsize=(8.45, 4.25))
    for phi in PHIS:
        sub = df[df.phi == phi].sort_values("k")
        ax.plot(
            sub.k,
            sub.rmse,
            marker="o",
            markersize=8,
            color=COLORS[phi],
            alpha=1 if phi == 0.99 else 0.9,
            label=rf"AR(1) $\phi={phi:g}$",
            zorder=4 if phi == 0.99 else 2,
        )
    iid = np.array([matched_iid(design, k) for k in KS])
    ax.plot(
        KS,
        iid,
        "--o",
        color="#101820",
        markersize=6,
        linewidth=2.5,
        label="Matched IID",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_xticks(KS, labels=[str(k) for k in KS])
    ax.set_xlim(0.8, 65)
    ax.set_xlabel("thinning interval k", labelpad=9)
    ax.set_ylabel("RMSE (nats)", labelpad=9)
    ax.grid(axis="y", color="#DDE3E7", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        frameon=False,
        fontsize=13,
    )
    vals = np.concatenate([df.rmse.to_numpy(), iid])
    ax.set_ylim(bottom=0, top=float(vals.max()) * 1.15)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.32, top=0.96)
    sub = df[df.phi == 0.99].sort_values("k")
    for idx, offset in [(0, (12, 10)), (-1, (15, 10))]:
        x = float(sub.iloc[idx].k)
        y = float(sub.iloc[idx].rmse)
        ax.annotate(
            f"{y:.4f}",
            (x, y),
            xytext=offset,
            textcoords="offset points",
            color="#B84D39",
            fontsize=14,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=.2",
                "fc": "white",
                "ec": "none",
                "alpha": 0.9,
            },
        )
    fig.savefig(OUT / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_correlation():
    ks = np.array(KS)
    vals = 0.99**ks
    fig, ax = plt.subplots(figsize=(7.8, 2.75), constrained_layout=True)
    bars = ax.bar(np.arange(6), vals, color=["#B8C6CC"] * 5 + ["#008489"], width=0.58)
    ax.set_xticks(np.arange(6), [str(k) for k in ks])
    ax.set_xlabel("thinning interval k", labelpad=6, fontsize=15)
    ax.set_ylabel("lag-1 correlation", labelpad=6, fontsize=14)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", color="#DDE3E7")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.035,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
            color="#172B42",
        )
    fig.savefig(OUT / "lag_correlation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_seed_dots():
    rows = []
    for seed in range(3):
        fp = RESULTS / f"seed{seed}" / f"full_kl_k4_seed{seed}.csv"
        d = pd.read_csv(fp)
        for design in ["fixed_n", "fixed_L"]:
            for k in [1, 50]:
                row = d[
                    (d.design == design)
                    & (d.phi == 0.99)
                    & (d.k == k)
                    & (d.kind == "ar1")
                ].iloc[0]
                rows.append({"seed": seed, "design": design, "k": k, "rmse": row.rmse})
    df = pd.DataFrame(rows)
    colors = ["#008489", "#D49C3E", "#D5654D"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
    for ax, design, title in zip(
        axes, ["fixed_n", "fixed_L"], ["Fixed retained N", "Fixed length L"]
    ):
        for seed, c in zip(range(3), colors):
            sub = df[(df.design == design) & (df.seed == seed)].sort_values("k")
            ax.plot(sub.k, sub.rmse, color=c, linewidth=1.1, alpha=0.72, zorder=1)
        for seed in [1, 2]:
            c = colors[seed]
            sub = df[(df.design == design) & (df.seed == seed)].sort_values("k")
            ax.scatter(
                sub.k,
                sub.rmse,
                color=c,
                s=62,
                edgecolor="white",
                linewidth=0.9,
                zorder=3,
                label=f"seed {seed}",
            )
        sub = df[(df.design == design) & (df.seed == 0)].sort_values("k")
        ax.scatter(
            sub.k,
            sub.rmse,
            color=colors[0],
            s=86,
            edgecolor="white",
            linewidth=1.1,
            zorder=5,
            label="seed 0",
        )
        ax.set_xscale("log")
        ax.set_xticks([1, 50], labels=["1", "50"])
        ax.set_xlim(0.7, 70)
        ax.set_xlabel("thinning interval k")
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="#172B42")
        ax.grid(axis="y", color="#DDE3E7")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes:
        ax.set_ylabel("RMSE (nats)", labelpad=8)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(
        [by_label[f"seed {i}"] for i in range(3)],
        [f"seed {i}" for i in range(3)],
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "seed_robustness.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


plot_rmse("fixed_n", "fixed_n_rmse.png")
plot_rmse("fixed_L", "fixed_L_rmse.png")
plot_correlation()
plot_seed_dots()
print(
    "Generated 4 figures from frozen seed CSVs and seed-0 trajectories; no simulations run."
)
