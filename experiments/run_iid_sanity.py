"""IID N(0, 1) sanity check for the Kozachenko-Leonenko estimator.

The check answers a narrow question: on data that are exactly independent
standard normal, does the estimator recover the known differential entropy
``0.5 * ln(2*pi*e) = 1.41894`` nats? It uses the same neighbourhood size as the
main grid (``k_nn = 4``), the same number of replications (``R = 500``) and the
same seeds (0, 1, 2). For each seed it reports the average estimate, the bias
against theory, a percentile-bootstrap 95% interval for the average and the
number of neighbours used.

Usage::

    uv run python -m experiments.run_iid_sanity

Writes ``results/iid_sanity/seed<seed>/iid_sanity_seed<seed>.json`` and a pooled
``results/iid_sanity/iid_sanity_summary.json``. The outputs are JSON only, so the
summary-result validator, which inspects ``*.csv`` files, is unaffected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.iid import iid_gaussian_estimates, sanity_summary

RESULTS_DIR = Path("results") / "iid_sanity"


def run_seed(
    seed: int,
    *,
    n: int,
    replications: int,
    k_nn: int,
    n_resamples: int,
) -> dict[str, float | int]:
    estimates = iid_gaussian_estimates(n, replications, k_nn=k_nn, seed=seed)
    summary = sanity_summary(
        estimates,
        n=n,
        k_nn=k_nn,
        seed=seed,
        n_resamples=n_resamples,
    )
    return summary


def _mean_of_seeds(per_seed: list[dict[str, float | int]], key: str) -> float:
    return float(np.mean([float(entry[key]) for entry in per_seed]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--replications", type=int, default=500)
    parser.add_argument("--k_nn", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    per_seed = []
    for seed in args.seeds:
        summary = run_seed(
            seed,
            n=args.n,
            replications=args.replications,
            k_nn=args.k_nn,
            n_resamples=args.bootstrap_resamples,
        )
        seed_dir = args.outdir / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        path = seed_dir / f"iid_sanity_seed{seed}.json"
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        per_seed.append(summary)
        print(
            f"seed {seed}: average={summary['average']:.6f} "
            f"bias={summary['bias']:+.6f} "
            f"95% CI=[{summary['average_ci_low']:.6f}, "
            f"{summary['average_ci_high']:.6f}] "
            f"k_nn={summary['k_nn']} R={summary['replications']}"
        )

    pooled = {
        "n": args.n,
        "replications": args.replications,
        "k_nn": args.k_nn,
        "neighbours_used": args.k_nn,
        "seeds": list(args.seeds),
        "theory": per_seed[0]["theory"],
        "average_mean_over_seeds": _mean_of_seeds(per_seed, "average"),
        "bias_mean_over_seeds": _mean_of_seeds(per_seed, "bias"),
        "bootstrap_resamples": args.bootstrap_resamples,
        "per_seed": per_seed,
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    pooled_path = args.outdir / "iid_sanity_summary.json"
    pooled_path.write_text(json.dumps(pooled, indent=2) + "\n", encoding="utf-8")
    print(
        f"mean over seeds: average={pooled['average_mean_over_seeds']:.6f} "
        f"bias={pooled['bias_mean_over_seeds']:+.6f} "
        f"theory={pooled['theory']:.6f} k_nn={pooled['k_nn']}"
    )
    print(f"wrote {pooled_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
