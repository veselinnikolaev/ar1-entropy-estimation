import argparse
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy
import pandas
import scipy

from src.estimator import ESTIMATORS, make_estimator
from src.experiment import run_grid


def git_commit() -> str | None:
    """Return the current HEAD commit, or None if git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def git_dirty() -> bool | None:
    """Return True if the working tree has changes, or None if git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            check=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def write_metadata(
    path: Path, a, est, phis, ks, sizes, R, *, working_tree_dirty: bool | None = None
) -> Path:
    metadata = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "git_dirty": (
            git_dirty() if working_tree_dirty is None else working_tree_dirty
        ),
        "estimator": est.name,
        "estimator_params": est.params,
        "ignored_runner_options": list(est.ignored_runner_options),
        "k_nn": a.k_nn,
        "seed": a.seed,
        "R": R,
        "phis": phis,
        "ks": ks,
        "sizes": sizes,
        "versions": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
        },
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path


def write_trajectories(path: Path, trajectories: pandas.DataFrame) -> Path:
    """Write one row per trajectory to a compressed NPZ beside the summary."""
    arrays = {}
    for name in trajectories.columns:
        column = trajectories[name]
        if pandas.api.types.is_string_dtype(column):
            arrays[name] = column.to_numpy(dtype=str)
        else:
            arrays[name] = column.to_numpy()
    numpy.savez_compressed(path, **arrays)
    return path


REQUIRED_RESULT_COLUMNS = (
    "estimator",
    "design",
    "phi",
    "k",
    "L",
    "n_ret",
    "kind",
    "R",
    "bias",
    "rmse",
    "std",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


DERIVED_CSV_SUFFIXES = ("_bootstrap.csv", "_diagnostics.csv")


def discover_result_csvs() -> list[Path]:
    """Return summary CSVs anywhere under the repository's results/, sorted.

    Results live one directory per run configuration and seed
    (``results/<run>/<seed>/``), so discovery is recursive. Derived tables such
    as ``*_bootstrap.csv`` and ``*_diagnostics.csv`` are built by
    ``src.analysis`` and do not carry the summary schema, so they are excluded
    from summary validation.
    """
    return sorted(
        path
        for path in RESULTS_DIR.rglob("*.csv")
        if not path.name.endswith(DERIVED_CSV_SUFFIXES)
    )


def _display_path(path: Path) -> Path:
    """Render a discovered path relative to the repository root for output."""
    return path.relative_to(REPO_ROOT)


def check_companions(csv_paths: list[Path]) -> list[str]:
    """Report CSVs that have no same-stem JSON companion."""
    findings = []
    for path in csv_paths:
        companion = path.with_suffix(".json")
        if not companion.is_file():
            findings.append(
                f"{_display_path(path)}: "
                f"missing companion JSON {_display_path(companion)}"
            )
    return findings


def check_csv_headers(csv_paths: list[Path]) -> list[str]:
    """Check headers only; data rows are never read or validated."""
    findings = []
    for path in csv_paths:
        try:
            columns = pandas.read_csv(path, nrows=0).columns
        except (OSError, UnicodeError, ValueError):
            findings.append(
                f"{_display_path(path)}: unreadable or malformed CSV header"
            )
            continue
        missing = [name for name in REQUIRED_RESULT_COLUMNS if name not in columns]
        if missing:
            findings.append(
                f"{_display_path(path)}: missing required columns {', '.join(missing)}"
            )
    return findings


def validate_results() -> int:
    """Check published results read-only and return a CLI status code."""
    csv_paths = discover_result_csvs()
    findings = []
    if not csv_paths:
        findings.append("no CSV files found under results/")
    else:
        findings.extend(check_companions(csv_paths))
        findings.extend(check_csv_headers(csv_paths))

    print(f"validated {len(csv_paths)} CSV file(s)")
    if findings:
        for finding in findings:
            print(f"finding: {finding}")
        print(f"{len(findings)} finding(s)")
        return 1
    print("no findings")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estimator", default="kl", choices=list(ESTIMATORS))
    ap.add_argument("--k_nn", type=int, default=4)
    ap.add_argument("--validate-results", action="store_true")
    a = ap.parse_args()

    if a.validate_results:
        return validate_results()

    # Capture provenance before this run writes or overwrites result files, so
    # generated outputs do not make an otherwise clean checkout look dirty.
    working_tree_dirty = git_dirty()

    if a.quick:
        phis, ks, sizes, R, name = (
            [0.0, 0.9],
            [1, 5],
            {"fixed_n": 200, "fixed_L": 1000},
            20,
            "quick",
        )
    else:
        phis, ks = [0.0, 0.5, 0.9, 0.99], [1, 2, 5, 10, 20, 50]
        sizes, R, name = {"fixed_n": 1000, "fixed_L": 20000}, 500, "full"

    est = make_estimator(a.estimator, {"k_nn": a.k_nn})
    df, trajectories = run_grid(
        est,
        ["fixed_n", "fixed_L"],
        phis,
        ks,
        sizes,
        R=R,
        seed=a.seed,
        return_trajectories=True,
    )
    run = f"{name}_{est.name}_k{a.k_nn}"
    stem = f"{run}_seed{a.seed}"
    out = Path("results") / run / f"seed{a.seed}" / f"{stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    traj = write_trajectories(
        out.with_name(f"{out.stem}_trajectories.npz"), trajectories
    )
    meta = write_metadata(
        out.with_suffix(".json"),
        a,
        est,
        phis,
        ks,
        sizes,
        R,
        working_tree_dirty=working_tree_dirty,
    )
    print(df.round(4).to_string())
    print("saved", out)
    print("saved", traj)
    print("saved", meta)


if __name__ == "__main__":
    raise SystemExit(main())
