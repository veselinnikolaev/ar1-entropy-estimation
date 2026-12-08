import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    bootstrap_intervals,
    bootstrap_table,
    diagnostics_table,
    load_trajectories,
)
from src.experiment import gaussian_plugin_error
from src.plots import _bootstrap_errors
from experiments.run_simulation import write_trajectories


def test_bootstrap_intervals_reports_point_estimates_and_bounds():
    errors = np.array([0.0, 1.0, 2.0, 3.0])

    result = bootstrap_intervals(errors, n_resamples=200, seed=7)

    assert result["n"] == 4
    assert result["bias"] == pytest.approx(1.5)
    assert result["rmse"] == pytest.approx(np.sqrt(3.5))
    assert result["std"] == pytest.approx(np.std(errors, ddof=1))
    assert result["rmse_low"] < result["rmse"] < result["rmse_high"]
    assert result["std_low"] < result["std"] < result["std_high"]


def test_bootstrap_intervals_is_reproducible_for_a_fixed_seed():
    errors = np.linspace(-1.0, 1.0, 50)

    first = bootstrap_intervals(errors, n_resamples=100, seed=11)
    second = bootstrap_intervals(errors, n_resamples=100, seed=11)
    other = bootstrap_intervals(errors, n_resamples=100, seed=12)

    assert first == second
    assert first != other


def _trajectory_frame():
    rows = []
    for design, kind, estimates, plugin in (
        ("fixed_n", "ar1", [-0.4, -0.2, 0.0, 0.2], [-0.1, -0.05, 0.0, 0.05]),
        ("fixed_L", "iid", [0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 0.0]),
    ):
        for r, (estimate, plugin_error) in enumerate(zip(estimates, plugin)):
            rows.append(
                {
                    "estimator": "kl",
                    "design": design,
                    "phi": 0.9,
                    "k": 1,
                    "L": 1000,
                    "n_ret": 100,
                    "kind": kind,
                    "r": r,
                    "estimate": estimate,
                    "sample_var": 1.0,
                    "target": 1.4189385,
                    "plugin_error": plugin_error,
                }
            )
    return pd.DataFrame(rows)


def test_bootstrap_table_groups_cells():
    table = bootstrap_table(_trajectory_frame(), n_resamples=50, seed=3)

    assert set(table.columns) >= {"design", "phi", "k", "kind", "rmse", "std"}
    assert len(table) == 2
    ar1 = table[(table.design == "fixed_n") & (table.kind == "ar1")].iloc[0]
    assert ar1["n"] == 4
    assert ar1["rmse"] == pytest.approx(
        np.sqrt(np.mean((np.array([-0.4, -0.2, 0.0, 0.2]) - 1.4189385) ** 2))
    )


def test_diagnostics_table_computes_residual_and_shares():
    table = diagnostics_table(_trajectory_frame())
    ar1 = table[(table.design == "fixed_n") & (table.kind == "ar1")].iloc[0]

    mean_kl_error = np.mean(np.array([-0.4, -0.2, 0.0, 0.2]) - 1.4189385)
    mean_plugin = np.mean([-0.1, -0.05, 0.0, 0.05])
    assert ar1["mean_kl_error"] == pytest.approx(mean_kl_error)
    assert ar1["mean_plugin_error"] == pytest.approx(mean_plugin)
    assert ar1["residual"] == pytest.approx(mean_kl_error - mean_plugin)
    assert ar1["plugin_share"] == pytest.approx(mean_plugin / mean_kl_error)
    assert ar1["residual_share"] == pytest.approx(
        (mean_kl_error - mean_plugin) / mean_kl_error
    )
    assert ar1["plugin_share"] + ar1["residual_share"] == pytest.approx(1.0)
    assert ar1["abs_residual_share"] == pytest.approx(
        abs(mean_kl_error - mean_plugin) / abs(mean_kl_error)
    )


def test_gaussian_plugin_error_matches_closed_form():
    target = 1.4189385
    sample_var = np.array([0.5, 1.0, 2.0])

    error = gaussian_plugin_error(sample_var, target)

    expected = 0.5 * np.log(2.0 * np.pi * np.e * sample_var) - target
    assert np.allclose(error, expected)
    assert np.isnan(gaussian_plugin_error(np.array([0.0]), target)[0])


def test_trajectory_npz_roundtrip_preserves_columns(tmp_path):
    frame = _trajectory_frame()
    path = tmp_path / "trajectories.npz"

    write_trajectories(path, frame)
    loaded = load_trajectories(path)

    assert list(loaded.columns) == list(frame.columns)
    assert len(loaded) == len(frame)
    pd.testing.assert_series_equal(
        loaded["estimate"], frame["estimate"], check_names=False
    )
    assert loaded["estimator"].iloc[0] == "kl"


def test_bootstrap_errors_align_with_curve_and_skip_missing_cells():
    bootstrap = pd.DataFrame(
        {
            "estimator": ["kl", "kl", "kl"],
            "design": ["fixed_n", "fixed_n", "fixed_n"],
            "kind": ["ar1", "ar1", "iid"],
            "phi": [0.9, 0.9, 0.9],
            "k": [1, 2, 1],
            "rmse": [0.5, 0.4, 0.3],
            "rmse_low": [0.4, 0.3, 0.2],
            "rmse_high": [0.6, 0.5, 0.4],
        }
    )
    values = np.array([0.5, 0.4])

    yerr = _bootstrap_errors(
        bootstrap, "fixed_n", "kl", 0.9, np.array([1, 2]), "rmse", values
    )

    assert yerr is not None
    assert np.allclose(yerr, np.array([[0.1, 0.1], [0.1, 0.1]]))
    assert (
        _bootstrap_errors(
            bootstrap, "fixed_n", "kl", 0.9, np.array([1, 5]), "rmse", values
        )
        is None
    )
