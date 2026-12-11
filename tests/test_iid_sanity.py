"""Tests for the IID N(0, 1) sanity check and the Eq. (34) neighbourhood size."""

import numpy as np
import pytest

from src.estimator import ESTIMATORS, make_estimator, register_estimator
from src.experiment import run_grid
from src.iid import (
    iid_gaussian_estimates,
    matched_iid_table,
    sanity_summary,
)
from src.theory import theoretical_marginal_entropy

THEORY = float(theoretical_marginal_entropy(1.0))


def test_iid_n01_estimates_converge_to_theory():
    """The estimator recovers 0.5 ln(2 pi e) on exactly IID N(0, 1) data."""
    estimates = iid_gaussian_estimates(1000, 200, k_nn=4, seed=0)
    average = estimates.mean()
    assert abs(average - THEORY) < 0.01
    # The same seed reproduces the same stream and the same average.
    again = iid_gaussian_estimates(1000, 200, k_nn=4, seed=0)
    assert np.array_equal(estimates, again)


def test_iid_sanity_summary_reports_bias_and_neighbours():
    estimates = iid_gaussian_estimates(1000, 100, k_nn=4, seed=1)
    summary = sanity_summary(estimates, n=1000, k_nn=4, seed=1, n_resamples=200)
    assert summary["n"] == 1000
    assert summary["replications"] == 100
    assert summary["k_nn"] == 4
    assert summary["neighbours_used"] == 4
    assert np.isclose(summary["theory"], THEORY)
    assert np.isclose(summary["bias"], summary["average"] - THEORY)
    assert summary["average_ci_low"] <= summary["average"] <= summary["average_ci_high"]
    assert summary["bias_ci_low"] <= summary["bias"] <= summary["bias_ci_high"]


def test_iid_sanity_rejects_too_small_samples():
    with pytest.raises(ValueError, match="k_nn"):
        iid_gaussian_estimates(4, 10, k_nn=4)


def test_matched_iid_table_has_ar1_and_iid_side_by_side():
    _summary, trajectories = run_grid(
        make_estimator("kl", {"k_nn": 4}),
        ["fixed_n", "fixed_L"],
        [0.0, 0.9],
        [1, 5],
        {"fixed_n": 60, "fixed_L": 60},
        R=10,
        seed=0,
        return_trajectories=True,
    )
    table = matched_iid_table(trajectories)
    assert set(table["metric"]) == {"bias", "rmse", "std"}
    assert set(table["design"]) == {"fixed_n", "fixed_L"}
    ar1_columns = [c for c in table.columns if c.startswith("ar1_phi_")]
    assert len(ar1_columns) == 2
    assert "iid" in table.columns
    assert table[["iid", *ar1_columns]].notna().all().all()
    assert len(table) == 2 * 2 * 3  # designs x k values x metrics


def test_k_nn_is_constant_across_intervals_and_designs():
    """Every estimate in the grid receives the same configured k_nn."""
    seen = []
    ESTIMATORS.pop("knn_spy", None)

    @register_estimator("knn_spy")
    def knn_spy(values, *, k_nn=4):
        seen.append(k_nn)
        return float(np.mean(values))

    try:
        est = make_estimator("knn_spy", {"k_nn": 4})
        assert est.params == {"k_nn": 4}
        run_grid(
            est,
            ["fixed_n", "fixed_L"],
            [0.9],
            [1, 2, 5],
            {"fixed_n": 40, "fixed_L": 60},
            R=2,
            seed=0,
        )
        # 2 designs x 3 intervals x 2 trajectories x 2 kinds (ar1 + iid).
        assert len(seen) == 2 * 3 * 2 * 2
        assert set(seen) == {4}
        assert est.params["k_nn"] == 4
    finally:
        ESTIMATORS.pop("knn_spy", None)
