import numpy as np
import pytest
from scipy.special import digamma

from src.estimator import (
    LOG_UNIT_BALL_VOLUME_D1,
    KozachenkoLeonenkoEstimator,
    kozachenko_leonenko,
)
from src.theory import theoretical_marginal_entropy


def test_eq34_known_value_term_by_term():
    """Check notes Eq. (34) term by term on a hand-solvable k_nn=4 sample."""
    y = np.array([0.0, 0.4, 1.0, 1.9, 3.0, 4.5, 6.1, 8.0])
    # Absolute distances to the 4th nearest neighbour, excluding self.
    rho = np.array([3.0, 2.6, 2.0, 1.9, 2.6, 3.5, 4.2, 6.1])
    expected = digamma(8) - digamma(4) + np.log(2.0) + np.mean(np.log(rho))
    estimated = kozachenko_leonenko(y, k_nn=4)
    assert np.isclose(estimated, expected, atol=1e-12)
    # Every term is the one written in Eq. (34).
    assert np.isclose(LOG_UNIT_BALL_VOLUME_D1, np.log(2.0))
    assert np.isclose(
        estimated - LOG_UNIT_BALL_VOLUME_D1,
        digamma(8) - digamma(4) + np.mean(np.log(rho)),
    )


def test_hand_example_k1():
    y = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    rho = np.array([1, 1, 2, 3, 4])  # nearest-neighbour distances, by hand
    expected = digamma(5) - digamma(1) + np.log(2) + np.mean(np.log(rho))
    assert np.isclose(KozachenkoLeonenkoEstimator(k_nn=1).estimate(y), expected)


def test_kdtree_matches_bruteforce():
    y = np.random.default_rng(1).normal(size=200)
    for k in (1, 3, 4):
        d = np.sort(np.abs(y[:, None] - y[None, :]), axis=1)[:, k]
        exp = digamma(200) - digamma(k) + np.log(2) + np.mean(np.log(d))
        assert np.isclose(KozachenkoLeonenkoEstimator(k_nn=k).estimate(y), exp)


def test_iid_gaussian():
    for s in (0.5, 1.0, 2.0):
        y = np.random.default_rng(0).normal(0, s, 200_000)
        assert (
            abs(
                KozachenkoLeonenkoEstimator(4).estimate(y)
                - theoretical_marginal_entropy(s)
            )
            < 0.02
        )


def test_duplicate_values_are_floored_instead_of_infinite():
    y = np.full(50, 3.7)
    estimate = kozachenko_leonenko(y, k_nn=4)
    expected = digamma(50) - digamma(4) + np.log(2.0) + np.log(1e-12)
    assert np.isfinite(estimate)
    assert np.isclose(estimate, expected)


def test_default_k_nn_matches_reported_runs():
    y = np.random.default_rng(2).normal(size=100)
    assert kozachenko_leonenko(y) == kozachenko_leonenko(y, k_nn=4)
    assert KozachenkoLeonenkoEstimator().k_nn == 4


def test_non_finite_values_are_rejected():
    y = np.zeros(10)
    for bad in (np.nan, np.inf, -np.inf):
        y[3] = bad
        with pytest.raises(ValueError, match="finite"):
            kozachenko_leonenko(y, k_nn=1)
