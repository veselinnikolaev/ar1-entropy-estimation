import numpy as np
import pytest

from src.generator import generate_ar1_process, thin_series


def test_ar1_properties():
    rng = np.random.default_rng(0)
    phi, sigma, k = 0.9, 2.0, 3
    X = np.stack([generate_ar1_process(60, phi, sigma, rng) for _ in range(20000)])
    assert np.isclose(X[:, 0].var(), sigma**2, rtol=0.05)
    assert np.isclose(X[:, 40].var(), sigma**2, rtol=0.05)  # stationarity
    assert np.isclose(np.corrcoef(X[:, 30], X[:, 31])[0, 1], phi, atol=0.02)
    assert np.isclose(np.corrcoef(X[:, 30], X[:, 35])[0, 1], phi**5, atol=0.02)
    Y = X[:, ::k]  # thinned lag-1
    assert np.isclose(np.corrcoef(Y[:, 5], Y[:, 6])[0, 1], phi**k, atol=0.02)


def test_thin_length():
    assert len(thin_series(np.arange(10), 3)) == 4


@pytest.mark.parametrize(
    ("n", "k"),
    [(1, 1), (10, 2), (12, 3), (1000, 50), (20000, 50)],
)
def test_thinning_returns_exactly_n_points_when_l_is_n_times_k(n, k):
    assert len(thin_series(np.arange(n * k, dtype=float), k)) == n


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"n": 0, "phi1": 0.5, "sigma": 1.0}, r"n must be >= 1"),
        ({"n": -3, "phi1": 0.5, "sigma": 1.0}, r"n must be >= 1"),
        ({"n": 10, "phi1": 1.0, "sigma": 1.0}, r"abs\(phi1\) must be < 1"),
        ({"n": 10, "phi1": -1.0, "sigma": 1.0}, r"abs\(phi1\) must be < 1"),
        ({"n": 10, "phi1": 1.5, "sigma": 1.0}, r"abs\(phi1\) must be < 1"),
        ({"n": 10, "phi1": 0.5, "sigma": 0.0}, r"sigma must be > 0"),
        ({"n": 10, "phi1": 0.5, "sigma": -2.0}, r"sigma must be > 0"),
    ],
)
def test_invalid_parameters_raise_value_error(params, message):
    with pytest.raises(ValueError, match=message):
        generate_ar1_process(**params, rng=np.random.default_rng(0))


@pytest.mark.parametrize("phi", [0.0, 0.5, -0.9, 0.99])
def test_lfilter_generator_matches_plain_recursion(phi):
    n, sigma, seed = 50, 2.0, 7
    generated = generate_ar1_process(n, phi, sigma, np.random.default_rng(seed))

    # Replay the same draws the generator consumes, then iterate by hand.
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0, sigma)
    s = sigma * np.sqrt(1 - phi**2)
    eps = rng.normal(0, s, n - 1)

    expected = np.empty(n)
    expected[0] = x0
    for t in range(1, n):
        expected[t] = phi * expected[t - 1] + eps[t - 1]

    np.testing.assert_array_equal(generated, expected)
