"""AR(1) process simulation and thinning; see the model and thinning sections."""

import numpy as np
from scipy.signal import lfilter


def generate_ar1_process(n, phi1, sigma, rng):
    """Stationary AR(1), X_t = phi1 X_{t-1} + eps_t, X_0 ~ N(0, sigma^2).

    The innovation standard deviation is s = sigma * sqrt(1 - phi1**2)
    (innovation variance, Section 2.1). Requires ``n >= 1``, ``abs(phi1) < 1``
    and ``sigma > 0``; anything else raises ``ValueError``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not abs(phi1) < 1:
        raise ValueError(f"abs(phi1) must be < 1, got phi1={phi1}")
    if not sigma > 0:
        raise ValueError(f"sigma must be > 0, got sigma={sigma}")
    s = sigma * np.sqrt(1 - phi1**2)
    x0 = rng.normal(0, sigma)
    x = np.empty(n)
    x[0] = x0
    if n > 1:
        eps = rng.normal(0, s, n - 1)
        x[1:] = lfilter([1.0], [1.0, -phi1], eps, zi=[phi1 * x0])[0]
    return x


def thin_series(x, k):
    """Y_j = X_{jk} (thinning, Section 2.3)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return x[::k]
