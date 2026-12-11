"""Entropy estimators and the registry used by the experiment runner.

An estimator is a function with the signature ``(values, **params) -> float``.
It receives only the retained one-dimensional values, in array order, and
returns the estimated differential entropy in nats. Register new estimators
with :func:`register_estimator`; the command line selects them by name.
"""

import inspect
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from src.theory import theoretical_marginal_entropy

EstimatorFunction = Callable[..., float]

# Registry: name -> function(values, **params) -> float
ESTIMATORS: dict[str, EstimatorFunction] = {}

# Options the experiment runner may always supply, whether or not a given
# estimator consumes them. ``--k_nn`` has a CLI default, so estimators that do
# not use a neighbourhood size must be able to ignore it. Any other parameter
# an estimator does not accept is a configuration error, not something to drop.
RUNNER_OPTIONS: frozenset[str] = frozenset({"k_nn"})

# Volume of the unit ball in dimension d = 1 is V_1 = 2, so the KL volume term
# is ln(V_1) = ln 2. Kept as a named constant so it can be checked term by term
# against Eq. (34) of the research notes (Part G).
LOG_UNIT_BALL_VOLUME_D1: float = float(np.log(2.0))


def register_estimator(name: str) -> Callable[[EstimatorFunction], EstimatorFunction]:
    """Register an estimator function under ``name`` and return it unchanged."""

    def decorator(func: EstimatorFunction) -> EstimatorFunction:
        if name in ESTIMATORS:
            raise ValueError(f"estimator {name!r} is already registered")
        ESTIMATORS[name] = func
        return func

    return decorator


@register_estimator("kl")
def kozachenko_leonenko(values, *, k_nn: int = 4) -> float:
    """One-dimensional Kozachenko-Leonenko estimator, notes Eq. (34), Part G.

    For scalar observations ``Y_1, ..., Y_N`` the estimator is

    ``psi(N) - psi(k_nn) + ln(V_1) + (1/N) * sum_i ln(rho_i)``

    with ``V_1 = 2`` the volume of the unit ball in dimension one, so
    ``ln(V_1) = ln 2``. ``rho_i`` is the Euclidean (absolute) distance from
    ``Y_i`` to its ``k_nn``-th nearest neighbour, excluding the point itself.
    The logarithm is natural, so the result is in nats. No degrees-of-freedom
    correction is applied: ``N`` is the retained sample size exactly as it
    enters Eq. (34).

    This is the formula prescribed for the project in the research notes.
    The function uses only the scalar values, in array order: no time index or
    sampling interval is passed, so it estimates the marginal entropy rather
    than the entropy rate.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("values must be a one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite")
    n = values.size
    if n <= k_nn:
        raise ValueError(
            f"Sample size N={n} must be strictly greater than k_nn={k_nn}."
        )
    pts = values[:, None]
    # Query k_nn + 1 columns because the first hit is the point itself at
    # distance zero; the last column is therefore the k_nn-th neighbour
    # distance excluding self, matching the distance convention in Eq. (34).
    rho = cKDTree(pts).query(pts, k=k_nn + 1)[0][:, -1]
    rho = np.maximum(rho, 1e-12)
    return float(
        digamma(n) - digamma(k_nn) + LOG_UNIT_BALL_VOLUME_D1 + np.mean(np.log(rho))
    )


class FunctionEstimator:
    """Adapt a registered estimator function to the grid runner's protocol."""

    def __init__(
        self,
        name: str,
        func: EstimatorFunction,
        params: dict[str, object] | None = None,
        ignored_runner_options: tuple[str, ...] = (),
    ) -> None:
        self.name = name
        self.func = func
        self.params = dict(params or {})
        self.ignored_runner_options = tuple(ignored_runner_options)

    def estimate(self, values: np.ndarray) -> float:
        return float(self.func(values, **self.params))

    def target(self, sigma: float, phi: float) -> float:
        """True value this estimator aims at: the marginal entropy h(X)."""
        return theoretical_marginal_entropy(sigma)


def make_estimator(
    name: str, params: dict[str, object] | None = None
) -> FunctionEstimator:
    """Build a grid-ready estimator for the registered function ``name``.

    Parameters the function accepts are passed through. Runner-level options
    listed in :data:`RUNNER_OPTIONS` (such as the CLI's ``k_nn``) are dropped
    when the function does not consume them, with a printed warning and an
    ``ignored_runner_options`` record on the estimator. Any other parameter the
    function does not accept raises ``ValueError`` rather than being silently
    ignored.
    """
    try:
        func = ESTIMATORS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown estimator {name!r}; available: {', '.join(sorted(ESTIMATORS))}"
        ) from exc
    params = dict(params or {})
    signature = inspect.signature(func)
    accepts_kwargs = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    )
    if accepts_kwargs:
        return FunctionEstimator(name, func, params)
    accepted = {
        p.name
        for p in signature.parameters.values()
        if p.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    rejected = sorted(set(params) - accepted - RUNNER_OPTIONS)
    if rejected:
        raise ValueError(
            f"estimator {name!r} does not accept parameter(s): {', '.join(rejected)}"
        )
    ignored = sorted(set(params) & (RUNNER_OPTIONS - accepted))
    if ignored:
        print(
            f"warning: estimator {name!r} does not accept runner option(s) "
            f"{', '.join(ignored)}; ignored",
            file=sys.stderr,
        )
    return FunctionEstimator(
        name,
        func,
        {key: value for key, value in params.items() if key in accepted},
        tuple(ignored),
    )


class BaseEntropyEstimator(ABC):
    """Legacy class interface, kept for backward compatibility."""

    name = "base"

    @abstractmethod
    def estimate(self, y: np.ndarray) -> float:
        """Estimates differential entropy given 1D scalar samples y."""

    def target(self, sigma: float, phi: float) -> float:
        """True value this estimator aims at. Default: marginal entropy h(X)."""
        return theoretical_marginal_entropy(sigma)


class KozachenkoLeonenkoEstimator(BaseEntropyEstimator):
    """Backward-compatible wrapper around the registered ``kl`` function."""

    name = "kl"

    def __init__(self, k_nn: int = 4):
        self.k_nn = k_nn

    def estimate(self, y: np.ndarray) -> float:
        return kozachenko_leonenko(y, k_nn=self.k_nn)
