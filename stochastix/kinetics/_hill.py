"""Hill kinetics for single-regulator gene expression models."""

from __future__ import annotations

import typing
import warnings
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import nn

from ._base import AbstractKinetics, _identity, _replace_fields


def _validate_hill_param(
    value: float | jax.Array,
    transform: Callable | None,
    param_name: str,
    class_name: str,
) -> None:
    """Validate a concrete Hill parameter without crashing on traced JAX arrays."""
    if isinstance(value, jax.core.Tracer):
        return
    if value < 0:
        if transform is None:
            raise ValueError(f'`{param_name}` must be positive for {class_name}.')
        warnings.warn(
            f'`{param_name}` is negative. Please ensure the provided '
            f'`transform_{param_name}` maps it to a positive value.'
        )


def _hill_1d_response(
    X: jax.Array, K_in_counts: jax.Array | float, n: jax.Array | float
) -> jax.Array:
    """Compute X^n / (K^n + X^n) safely, exact at X <= 0 and K <= 0 with finite gradients."""
    dtype = jnp.result_type(X, K_in_counts, n, float)
    X_f = jnp.asarray(X, dtype=dtype)
    K_f = jnp.asarray(K_in_counts, dtype=dtype)
    n_f = jnp.asarray(n, dtype=dtype)

    one = jnp.asarray(1.0, dtype=dtype)
    pos_X = X_f > 0
    pos_K = K_f > 0
    safe_X = jnp.where(pos_X, X_f, one)
    safe_K = jnp.where(pos_K, K_f, one)
    log_ratio = jnp.log(safe_X) - jnp.log(safe_K)
    both_pos = nn.sigmoid(n_f * log_ratio)
    zero_K_val = jnp.where(n_f > 0, 1.0, jnp.where(n_f < 0, 0.0, 0.5))
    zero_X_val = jnp.where(n_f > 0, 0.0, jnp.where(n_f < 0, 1.0, 0.5))
    return jnp.where(pos_X, jnp.where(pos_K, both_pos, zero_K_val), zero_X_val)


class _AbstractHill1D(AbstractKinetics):
    """Shared base class for single-regulator Hill kinetics."""

    regulator: str = eqx.field(static=True)
    regulator_idx: int = eqx.field(static=True)
    v: float | jax.Array
    transform_v: Callable = eqx.field(static=True)
    v0: float | jax.Array
    transform_v0: Callable = eqx.field(static=True)
    K: float | jax.Array
    transform_K: Callable = eqx.field(static=True)
    n: float | jax.Array
    transform_n: Callable = eqx.field(static=True)

    _n_sign: typing.ClassVar[float] = 1.0
    _require_positive_n: typing.ClassVar[bool] = True

    def __init__(
        self,
        regulator: str,
        v: float | jax.Array,
        K: float | jax.Array,
        n: float | jax.Array = 1.0,
        v0: float | jax.Array = 0.0,
        transform_v: Callable | None = None,
        transform_K: Callable | None = None,
        transform_n: Callable | None = None,
        transform_v0: Callable | None = None,
        *,
        _regulator_idx: int = -1,
    ):
        cls_name = type(self).__name__
        _validate_hill_param(v, transform_v, 'v', cls_name)
        _validate_hill_param(v0, transform_v0, 'v0', cls_name)
        _validate_hill_param(K, transform_K, 'K', cls_name)
        if self._require_positive_n:
            _validate_hill_param(n, transform_n, 'n', cls_name)

        self.regulator = regulator
        self.v = v
        self.transform_v = _identity if transform_v is None else transform_v
        self.v0 = v0
        self.transform_v0 = _identity if transform_v0 is None else transform_v0
        self.K = K
        self.transform_K = _identity if transform_K is None else transform_K
        self.n = n
        self.transform_n = _identity if transform_n is None else transform_n
        self._requires_species = (regulator,)
        self.regulator_idx = _regulator_idx

    def _bind_to_network(self, species_map: dict[str, int]):
        """Binds the kinetics to a network by setting the regulator index."""
        return _replace_fields(self, regulator_idx=species_map[self.regulator])

    def propensity_fn(self, x, reactants, t=None, volume=1.0):
        """Calculate the Hill propensity in molecules/time."""
        X = x[self.regulator_idx]
        v = self.transform_v(self.v)
        v0 = self.transform_v0(self.v0)
        K = self.transform_K(self.K)
        n = self._n_sign * self.transform_n(self.n)

        prop = _hill_1d_response(X, K * volume, n)
        return (v0 + v * prop) * volume

    def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
        """Calculate the Hill deterministic ODE rate in molecules/time."""
        return self.propensity_fn(x, reactants, t, volume)


class HillActivator(_AbstractHill1D):
    """Hill kinetics for gene activation by a single regulator.

    This class implements Hill kinetics for modeling gene activation, where the
    expression rate increases with regulator concentration following a sigmoidal
    response curve: ``v0 + v * X^n / (K^n + X^n)``.

    Attributes:
        regulator: The name of the regulator species that activates the reaction.
        regulator_idx: The index of the regulator species in the state vector.
        v: The limiting rate, in concentration/time.
        K: The half-saturation constant, in concentration units.
        n: The Hill coefficient. Must be positive.
        v0: The leaky (basal) expression rate, in concentration/time.
        transform_v: A function to transform the `v` parameter.
        transform_K: A function to transform the `K` parameter.
        transform_n: A function to transform the `n` parameter.
        transform_v0: A function to transform the `v0` parameter.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Calculate the Hill activator propensity.
        ode_rate_fn: Calculate the Hill activator ODE rate.
    """

    _n_sign: typing.ClassVar[float] = 1.0
    _require_positive_n: typing.ClassVar[bool] = True


class HillRepressor(_AbstractHill1D):
    """Hill kinetics for gene repression by a single regulator.

    This class implements Hill kinetics for modeling gene repression, where the
    expression rate decreases with regulator concentration following an inverted
    sigmoidal response curve: ``v0 + v * K^n / (K^n + X^n)``.

    Attributes:
        regulator: The name of the regulator species that represses the reaction.
        regulator_idx: The index of the regulator species in the state vector.
        v: The limiting rate, in concentration/time.
        K: The half-saturation constant, in concentration units.
        n: The Hill coefficient. Must be positive.
        v0: The leaky (basal) expression rate, in concentration/time.
        transform_v: A function to transform the `v` parameter.
        transform_K: A function to transform the `K` parameter.
        transform_n: A function to transform the `n` parameter.
        transform_v0: A function to transform the `v0` parameter.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Calculate the Hill repressor propensity.
        ode_rate_fn: Calculate the Hill repressor ODE rate.
    """

    _n_sign: typing.ClassVar[float] = -1.0
    _require_positive_n: typing.ClassVar[bool] = True


class HillSingleRegulator(_AbstractHill1D):
    """Hill kinetics for a single regulator with flexible activation/repression.

    This class provides a general form of Hill kinetics that can model both
    activation and repression using a single formulation. The sign of the Hill
    coefficient `n` determines the regulatory behavior (positive for activation,
    negative for repression).

    Attributes:
        regulator: The name of the regulator species.
        regulator_idx: The index of the regulator species in the state vector.
        v: The limiting rate, in concentration/time.
        K: The half-saturation constant, in concentration units.
        n: The Hill coefficient. Positive for activation, negative for repression.
        v0: The leaky (basal) expression rate, in concentration/time.
        transform_v: A transform for the `v` parameter.
        transform_K: A transform for the `K` parameter.
        transform_n: A transform for the `n` parameter.
        transform_v0: A transform for the `v0` parameter.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Calculate the Hill propensity.
        ode_rate_fn: Calculate the Hill ODE rate.
    """

    _n_sign: typing.ClassVar[float] = 1.0
    _require_positive_n: typing.ClassVar[bool] = False

    def __init__(
        self,
        regulator: str,
        v: float | jax.Array,
        K: float | jax.Array,
        n: float | jax.Array,
        v0: float | jax.Array = 0.0,
        transform_v: Callable | None = None,
        transform_K: Callable | None = None,
        transform_n: Callable | None = None,
        transform_v0: Callable | None = None,
        *,
        _regulator_idx: int = -1,
    ):
        """Initializes the HillSingleRegulator kinetics."""
        super().__init__(
            regulator=regulator,
            v=v,
            K=K,
            n=n,
            v0=v0,
            transform_v=transform_v,
            transform_K=transform_K,
            transform_n=transform_n,
            transform_v0=transform_v0,
            _regulator_idx=_regulator_idx,
        )
