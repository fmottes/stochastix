"""Two-dimensional Hill kinetics for dual-regulator gene expression."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import nn

from ._base import AbstractKinetics, _identity, _replace_fields


def _check_single_param(
    val: float | jax.Array | None,
    transform: Callable | None,
    name: str,
    err_suffix: str = '',
) -> None:
    if val is None or isinstance(val, jax.core.Tracer):
        return
    if val < 0:
        if transform is None:
            raise ValueError(f'`{name}` must be positive{err_suffix}.')
        warnings.warn(
            f'`{name}` is negative. Please ensure the provided `transform_{name}` '
            'maps it to a positive value.'
        )


def _check_params(v, transform_v, v0, transform_v0, K, transform_K, n, transform_n):
    _check_single_param(v, transform_v, 'v')
    _check_single_param(v0, transform_v0, 'v0')
    _check_single_param(K, transform_K, 'K')
    _check_single_param(n, transform_n, 'n', err_suffix=' for activators/repressors')


def _safe_log_powers(
    x_num: jax.Array,
    x_den: jax.Array | float,
    y_num: jax.Array,
    y_den: jax.Array | float,
    n1: jax.Array | float,
    n2: jax.Array | float,
):
    """Compute finite log((x_num / x_den)^n1), log((y_num / y_den)^n2) and positivity masks."""
    dtype = jnp.result_type(x_num, x_den, y_num, y_den, n1, n2, float)
    x_f = jnp.asarray(x_num, dtype=dtype)
    kx_f = jnp.asarray(x_den, dtype=dtype)
    y_f = jnp.asarray(y_num, dtype=dtype)
    ky_f = jnp.asarray(y_den, dtype=dtype)
    n1_f = jnp.asarray(n1, dtype=dtype)
    n2_f = jnp.asarray(n2, dtype=dtype)

    tiny = jnp.finfo(dtype).tiny
    one = jnp.asarray(1.0, dtype=dtype)
    pos_x = x_f > 0
    pos_y = y_f > 0
    safe_x = jnp.where(pos_x, x_f, one)
    safe_y = jnp.where(pos_y, y_f, one)
    # Clamp K <= 0 to `tiny` in log-space rather than forming X / tiny, which
    # overflows to inf and produces NaN gradients (or inf - inf in competitive AR).
    safe_kx = jnp.where(kx_f > 0, kx_f, tiny)
    safe_ky = jnp.where(ky_f > 0, ky_f, tiny)
    lx = n1_f * (jnp.log(safe_x) - jnp.log(safe_kx))
    ly = n2_f * (jnp.log(safe_y) - jnp.log(safe_ky))
    return pos_x, pos_y, lx, ly


def _hill_aa_fn(pos_x, pos_y, lx, ly, logic, competitive_binding):
    """Dimensionless production rate for two activators."""
    if logic == 'and':
        # P(A1 bound AND A2 bound) = P(A1 bound) * P(A2 bound)
        p1 = jnp.where(pos_x, nn.sigmoid(lx), 0.0)
        p2 = jnp.where(pos_y, nn.sigmoid(ly), 0.0)
        return p1 * p2

    # or logic
    if competitive_binding:
        # (X^n1 + Y^n2) / (1 + X^n1 + Y^n2) = sigmoid(logaddexp(lx, ly))
        both = nn.sigmoid(jnp.logaddexp(lx, ly))
        only_x = nn.sigmoid(lx)
        only_y = nn.sigmoid(ly)
        return jnp.where(
            pos_x & pos_y,
            both,
            jnp.where(pos_x, only_x, jnp.where(pos_y, only_y, 0.0)),
        )

    # independent binding: p1 + (1 - p1) * p2 avoids cancellation near 0
    p1 = jnp.where(pos_x, nn.sigmoid(lx), 0.0)
    p1_unbound = jnp.where(pos_x, nn.sigmoid(-lx), 1.0)
    p2 = jnp.where(pos_y, nn.sigmoid(ly), 0.0)
    return p1 + p1_unbound * p2


def _hill_rr_fn(pos_x, pos_y, lx, ly, logic, competitive_binding):
    """Dimensionless production rate for two repressors."""
    if logic == 'and':
        # P(R1 unbound AND R2 unbound)
        if competitive_binding:
            # 1 / (1 + X^n1 + Y^n2) = sigmoid(-logaddexp(lx, ly))
            both = nn.sigmoid(-jnp.logaddexp(lx, ly))
            only_x = nn.sigmoid(-lx)
            only_y = nn.sigmoid(-ly)
            return jnp.where(
                pos_x & pos_y,
                both,
                jnp.where(pos_x, only_x, jnp.where(pos_y, only_y, 1.0)),
            )

        # independent binding
        p1_unbound = jnp.where(pos_x, nn.sigmoid(-lx), 1.0)
        p2_unbound = jnp.where(pos_y, nn.sigmoid(-ly), 1.0)
        return p1_unbound * p2_unbound

    # or logic, competitive_binding=False
    # P(R1 unbound OR R2 unbound) = p1_unbound + p1_bound * p2_unbound
    p1_unbound = jnp.where(pos_x, nn.sigmoid(-lx), 1.0)
    p1_bound = jnp.where(pos_x, nn.sigmoid(lx), 0.0)
    p2_unbound = jnp.where(pos_y, nn.sigmoid(-ly), 1.0)
    return p1_unbound + p1_bound * p2_unbound


def _hill_ar_fn(pos_x, pos_y, lx, ly, logic, competitive_binding):
    """Dimensionless production rate for one activator and one repressor."""
    if logic == 'and':
        # P(A bound AND R unbound)
        if competitive_binding:
            # X^n1 / (1 + X^n1 + Y^n2) = sigmoid(lx - logaddexp(0, ly))
            both = nn.sigmoid(lx - jnp.logaddexp(0.0, ly))
            only_x = nn.sigmoid(lx)
            return jnp.where(pos_x, jnp.where(pos_y, both, only_x), 0.0)

        # independent binding
        p_a_bound = jnp.where(pos_x, nn.sigmoid(lx), 0.0)
        p_r_unbound = jnp.where(pos_y, nn.sigmoid(-ly), 1.0)
        return p_a_bound * p_r_unbound

    # or logic: P(A bound OR R unbound)
    if competitive_binding:
        # (1 + X^n1) / (1 + X^n1 + Y^n2) = sigmoid(logaddexp(0, lx) - ly)
        both = nn.sigmoid(jnp.logaddexp(0.0, lx) - ly)
        only_y = nn.sigmoid(-ly)
        return jnp.where(pos_y, jnp.where(pos_x, both, only_y), 1.0)

    # independent binding: p_a_bound + p_a_unbound * p_r_unbound
    p_a_bound = jnp.where(pos_x, nn.sigmoid(lx), 0.0)
    p_a_unbound = jnp.where(pos_x, nn.sigmoid(-lx), 1.0)
    p_r_unbound = jnp.where(pos_y, nn.sigmoid(-ly), 1.0)
    return p_a_bound + p_a_unbound * p_r_unbound


def _eval_hill_2d_conc(
    X1_conc, X2_conc, v, v0, K1, K2, n1, n2, hill_fn, logic, competitive_binding
):
    pos_x, pos_y, lx, ly = _safe_log_powers(X1_conc, K1, X2_conc, K2, n1, n2)
    prop = hill_fn(pos_x, pos_y, lx, ly, logic, competitive_binding)
    return v0 + v * prop


class HillAA(AbstractKinetics):
    """Hill kinetics for gene regulation by two activators.

    This class implements Hill kinetics for modeling gene expression regulated
    by two activator species, supporting different logical combinations (AND/OR)
    and binding modes (competitive/independent).

    Attributes:
        activator1: The name of the first activator species.
        activator2: The name of the second activator species.
        activator1_idx: The index of the first activator in the state vector.
        activator2_idx: The index of the second activator in the state vector.
        logic: The logic for gene expression, either 'and' or 'or'.
        competitive_binding: Whether the activators bind competitively.
        v: The limiting rate, in concentration/time.
        v0: The leaky (basal) expression rate, in concentration/time.
        K1: The half-saturation constant for the first activator, in concentration.
        K2: The half-saturation constant for the second activator, in concentration.
        n1: The Hill coefficient for the first activator (must be positive).
        n2: The Hill coefficient for the second activator (must be positive).
        transform_v: A function to transform the `v` parameter.
        transform_K1: A function to transform the `K1` parameter.
        transform_K2: A function to transform the `K2` parameter.
        transform_n1: A function to transform the `n1` parameter.
        transform_n2: A function to transform the `n2` parameter.
        transform_v0: A function to transform the `v0` parameter.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Calculate the Hill activator-activator propensity.
        ode_rate_fn: Calculates the deterministic ODE rate for two activators.
    """

    activator1: str = eqx.field(static=True)
    activator2: str = eqx.field(static=True)
    activator1_idx: int = eqx.field(static=True)
    activator2_idx: int = eqx.field(static=True)
    logic: str = eqx.field(static=True)
    competitive_binding: bool = eqx.field(static=True)

    v: float | jax.Array
    transform_v: Callable = eqx.field(static=True)
    v0: float | jax.Array
    transform_v0: Callable = eqx.field(static=True)
    K1: float | jax.Array
    transform_K1: Callable = eqx.field(static=True)
    K2: float | jax.Array
    transform_K2: Callable = eqx.field(static=True)
    n1: float | jax.Array
    transform_n1: Callable = eqx.field(static=True)
    n2: float | jax.Array
    transform_n2: Callable = eqx.field(static=True)

    def __init__(
        self,
        activator1: str,
        activator2: str,
        v: float | jax.Array,
        K1: float | jax.Array,
        K2: float | jax.Array,
        n1: float | jax.Array,
        n2: float | jax.Array,
        logic: str,
        competitive_binding: bool = False,
        v0: float | jax.Array = 0.0,
        transform_v: Callable | None = None,
        transform_K1: Callable | None = None,
        transform_K2: Callable | None = None,
        transform_n1: Callable | None = None,
        transform_n2: Callable | None = None,
        transform_v0: Callable | None = None,
        *,
        _activator1_idx: int = -1,
        _activator2_idx: int = -1,
    ):
        """Initializes the HillAA kinetics.

        Raises:
            ValueError: If `logic` is not 'and' or 'or', or if `logic` is 'and'
                and `competitive_binding` is True.
        """
        if logic not in ('and', 'or'):
            raise ValueError("`logic` must be either 'and' or 'or'.")
        if logic == 'and' and competitive_binding:
            raise ValueError(
                '`and` logic is not compatible with `competitive_binding=True` for HillAA.'
            )

        _check_params(
            v, transform_v, v0, transform_v0, K1, transform_K1, n1, transform_n1
        )
        _check_single_param(K2, transform_K2, 'K')
        _check_single_param(
            n2, transform_n2, 'n', err_suffix=' for activators/repressors'
        )

        self.activator1 = activator1
        self.activator2 = activator2
        self.logic = logic
        self.competitive_binding = competitive_binding
        self.v = v
        self.transform_v = _identity if transform_v is None else transform_v
        self.v0 = v0
        self.transform_v0 = _identity if transform_v0 is None else transform_v0
        self.K1 = K1
        self.transform_K1 = _identity if transform_K1 is None else transform_K1
        self.K2 = K2
        self.transform_K2 = _identity if transform_K2 is None else transform_K2
        self.n1 = n1
        self.transform_n1 = _identity if transform_n1 is None else transform_n1
        self.n2 = n2
        self.transform_n2 = _identity if transform_n2 is None else transform_n2

        self._requires_species = (activator1, activator2)
        self.activator1_idx = _activator1_idx
        self.activator2_idx = _activator2_idx

    def _bind_to_network(self, species_map: dict[str, int]):
        """Binds the kinetics to a network by setting the regulator indices."""
        return _replace_fields(
            self,
            activator1_idx=species_map[self.activator1],
            activator2_idx=species_map[self.activator2],
        )

    def propensity_fn(self, x, reactants, t=None, volume=1.0):
        """Calculate the Hill activator-activator propensity."""
        rate_in_conc = _eval_hill_2d_conc(
            x[self.activator1_idx] / volume,
            x[self.activator2_idx] / volume,
            self.transform_v(self.v),
            self.transform_v0(self.v0),
            self.transform_K1(self.K1),
            self.transform_K2(self.K2),
            self.transform_n1(self.n1),
            self.transform_n2(self.n2),
            _hill_aa_fn,
            self.logic,
            self.competitive_binding,
        )
        return rate_in_conc * volume

    def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
        """Calculates the deterministic ODE rate for two activators."""
        return self.propensity_fn(x, reactants, t, volume)


class HillRR(AbstractKinetics):
    """Hill kinetics for gene regulation by two repressors.

    This class implements Hill kinetics for modeling gene expression regulated
    by two repressor species, supporting different logical combinations (AND/OR)
    and binding modes (competitive/independent).

    Attributes:
        repressor1: The name of the first repressor species.
        repressor2: The name of the second repressor species.
        repressor1_idx: The index of the first repressor in the state vector.
        repressor2_idx: The index of the second repressor in the state vector.
        logic: The logic for gene expression. Use 'and' for (NOT R1 AND NOT R2) and 'or' for (NOT R1 OR NOT R2).
        competitive_binding: Whether the repressors bind competitively.
        v: The limiting rate, in concentration/time.
        v0: The leaky (basal) expression rate, in concentration/time.
        K1: The half-saturation constant for the first repressor, in concentration.
        K2: The half-saturation constant for the second repressor, in concentration.
        n1: The Hill coefficient for the first repressor (must be positive).
        n2: The Hill coefficient for the second repressor (must be positive).
        transform_v: A function to transform the `v` parameter.
        transform_K1: A function to transform the `K1` parameter.
        transform_K2: A function to transform the `K2` parameter.
        transform_n1: A function to transform the `n1` parameter.
        transform_n2: A function to transform the `n2` parameter.
        transform_v0: A function to transform the `v0` parameter.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Calculate the Hill repressor-repressor propensity.
        ode_rate_fn: Calculates the deterministic ODE rate for two repressors.
    """

    repressor1: str = eqx.field(static=True)
    repressor2: str = eqx.field(static=True)
    repressor1_idx: int = eqx.field(static=True)
    repressor2_idx: int = eqx.field(static=True)
    logic: str = eqx.field(static=True)
    competitive_binding: bool = eqx.field(static=True)

    v: float | jax.Array
    transform_v: Callable = eqx.field(static=True)
    v0: float | jax.Array
    transform_v0: Callable = eqx.field(static=True)
    K1: float | jax.Array
    transform_K1: Callable = eqx.field(static=True)
    K2: float | jax.Array
    transform_K2: Callable = eqx.field(static=True)
    n1: float | jax.Array
    transform_n1: Callable = eqx.field(static=True)
    n2: float | jax.Array
    transform_n2: Callable = eqx.field(static=True)

    def __init__(
        self,
        repressor1: str,
        repressor2: str,
        v: float | jax.Array,
        K1: float | jax.Array,
        K2: float | jax.Array,
        n1: float | jax.Array,
        n2: float | jax.Array,
        logic: str,
        competitive_binding: bool = False,
        v0: float | jax.Array = 0.0,
        transform_v: Callable | None = None,
        transform_K1: Callable | None = None,
        transform_K2: Callable | None = None,
        transform_n1: Callable | None = None,
        transform_n2: Callable | None = None,
        transform_v0: Callable | None = None,
        *,
        _repressor1_idx: int = -1,
        _repressor2_idx: int = -1,
    ):
        """Initializes the HillRR kinetics.

        Raises:
            ValueError: If `logic` is not 'and' or 'or', or if `logic` is 'or'
                and `competitive_binding` is True.
        """
        if logic not in ('and', 'or'):
            raise ValueError("`logic` must be either 'and' or 'or'.")
        if logic == 'or' and competitive_binding:
            raise ValueError(
                '`or` logic is not compatible with `competitive_binding=True` for HillRR.'
            )

        _check_params(
            v, transform_v, v0, transform_v0, K1, transform_K1, n1, transform_n1
        )
        _check_single_param(K2, transform_K2, 'K')
        _check_single_param(
            n2, transform_n2, 'n', err_suffix=' for activators/repressors'
        )

        self.repressor1 = repressor1
        self.repressor2 = repressor2
        self.logic = logic
        self.competitive_binding = competitive_binding
        self.v = v
        self.transform_v = _identity if transform_v is None else transform_v
        self.v0 = v0
        self.transform_v0 = _identity if transform_v0 is None else transform_v0
        self.K1 = K1
        self.transform_K1 = _identity if transform_K1 is None else transform_K1
        self.K2 = K2
        self.transform_K2 = _identity if transform_K2 is None else transform_K2
        self.n1 = n1
        self.transform_n1 = _identity if transform_n1 is None else transform_n1
        self.n2 = n2
        self.transform_n2 = _identity if transform_n2 is None else transform_n2

        self._requires_species = (repressor1, repressor2)
        self.repressor1_idx = _repressor1_idx
        self.repressor2_idx = _repressor2_idx

    def _bind_to_network(self, species_map: dict[str, int]):
        """Binds the kinetics to a network by setting the regulator indices."""
        return _replace_fields(
            self,
            repressor1_idx=species_map[self.repressor1],
            repressor2_idx=species_map[self.repressor2],
        )

    def propensity_fn(self, x, reactants, t=None, volume=1.0):
        """Calculate the Hill repressor-repressor propensity."""
        rate_in_conc = _eval_hill_2d_conc(
            x[self.repressor1_idx] / volume,
            x[self.repressor2_idx] / volume,
            self.transform_v(self.v),
            self.transform_v0(self.v0),
            self.transform_K1(self.K1),
            self.transform_K2(self.K2),
            self.transform_n1(self.n1),
            self.transform_n2(self.n2),
            _hill_rr_fn,
            self.logic,
            self.competitive_binding,
        )
        return rate_in_conc * volume

    def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
        """Calculates the deterministic ODE rate for two repressors."""
        return self.propensity_fn(x, reactants, t, volume)


class HillAR(AbstractKinetics):
    """Hill kinetics for gene regulation by one activator and one repressor.

    This class implements Hill kinetics for modeling gene expression regulated
    by both an activator and a repressor species, supporting different logical
    combinations (AND/OR) and binding modes (competitive/independent).

    Attributes:
        activator: The name of the activator species.
        repressor: The name of the repressor species.
        activator_idx: The index of the activator in the state vector.
        repressor_idx: The index of the repressor in the state vector.
        logic: The logic for gene expression. Use 'and' for (A AND NOT R) and 'or' for (A OR NOT R).
        competitive_binding: Whether the regulators bind competitively.
        v: The limiting rate, in concentration/time.
        v0: The leaky (basal) expression rate, in concentration/time.
        Ka: The half-saturation constant for the activator, in concentration.
        Kr: The half-saturation constant for the repressor, in concentration.
        na: The Hill coefficient for the activator (must be positive).
        nr: The Hill coefficient for the repressor (must be positive).
        transform_v: A function to transform the `v` parameter.
        transform_Ka: A function to transform the `Ka` parameter.
        transform_Kr: A function to transform the `Kr` parameter.
        transform_na: A function to transform the `na` parameter.
        transform_nr: A function to transform the `nr` parameter.
        transform_v0: A function to transform the `v0` parameter.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Calculate the Hill activator-repressor propensity.
        ode_rate_fn: Calculates the deterministic ODE rate for one activator and one repressor.
    """

    activator: str = eqx.field(static=True)
    repressor: str = eqx.field(static=True)
    activator_idx: int = eqx.field(static=True)
    repressor_idx: int = eqx.field(static=True)
    logic: str = eqx.field(static=True)
    competitive_binding: bool = eqx.field(static=True)

    v: float | jax.Array
    transform_v: Callable = eqx.field(static=True)
    v0: float | jax.Array
    transform_v0: Callable = eqx.field(static=True)
    Ka: float | jax.Array
    transform_Ka: Callable = eqx.field(static=True)
    Kr: float | jax.Array
    transform_Kr: Callable = eqx.field(static=True)
    na: float | jax.Array
    transform_na: Callable = eqx.field(static=True)
    nr: float | jax.Array
    transform_nr: Callable = eqx.field(static=True)

    def __init__(
        self,
        activator: str,
        repressor: str,
        v: float | jax.Array,
        Ka: float | jax.Array,
        Kr: float | jax.Array,
        na: float | jax.Array,
        nr: float | jax.Array,
        logic: str,
        competitive_binding: bool = False,
        v0: float | jax.Array = 0.0,
        transform_v: Callable | None = None,
        transform_Ka: Callable | None = None,
        transform_Kr: Callable | None = None,
        transform_na: Callable | None = None,
        transform_nr: Callable | None = None,
        transform_v0: Callable | None = None,
        *,
        _activator_idx: int = -1,
        _repressor_idx: int = -1,
    ):
        """Initializes the HillAR kinetics.

        Raises:
            ValueError: If `logic` is not 'and' or 'or'.
        """
        if logic not in ('and', 'or'):
            raise ValueError("`logic` must be either 'and' or 'or'.")

        _check_params(
            v, transform_v, v0, transform_v0, Ka, transform_Ka, na, transform_na
        )
        _check_single_param(Kr, transform_Kr, 'K')
        _check_single_param(
            nr, transform_nr, 'n', err_suffix=' for activators/repressors'
        )

        self.activator = activator
        self.repressor = repressor
        self.logic = logic
        self.competitive_binding = competitive_binding
        self.v = v
        self.transform_v = _identity if transform_v is None else transform_v
        self.v0 = v0
        self.transform_v0 = _identity if transform_v0 is None else transform_v0
        self.Ka = Ka
        self.transform_Ka = _identity if transform_Ka is None else transform_Ka
        self.Kr = Kr
        self.transform_Kr = _identity if transform_Kr is None else transform_Kr
        self.na = na
        self.transform_na = _identity if transform_na is None else transform_na
        self.nr = nr
        self.transform_nr = _identity if transform_nr is None else transform_nr

        self._requires_species = (activator, repressor)
        self.activator_idx = _activator_idx
        self.repressor_idx = _repressor_idx

    def _bind_to_network(self, species_map: dict[str, int]):
        """Binds the kinetics to a network by setting the regulator indices."""
        return _replace_fields(
            self,
            activator_idx=species_map[self.activator],
            repressor_idx=species_map[self.repressor],
        )

    def propensity_fn(self, x, reactants, t=None, volume=1.0):
        """Calculate the Hill activator-repressor propensity."""
        rate_in_conc = _eval_hill_2d_conc(
            x[self.activator_idx] / volume,
            x[self.repressor_idx] / volume,
            self.transform_v(self.v),
            self.transform_v0(self.v0),
            self.transform_Ka(self.Ka),
            self.transform_Kr(self.Kr),
            self.transform_na(self.na),
            self.transform_nr(self.nr),
            _hill_ar_fn,
            self.logic,
            self.competitive_binding,
        )
        return rate_in_conc * volume

    def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
        """Calculates the deterministic ODE rate for one activator and one repressor."""
        return self.propensity_fn(x, reactants, t, volume)
