"""Mass-action and constant kinetics for elementary reactions."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.lax import lgamma

from ._base import AbstractKinetics, _identity


class Constant(AbstractKinetics):
    """Constant kinetics for zeroth-order reactions.

    This class implements constant kinetics where the reaction rate is independent
    of species concentrations, representing a zeroth-order reaction.

    Attributes:
        k: The rate constant.
        transform: A function to transform the rate constant `k` before it is
            used, e.g., `jnp.exp` for log-rates.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Computes the constant propensity.
        ode_rate_fn: Computes the constant deterministic rate.
    """

    k: float | jax.Array
    transform: Callable = eqx.field(static=True)

    def __init__(self, k: float | jax.Array, transform: Callable | None = None):
        """Initializes the Constant kinetics.

        Args:
            k: The rate constant.
            transform: A function to transform the rate constant `k` before it's
                used, e.g., `jnp.exp` for log-rates. Defaults to the identity function.
        """
        self.k = k
        self.transform = _identity if transform is None else transform
        self._requires_species = ()

    def propensity_fn(self, x, reactants, t=None, volume=1.0):
        """Computes the constant propensity.

        For zeroth-order reactions, the propensity is independent of species
        counts and volume, and is equal to the rate constant `k`.

        Args:
            x: The current state vector (unused).
            reactants: The reactant stoichiometry (unused).
            t: The current time (unused).
            volume: The system volume (unused).

        Returns:
            The rate constant `k` as a floating-point scalar/array.
        """
        val = self.transform(self.k)
        return jnp.asarray(val, dtype=jnp.result_type(val, float))

    def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
        """Computes the constant deterministic rate.

        For a zeroth-order reaction, the deterministic rate is equal to the
        rate constant `k`.

        Args:
            x: The current state vector (unused).
            reactants: The reactant stoichiometry (unused).
            t: The current time (unused).
            volume: The system volume (unused).

        Returns:
            The rate constant `k` as a floating-point scalar/array.
        """
        val = self.transform(self.k)
        return jnp.asarray(val, dtype=jnp.result_type(val, float))


class MassAction(AbstractKinetics):
    """Mass-action kinetics for elementary reactions.

    The propensity is computed as `k * product_i C(x_i, s_i)`, where `C` is the
    binomial coefficient, `x_i` is the count of species `i`, and `s_i` is its
    stoichiometric coefficient. This corresponds to the standard stochastic
    formulation of mass-action kinetics.

    The deterministic rate is computed as `k * product_i (x_i/V)^s_i`, where `V`
    is the volume.

    Attributes:
        k: The rate constant.
        transform: A function to transform the rate constant `k` before it's
            used, e.g., `jnp.exp` for log-rates.
        _requires_species: Tuple of species names required by this kinetics.

    Methods:
        propensity_fn: Computes the stochastic mass-action propensity.
        ode_rate_fn: Computes the deterministic mass-action rate.
    """

    k: float | jax.Array
    transform: Callable = eqx.field(static=True)

    def __init__(self, k: float | jax.Array, transform: Callable | None = None):
        """Initializes the MassAction kinetics.

        Args:
            k: The rate constant. The units depend on the order of the reaction.
            transform: A function to transform the rate constant `k` before it's
                used, e.g., `jnp.exp` for log-rates. Defaults to the identity function.
        """
        self.k = k
        self.transform = _identity if transform is None else transform
        self._requires_species = ()

    @staticmethod
    def _binom(n, k):
        """Computes the binomial coefficient C(n, k).

        Returns 1.0 when k == 0 regardless of n (so unrelated negative species
        counts do not zero out propensities), 0.0 when k > n, and the standard
        log-gamma binomial otherwise. Uses safe inputs before lgamma so vmap
        never evaluates lgamma at negative integers.
        """
        is_zero = k == 0.0
        valid = (~is_zero) & (k <= n)
        safe_n = jnp.where(valid, n, 1.0)
        safe_k = jnp.where(valid, k, 0.0)
        binom_val = jnp.exp(
            lgamma(safe_n + 1.0) - lgamma(safe_k + 1.0) - lgamma(safe_n - safe_k + 1.0)
        )
        return jnp.where(is_zero, 1.0, jnp.where(valid, binom_val, 0.0))

    def propensity_fn(self, x, reactants, t=None, volume=1.0):
        """Computes the stochastic mass-action propensity.

        The propensity is calculated as `k_corr * product_i C(x_i, s_i)`, where
        `k_corr` is the rate constant corrected for the system volume.

        Args:
            x: The current state vector (species counts).
            reactants: The reactant stoichiometry vector.
            t: The current time (unused).
            volume: The system volume.

        Returns:
            The stochastic propensity value.
        """
        k = self.transform(self.k)
        return mass_action_propensity(k, x, reactants, volume=volume)

    def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
        """Computes the deterministic mass-action rate.

        The rate is calculated as `k * product_i (x_i/V)^s_i`, where `V` is the
        system volume. The final result is returned in units of molecules/time.

        Args:
            x: The current state vector (species counts).
            reactants: The reactant stoichiometry vector.
            t: The current time (unused).
            volume: The system volume.

        Returns:
            The deterministic rate in molecules per unit time.
        """
        k = self.transform(self.k)
        return mass_action_ode_rate(k, x, reactants, volume=volume)


### Mass Action explicit functions utilities


def _safe_conc_pow(concentrations: jax.Array, reactants: jax.Array) -> jax.Array:
    """Compute concentrations**reactants safely without 0**0 NaN gradients."""
    is_zero = reactants == 0.0
    safe_c = jnp.where(is_zero, 1.0, concentrations)
    return jnp.where(is_zero, 1.0, safe_c**reactants)


def mass_action_propensity(
    rate_constant: float | jax.Array,
    x: jax.Array,
    reactants: jax.Array,
    volume: float | jax.Array = 1.0,
) -> jax.Array:
    """Compute the mass action propensity.

    Args:
        rate_constant: The rate constant.
        x: The current state vector.
        reactants: The reactant stoichiometry vector.
        volume: The system volume. Defaults to 1.0.
    """
    order = jnp.sum(reactants)
    # Apply volume correction for macroscopic rate constants
    k_corrected = rate_constant * jnp.power(volume, 1 - order)
    return k_corrected * jnp.prod(jax.vmap(MassAction._binom)(x, reactants))


def _mass_action_propensity_low_order2_unchecked(
    rate_constant: float | jax.Array,
    x: jax.Array,
    reactants: jax.Array,
    volume: float | jax.Array = 1.0,
) -> jax.Array:
    """Unchecked fast mass-action propensity for statically verified {0, 1, 2} coeffs."""
    dtype = jnp.result_type(x, float)
    x = jnp.asarray(x, dtype=dtype)
    reactants = jnp.asarray(reactants, dtype=dtype)
    order = jnp.sum(reactants)
    k_corrected = rate_constant * jnp.power(volume, 1.0 - order)
    term_1 = jnp.where(x >= 1.0, x, 0.0)
    term_2 = jnp.where(x >= 2.0, 0.5 * x * (x - 1.0), 0.0)
    terms = jnp.where(
        reactants == 0.0,
        1.0,
        jnp.where(reactants == 1.0, term_1, term_2),
    )
    return k_corrected * jnp.prod(terms)


def mass_action_propensity_low_order2(
    rate_constant: float | jax.Array,
    x: jax.Array,
    reactants: jax.Array,
    volume: float | jax.Array = 1.0,
) -> jax.Array:
    """Compute mass action propensity optimized for reactant stoichiometries <= 2.

    This kernel is intended for networks where all reactant stoichiometric
    coefficients are integers in {0, 1, 2}. It uses closed-form combinatorial
    terms and falls back to the generic binomial for unexpected coefficients.
    """
    dtype = jnp.result_type(x, float)
    x = jnp.asarray(x, dtype=dtype)
    reactants = jnp.asarray(reactants, dtype=dtype)

    order = jnp.sum(reactants)
    k_corrected = rate_constant * jnp.power(volume, 1 - order)

    is_low_order = jnp.all(
        jnp.logical_or(
            jnp.logical_or(reactants == 0.0, reactants == 1.0), reactants == 2.0
        )
    )

    def _fast_terms():
        term_1 = jnp.where(x >= 1.0, x, 0.0)
        term_2 = jnp.where(x >= 2.0, 0.5 * x * (x - 1.0), 0.0)
        terms = jnp.where(
            reactants == 0.0,
            1.0,
            jnp.where(reactants == 1.0, term_1, term_2),
        )
        return k_corrected * jnp.prod(terms)

    def _fallback_terms():
        return k_corrected * jnp.prod(jax.vmap(MassAction._binom)(x, reactants))

    return jax.lax.cond(is_low_order, _fast_terms, _fallback_terms)


def mass_action_ode_rate(
    rate_constant: float | jax.Array,
    x: jax.Array,
    reactants: jax.Array,
    volume: float | jax.Array = 1.0,
) -> jax.Array:
    """Compute the mass action deterministic rate.

    Args:
        rate_constant: The rate constant.
        x: The current state vector.
        reactants: The reactant stoichiometry vector.
        volume: The system volume. Defaults to 1.0.
    """
    # Convert species counts to concentrations for the rate law
    concentrations = x / volume
    # The rate law is k * product(concentrations^reactants)
    # This gives rate in concentration/time. We multiply by volume
    # to get rate in molecules/time, consistent with the S-matrix.
    rate_in_conc_units = rate_constant * jnp.prod(
        _safe_conc_pow(concentrations, reactants)
    )
    return rate_in_conc_units * volume


def _mass_action_ode_rate_low_order2_unchecked(
    rate_constant: float | jax.Array,
    x: jax.Array,
    reactants: jax.Array,
    volume: float | jax.Array = 1.0,
) -> jax.Array:
    """Unchecked fast deterministic mass-action rate for statically verified {0, 1, 2} coeffs."""
    dtype = jnp.result_type(x, float)
    x = jnp.asarray(x, dtype=dtype)
    reactants = jnp.asarray(reactants, dtype=dtype)
    concentrations = x / volume
    terms = jnp.where(
        reactants == 0.0,
        1.0,
        jnp.where(
            reactants == 1.0,
            concentrations,
            concentrations * concentrations,
        ),
    )
    return rate_constant * jnp.prod(terms) * volume


def mass_action_ode_rate_low_order2(
    rate_constant: float | jax.Array,
    x: jax.Array,
    reactants: jax.Array,
    volume: float | jax.Array = 1.0,
) -> jax.Array:
    """Compute deterministic mass action rate optimized for stoichiometries <= 2.

    This kernel is intended for networks where all reactant stoichiometric
    coefficients are integers in {0, 1, 2}. It uses closed-form powers and
    falls back to generic exponentiation for unexpected coefficients.
    """
    dtype = jnp.result_type(x, float)
    x = jnp.asarray(x, dtype=dtype)
    reactants = jnp.asarray(reactants, dtype=dtype)
    concentrations = x / volume

    is_low_order = jnp.all(
        jnp.logical_or(
            jnp.logical_or(reactants == 0.0, reactants == 1.0), reactants == 2.0
        )
    )

    def _fast_terms():
        terms = jnp.where(
            reactants == 0.0,
            1.0,
            jnp.where(
                reactants == 1.0,
                concentrations,
                concentrations * concentrations,
            ),
        )
        return rate_constant * jnp.prod(terms) * volume

    def _fallback_terms():
        return (
            rate_constant * jnp.prod(_safe_conc_pow(concentrations, reactants)) * volume
        )

    return jax.lax.cond(is_low_order, _fast_terms, _fallback_terms)
