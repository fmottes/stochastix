"""Miscellaneous utility functions."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


def algebraic_sigmoid(x: jax.Array | float) -> jax.Array:
    r"""Compute an algebraic sigmoid function.

    Gradient of this function decays much more slowly in the tails than the standard sigmoid function.
    It is defined as:

    .. math::
        f(x) = 0.5 + (x / (2 * \sqrt{1 + x^2}))

    Args:
        x: The input array.

    Returns:
        The algebraic sigmoid of the input array.
    """
    x_arr = jnp.asarray(x, dtype=jnp.result_type(x, float))
    one = jnp.asarray(1.0, dtype=x_arr.dtype)
    half = jnp.asarray(0.5, dtype=x_arr.dtype)
    two = jnp.asarray(2.0, dtype=x_arr.dtype)
    h = jnp.hypot(one, x_arr)
    pos = half + x_arr / (two * h)
    # Rationalized negative branch avoids catastrophic cancellation for x << 0:
    # 0.5 + x/(2h) = (h + x)/(2h) = 1 / (2h * (h - x)) = (0.5 / h) * (1 / (h - x)).
    # Factored form keeps all intermediates finite even for very large |x|.
    safe_h_minus_x = jnp.where(x_arr < 0, h - x_arr, one)
    neg = (half / h) * (one / safe_h_minus_x)
    return jnp.where(x_arr >= 0, pos, neg)


def rate_constant_conc_to_count(
    rate_constant: jax.Array | float,
    reaction_order: float | jax.Array,
    volume: float | jax.Array,
    use_molar_units: bool = True,
    avogadro_number: float | jax.Array | None = None,
    return_log: bool = False,
) -> jax.Array:
    """Convert a concentration-based rate constant to a count-based constant.

    This converts the macroscopic (deterministic ODE) rate constant ``k`` to the
    mesoscopic (stochastic) propensity constant ``c`` used with molecule counts.

    General relation for an m-th order reaction:
      c = k * (V)^(1 - m)                [number-density units]
      c = k * (N_A * V)^(1 - m)          [molar units]

    Computation is performed in log10 space for numerical stability and interpretability.

    Args:
        rate_constant: Macroscopic rate constant ``k`` (in concentration units).
        reaction_order: Total order ``m`` of the reaction (sum of reactant stoichiometries). May be non-integer for effective kinetics.
        volume: System volume. Liters if ``use_molar_units`` is True.
        use_molar_units: Whether ``k`` is in molar units (e.g., M^(1-m)/s).
        avogadro_number: Optional Avogadro's number override. Defaults to 6.02214076e23.
        return_log: If True, return log10(c) instead of c.

    Returns:
        The propensity constant ``c`` (or its log10 if ``return_log`` is True).

    Raises:
        ValueError: If ``volume`` or ``avogadro_number`` is non-positive, or if ``reaction_order`` is None.
    """
    if reaction_order is None:
        raise ValueError('reaction_order must be provided.')

    # Normalize dtypes to a common floating dtype for stable numeric ops
    k = jnp.asarray(rate_constant)
    vol = jnp.asarray(volume)
    common_dtype = jnp.result_type(k, vol, float)
    k = k.astype(common_dtype)
    vol = vol.astype(common_dtype)

    vol_msg = 'volume must be positive to compute a logarithm-based conversion.'
    if isinstance(vol, jax.core.Tracer):
        vol = eqx.error_if(vol, jnp.any(vol <= 0), vol_msg)
    elif bool(jnp.any(vol <= 0)):
        raise ValueError(vol_msg)

    m = jnp.asarray(reaction_order, dtype=common_dtype)
    one_minus_m = 1 - m

    # log10(k)
    tiny = jnp.finfo(k.dtype).tiny
    log10_k = jnp.log10(jnp.maximum(k, tiny))

    safe_vol = jnp.where(vol > 0, vol, jnp.asarray(1.0, dtype=common_dtype))

    # log10 of scaling base
    if use_molar_units:
        na_raw = 6.02214076e23 if avogadro_number is None else avogadro_number
        na = jnp.asarray(na_raw, dtype=common_dtype)
        na_msg = 'avogadro_number must be positive when provided.'
        if isinstance(na, jax.core.Tracer):
            na = eqx.error_if(na, jnp.any(na <= 0), na_msg)
        elif bool(jnp.any(na <= 0)):
            raise ValueError(na_msg)
        safe_na = jnp.where(na > 0, na, jnp.asarray(1.0, dtype=common_dtype))
        log10_base = jnp.log10(safe_vol) + jnp.log10(safe_na)
    else:
        log10_base = jnp.log10(safe_vol)

    log10_c = log10_k + one_minus_m * log10_base

    if return_log:
        return jnp.where(k <= 0, -jnp.inf, log10_c)

    c = jnp.power(jnp.asarray(10.0, dtype=common_dtype), log10_c)
    return jnp.where(k <= 0, jnp.asarray(0.0, dtype=common_dtype), c)
