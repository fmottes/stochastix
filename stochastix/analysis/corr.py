"""Data analysis functions for simulation results."""

from __future__ import annotations

import typing

import equinox as eqx
import jax
import jax.numpy as jnp

from .._state_utils import pytree_to_state

if typing.TYPE_CHECKING:
    from .._simulation_results import SimulationResults


_FFT_CORR_THRESHOLD = 64


@eqx.filter_jit
def _autocorr_1d(signal: jax.Array) -> jax.Array:
    """JIT-compiled 1D autocorrelation (direct for small n, zero-padded FFT for large n)."""
    n = signal.shape[0]
    signal_norm = signal - jnp.mean(signal)
    if n <= _FFT_CORR_THRESHOLD:
        corr_positive_lags = jnp.correlate(signal_norm, signal_norm, mode='full')[
            n - 1 :
        ]
    else:
        fft_len = 1 << (2 * n - 1).bit_length()
        spec = jnp.fft.rfft(signal_norm, n=fft_len)
        corr_positive_lags = jnp.fft.irfft(spec * jnp.conj(spec), n=fft_len)[:n]
    norm = jnp.sum(signal_norm**2)
    safe_norm = jnp.where(norm > 0, norm, jnp.asarray(1.0, dtype=signal_norm.dtype))
    return jnp.where(
        norm > 0,
        corr_positive_lags / safe_norm,
        jnp.asarray(0.0, dtype=corr_positive_lags.dtype),
    )


def autocorrelation(
    results: SimulationResults,
    n_points: int = 1000,
    species: str | tuple[str, ...] = '*',
    *,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> tuple[jax.Array, jax.Array]:
    """Compute the autocorrelation of species trajectories.

    This function first interpolates the simulation data onto a regular time
    grid. Then, it calculates the normalized autocorrelation for each specified
    species' trajectory. The core computation is JIT-compiled for performance.

    Args:
        results: The `SimulationResults` object from a `stochsimsolve` simulation.
        n_points: The number of points for the interpolation grid. Must be at least 2.
        species: The species for which to compute the autocorrelation. Can be
            "*" for all species, or a string or tuple of strings for specific species.
        time_kernel_bw: Event-time gradient kernel passed to `results.interpolate`.
            Zero disables it, a positive value sets a fixed width, and 'adaptive' (default)
            uses saved propensities. Forward values are unchanged. The grid spans
            the saved trajectory; kernels near its boundaries have truncated tails.

    Returns:
        Tuple `(lags, autocorrs)` where:

            - `lags`: The time lags for the autocorrelation, in the same units as
              the simulation time.
            - `autocorrs`: A 2D array where `autocorrs[:, i]` is the
              autocorrelation of the i-th species.

    Raises:
        ValueError: If `n_points < 2` or if `results` is batched.
    """
    if n_points < 2:
        raise ValueError(f'n_points must be at least 2, got {n_points}.')
    if results.t.ndim != 1:
        raise ValueError(
            'autocorrelation expects a single trajectory (1D results.t); '
            'index a trajectory or vmap over a batch.'
        )

    t_start = results.t[0]
    t_end = results.t[-1]
    dt = (t_end - t_start) / (n_points - 1)
    t_interp = jnp.linspace(t_start, t_end, n_points)

    # Interpolate the state trajectory to the new time grid.
    observed = results.interpolate(t_interp, time_kernel_bw=time_kernel_bw)
    x = pytree_to_state(observed.x, results.species)

    if species != '*':
        if isinstance(species, str):
            species = (species,)
        species_indices = [results.species.index(s) for s in species]
        x = x[:, jnp.array(species_indices, dtype=jnp.int32)]

    autocorrs = eqx.filter_vmap(_autocorr_1d, in_axes=1, out_axes=1)(x)
    lags = jnp.arange(autocorrs.shape[0]) * dt
    return lags, autocorrs


@eqx.filter_jit
def _cross_corr_1d(x1: jax.Array, x2: jax.Array) -> tuple[jax.Array, int]:
    """JIT-compiled 1D cross-correlation (direct for small n, zero-padded FFT for large n)."""
    n_timesteps = x1.shape[0]
    x1_norm = x1 - jnp.mean(x1)
    x2_norm = x2 - jnp.mean(x2)

    if n_timesteps <= _FFT_CORR_THRESHOLD:
        cross_corr_raw = jnp.correlate(x1_norm, x2_norm, mode='full')
    else:
        fft_len = 1 << (2 * n_timesteps - 1).bit_length()
        spec1 = jnp.fft.rfft(x1_norm, n=fft_len)
        spec2 = jnp.fft.rfft(x2_norm, n=fft_len)
        raw = jnp.fft.irfft(spec1 * jnp.conj(spec2), n=fft_len)
        cross_corr_raw = jnp.concatenate(
            [raw[fft_len - (n_timesteps - 1) :], raw[:n_timesteps]]
        )

    # Compute individual L2 norms separately to avoid norm1_sq * norm2_sq overflow/underflow.
    norm1_sq = jnp.sum(x1_norm**2)
    norm2_sq = jnp.sum(x2_norm**2)
    valid = (norm1_sq > 0) & (norm2_sq > 0)
    # Guard before sqrt: masking sqrt(0) afterwards still gives NaN gradients.
    norm1 = jnp.sqrt(
        jnp.where(norm1_sq > 0, norm1_sq, jnp.asarray(1.0, dtype=x1_norm.dtype))
    )
    norm2 = jnp.sqrt(
        jnp.where(norm2_sq > 0, norm2_sq, jnp.asarray(1.0, dtype=x2_norm.dtype))
    )
    corr = jnp.where(
        valid,
        cross_corr_raw / (norm1 * norm2),
        jnp.asarray(0.0, dtype=cross_corr_raw.dtype),
    )

    return corr, n_timesteps


def cross_correlation(
    results: SimulationResults,
    species1: str,
    species2: str,
    n_points: int = 1000,
    *,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> tuple[jax.Array, jax.Array]:
    """Compute the cross-correlation between two species trajectories.

    This function interpolates the simulation data onto a regular time grid and
    then computes the normalized cross-correlation between two specified species.

    Args:
        results: The `SimulationResults` object from a `stochsimsolve` simulation.
        species1: The name of the first species.
        species2: The name of the second species.
        n_points: The number of points for the interpolation grid. Must be at least 2.
        time_kernel_bw: Event-time gradient kernel passed to `results.interpolate`.
            Zero disables it, a positive value sets a fixed width, and 'adaptive' (default)
            uses saved propensities. Forward values are unchanged. The grid spans
            the saved trajectory; kernels near its boundaries have truncated tails.

    Returns:
        A tuple `(lags, cross_corr)` where:

            - `lags`: The time lags for the cross-correlation.
            - `cross_corr`: A 1D array of the cross-correlation values.

    Raises:
        ValueError: If `n_points < 2` or if `results` is batched.
    """
    if n_points < 2:
        raise ValueError(f'n_points must be at least 2, got {n_points}.')
    if results.t.ndim != 1:
        raise ValueError(
            'cross_correlation expects a single trajectory (1D results.t); '
            'index a trajectory or vmap over a batch.'
        )

    t_start = results.t[0]
    t_end = results.t[-1]
    dt = (t_end - t_start) / (n_points - 1)
    t_interp = jnp.linspace(t_start, t_end, n_points)

    # Interpolate the state trajectory to the new time grid.
    observed = results.interpolate(t_interp, time_kernel_bw=time_kernel_bw)
    x = pytree_to_state(observed.x, results.species)

    idx1 = results.species.index(species1)
    idx2 = results.species.index(species2)
    x1 = x[:, idx1]
    x2 = x[:, idx2]

    cross_corr, n_timesteps = _cross_corr_1d(x1, x2)
    lags = (jnp.arange(cross_corr.shape[0]) - (n_timesteps - 1)) * dt
    return lags, cross_corr
