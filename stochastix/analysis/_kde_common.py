"""Shared helpers and kernel definitions for 1D and 2D KDE functions."""

from __future__ import annotations

import math
import typing

import jax
import jax.numpy as jnp

KDEKernel = typing.Literal['triangular', 'exponential', 'gaussian', 'wendland_c2']
_KERNEL_NAMES = ('triangular', 'exponential', 'gaussian', 'wendland_c2')
_COMPACT_KERNELS = frozenset({'triangular', 'wendland_c2'})


def _triangular_kernel(dist: jax.Array, dtype: typing.Any) -> jax.Array:
    return jnp.maximum(jnp.asarray(0.0, dtype), jnp.asarray(1.0, dtype) - dist)


def _exponential_kernel(dist: jax.Array, _dtype: typing.Any) -> jax.Array:
    return jnp.exp(-dist)


def _gaussian_kernel(dist: jax.Array, _dtype: typing.Any) -> jax.Array:
    return jnp.exp(-0.5 * (dist * dist))


def _wendland_c2_kernel(dist: jax.Array, dtype: typing.Any) -> jax.Array:
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    four = jnp.asarray(4.0, dtype)
    r = jnp.clip(dist, zero, one)
    val = (one - r) ** 4 * (four * r + one)
    return jnp.where(jnp.isnan(dist), dist, jnp.where(dist < one, val, zero))


def _resolve_kernel_function(
    kernel: KDEKernel,
) -> typing.Callable[[jax.Array, typing.Any], jax.Array]:
    kernel_functions: dict[str, typing.Callable[[jax.Array, typing.Any], jax.Array]] = {
        'triangular': _triangular_kernel,
        'exponential': _exponential_kernel,
        'gaussian': _gaussian_kernel,
        'wendland_c2': _wendland_c2_kernel,
    }
    return kernel_functions[kernel]


def _resolve_dirichlet_alpha(
    n_total_bins: int,
    dirichlet_alpha: float | None,
    dirichlet_kappa: float | None,
) -> float:
    if dirichlet_kappa is not None:
        alpha_eff = float(dirichlet_kappa) / float(n_total_bins)
    elif dirichlet_alpha is not None:
        alpha_eff = float(dirichlet_alpha)
    else:
        alpha_eff = 0.0
    return max(alpha_eff, 0.0)


def _build_grid(
    x: jax.Array,
    n_grid_points: int | None,
    min_max_vals: tuple[float, float] | None,
) -> tuple[jax.Array, jax.Array, int, bool]:
    """Build a 1D evaluation grid and return `(grid, grid_step, n_points, is_uniform_positive)`."""
    if min_max_vals is None:
        min_val: typing.Any = jnp.floor(jnp.min(x))
        max_val: typing.Any = jnp.ceil(jnp.max(x))
    else:
        min_val, max_val = min_max_vals
        if (
            not isinstance(min_val, jax.core.Tracer)
            and not isinstance(max_val, jax.core.Tracer)
            and float(min_val) > float(max_val)
        ):
            raise ValueError(
                f'min_max_vals must satisfy min_val <= max_val, got ({min_val}, {max_val}).'
            )

    if n_grid_points is None:
        n_points = int(max_val - min_val) + 1 if max_val >= min_val else 1
    else:
        n_points = int(n_grid_points)
        if n_points < 1:
            raise ValueError(f'n_grid_points must be at least 1, got {n_points}.')

    grid = jnp.linspace(min_val, max_val, n_points)
    if n_points > 1:
        raw_step = (grid[-1] - grid[0]) / jnp.asarray(n_points - 1, dtype=grid.dtype)
        grid_step = jnp.where(
            raw_step > 0, raw_step, jnp.asarray(1e-6, dtype=grid.dtype)
        )
        is_uniform_positive = (
            not isinstance(raw_step, jax.core.Tracer)
            and math.isfinite(float(raw_step))
            and float(raw_step) > 0.0
            and math.isfinite(float(grid[0]))
            and math.isfinite(float(grid[-1]))
        )
    else:
        grid_step = jnp.asarray(1.0, dtype=grid.dtype)
        is_uniform_positive = False

    return grid, grid_step, n_points, is_uniform_positive


def _local_stencil_radius(
    kernel: KDEKernel,
    bw_multiplier: float | jax.Array,
) -> int | None:
    """Return concrete stencil half-width for compact kernels, or None to use dense path."""
    if kernel not in _COMPACT_KERNELS or isinstance(bw_multiplier, jax.core.Tracer):
        return None
    bw_val = float(bw_multiplier)
    if not math.isfinite(bw_val):
        return None
    bw_eff = max(bw_val, 1e-6)
    return max(1, math.ceil(bw_eff))


def _local_stencil_weights_1d(
    x_data: jax.Array,
    grid_data: jax.Array,
    grid_step_data: jax.Array,
    bw_data: jax.Array,
    *,
    radius: int,
    kernel_fn: typing.Callable[[jax.Array, typing.Any], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Compute local bin indices and row-normalized weights for a compact 1D kernel."""
    n_bins = grid_data.shape[0]
    offsets = jnp.arange(-radius, radius + 1, dtype=jnp.int32)
    u = (x_data - grid_data[0]) / grid_step_data
    # Clamp in float before int32 cast to prevent overflow/wraparound for large/inf samples.
    center = jnp.clip(
        jnp.floor(u),
        jnp.asarray(-radius - 1, dtype=u.dtype),
        jnp.asarray(n_bins + radius, dtype=u.dtype),
    ).astype(jnp.int32)
    idx = center[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < n_bins)
    safe_idx = jnp.clip(idx, 0, n_bins - 1)

    scale = grid_step_data * bw_data
    dist = jnp.abs(x_data[:, None] - grid_data[safe_idx]) / scale
    k_vals = jnp.where(
        valid,
        kernel_fn(dist, grid_data.dtype),
        jnp.asarray(0.0, dtype=grid_data.dtype),
    )

    row_sum = jnp.sum(k_vals, axis=1, keepdims=True)
    row_sum = jnp.where(
        row_sum > 0,
        row_sum,
        jnp.asarray(1.0, dtype=k_vals.dtype),
    )
    k_vals = k_vals / row_sum
    return safe_idx, k_vals


def _nan_probe(x_data: jax.Array, dtype: typing.Any) -> jax.Array:
    """Return 0.0 when x_data has no NaNs and NaN otherwise, without a NaN literal."""
    zero = jnp.asarray(0.0, dtype=dtype)
    return jnp.sum(jnp.where(jnp.isnan(x_data), x_data.astype(dtype), zero))
