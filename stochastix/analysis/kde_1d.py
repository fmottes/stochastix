"""Kernel density estimation functions."""

from __future__ import annotations

import typing

import equinox as eqx
import jax
import jax.numpy as jnp

from ._kde_common import (
    _KERNEL_NAMES,
    KDEKernel,
    _build_grid,
    _local_stencil_radius,
    _local_stencil_weights_1d,
    _nan_probe,
    _resolve_dirichlet_alpha,
    _resolve_kernel_function,
)


def _finalize_1d_counts(
    counts: jax.Array,
    grid_step_data: jax.Array,
    alpha_eff_data: jax.Array,
    *,
    density: bool,
) -> jax.Array:
    if not density:
        return counts

    n_eff = jnp.sum(counts)
    alpha = jnp.asarray(alpha_eff_data, dtype=counts.dtype)
    n_bins = jnp.asarray(counts.shape[-1], dtype=counts.dtype)
    denom = n_eff + alpha * n_bins
    denom = jnp.where(denom > 0, denom, jnp.asarray(1.0, dtype=counts.dtype))
    pmf_smoothed = (counts + alpha) / denom
    return pmf_smoothed / grid_step_data


@eqx.filter_jit
def _probs(
    x_data: jax.Array,
    grid_data: jax.Array,
    w_data: jax.Array | None,
    grid_step_data: jax.Array,
    bw_data: jax.Array,
    alpha_eff_data: jax.Array,
    *,
    density: bool,
    kernel_fn: typing.Callable[[jax.Array, typing.Any], jax.Array],
) -> jax.Array:
    x_b = x_data[:, None]
    grid_b = grid_data[None, :]

    scale = grid_step_data * bw_data
    dist = jnp.abs(x_b - grid_b) / scale
    kernel_vals = kernel_fn(dist, grid_data.dtype)

    row_sum = jnp.sum(kernel_vals, axis=1, keepdims=True)
    row_sum = jnp.where(
        row_sum > 0,
        row_sum,
        jnp.asarray(1.0, dtype=kernel_vals.dtype),
    )
    kernel_vals = kernel_vals / row_sum

    if w_data is None:
        counts = jnp.sum(kernel_vals, axis=0)
    else:
        counts = w_data @ kernel_vals

    return _finalize_1d_counts(counts, grid_step_data, alpha_eff_data, density=density)


@eqx.filter_jit
def _probs_local(
    x_data: jax.Array,
    grid_data: jax.Array,
    w_data: jax.Array | None,
    grid_step_data: jax.Array,
    bw_data: jax.Array,
    alpha_eff_data: jax.Array,
    *,
    density: bool,
    radius: int,
    kernel_fn: typing.Callable[[jax.Array, typing.Any], jax.Array],
) -> jax.Array:
    safe_idx, k_vals = _local_stencil_weights_1d(
        x_data,
        grid_data,
        grid_step_data,
        bw_data,
        radius=radius,
        kernel_fn=kernel_fn,
    )
    if w_data is not None:
        k_vals = k_vals * w_data[:, None]

    counts = (
        jnp.zeros((grid_data.shape[0],), dtype=k_vals.dtype).at[safe_idx].add(k_vals)
    )
    counts = counts + _nan_probe(x_data, counts.dtype)

    return _finalize_1d_counts(counts, grid_step_data, alpha_eff_data, density=density)


def _eval_kde_1d_on_grid(
    x: jax.Array,
    grid: jax.Array,
    grid_step: jax.Array,
    w: jax.Array | None,
    bw: jax.Array,
    alpha_eff: jax.Array,
    *,
    density: bool,
    kernel_fn: typing.Callable[[jax.Array, typing.Any], jax.Array],
    local_radius: int | None,
) -> jax.Array:
    if local_radius is not None:
        return _probs_local(
            x_data=x,
            grid_data=grid,
            w_data=w,
            grid_step_data=grid_step,
            bw_data=bw,
            alpha_eff_data=alpha_eff,
            density=density,
            radius=local_radius,
            kernel_fn=kernel_fn,
        )
    return _probs(
        x_data=x,
        grid_data=grid,
        w_data=w,
        grid_step_data=grid_step,
        bw_data=bw,
        alpha_eff_data=alpha_eff,
        density=density,
        kernel_fn=kernel_fn,
    )


def kde(
    x: jax.Array,
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    kernel: KDEKernel = 'wendland_c2',
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Kernel density estimation with a selectable 1D kernel.

    This computes a JAX-compatible KDE centered at each sample. Supported
    kernels are ``'triangular'``, ``'exponential'``, ``'gaussian'``, and
    ``'wendland_c2'``. Each sample's kernel is renormalized over the evaluation
    grid to avoid boundary mass loss on finite support.

    Note: Dirichlet smoothing
        When ``density=True``, applies add-α smoothing to the multinomial pmf
        implied by the soft counts before converting to a pdf:
        ``p_hat = (counts + α) / (N + α*K)``.
        When ``density=False``, returns raw soft counts (no smoothing).

    Note: JIT-compatibility
        For JIT-compatibility, provide concrete binning parameters. If
        `n_grid_points` or `min_max_vals` are ``None``, bin parameters are
        derived from data outside of JIT.

    Args:
        x: 1D array of samples. If not 1D, it will be flattened.
        n_grid_points: Number of grid points. If ``None``, inferred from the
            integer span ``[floor(min(x)), ceil(max(x))]``.
        min_max_vals: Tuple ``(min_val, max_val)`` defining the bin range. If
            ``None``, determined from data.
        density: If ``True``, returns a probability density function whose
            Riemann sum over the grid integrates to 1 (via normalization by
            ``sum * grid_step``). If ``False``, returns unnormalized
            counts/weights per grid point.
        weights: Optional nonnegative weights per sample (same length as ``x``).
            When provided, kernel contributions are multiplied by these weights.
        bw_multiplier: Kernel scale as a multiple of the bin width. Default is ``1.0``.
        kernel: Type of kernel to use. One of ``'triangular'``,
            ``'exponential'``, ``'gaussian'``, or ``'wendland_c2'``.
            Default is ``'wendland_c2'``.
        dirichlet_alpha: Per-bin pseudo-count for Dirichlet smoothing. Default
            is ``0.1``. Note: ``dirichlet_kappa`` takes priority over this
            parameter if provided.
        dirichlet_kappa: Total pseudo-count for Dirichlet smoothing. If
            provided, takes priority over ``dirichlet_alpha`` and
            ``alpha = kappa / K`` where K is the number of grid points. If
            ``None``, uses ``dirichlet_alpha`` instead.

    Returns:
        A tuple ``(grid, values)`` where:

            - ``grid``: 1D array of evaluation points (bin centers), shape
              ``(n_grid_points,)``.
            - ``values``: 1D array of KDE values at the grid points, shape
              ``(n_grid_points,)``. If ``density=True``, these approximate a PDF.

    Raises:
        ValueError: If ``weights`` length does not match ``x`` length.
        ValueError: If ``kernel`` is not a supported kernel name.
        ValueError: If ``n_grid_points < 1`` or ``min_val > max_val``.
    """
    x = jnp.asarray(x).reshape(-1)
    w = None if weights is None else jnp.asarray(weights).reshape(-1)
    if w is not None and w.shape[0] != x.shape[0]:
        raise ValueError('weights must have the same length as x')
    if kernel not in _KERNEL_NAMES:
        raise ValueError(f'kernel must be one of {_KERNEL_NAMES}, got {kernel!r}')

    grid, grid_step, n_points, is_uniform_positive = _build_grid(
        x, n_grid_points=n_grid_points, min_max_vals=min_max_vals
    )
    bw = jnp.maximum(
        jnp.asarray(bw_multiplier, dtype=grid.dtype),
        jnp.asarray(1e-6, dtype=grid.dtype),
    )
    alpha_eff = _resolve_dirichlet_alpha(
        n_total_bins=n_points,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )
    kernel_fn = _resolve_kernel_function(kernel)

    radius = _local_stencil_radius(kernel, bw_multiplier)
    use_local = (
        radius is not None and is_uniform_positive and (2 * radius + 1) < n_points
    )
    values = _eval_kde_1d_on_grid(
        x=x,
        grid=grid,
        grid_step=grid_step,
        w=w,
        bw=bw,
        alpha_eff=jnp.asarray(alpha_eff, dtype=grid.dtype),
        density=density,
        kernel_fn=kernel_fn,
        local_radius=radius if use_local else None,
    )
    return grid, values


def kde_triangular(
    x: jax.Array,
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Backward-compatible triangular specialization of ``kde``."""
    return kde(
        x=x,
        n_grid_points=n_grid_points,
        min_max_vals=min_max_vals,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='triangular',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )


def kde_exponential(
    x: jax.Array,
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Backward-compatible exponential specialization of ``kde``."""
    return kde(
        x=x,
        n_grid_points=n_grid_points,
        min_max_vals=min_max_vals,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='exponential',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )


def kde_gaussian(
    x: jax.Array,
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Backward-compatible Gaussian specialization of ``kde``."""
    return kde(
        x=x,
        n_grid_points=n_grid_points,
        min_max_vals=min_max_vals,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='gaussian',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )


def kde_wendland_c2(
    x: jax.Array,
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Backward-compatible Wendland C2 specialization of ``kde``.

    Bandwidths below ``1.0`` approach a discrete pmf and usually lose useful
    gradients. Around ``1.5`` is a practical differentiation heuristic.
    """
    return kde(
        x=x,
        n_grid_points=n_grid_points,
        min_max_vals=min_max_vals,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='wendland_c2',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )
