"""Kernel density estimation functions for 2D data."""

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

KDE2DKernel = KDEKernel


def _finalize_2d_counts(
    counts: jax.Array,
    grid_step1_data: jax.Array,
    grid_step2_data: jax.Array,
    alpha_eff_data: jax.Array,
    *,
    density: bool,
) -> jax.Array:
    if not density:
        return counts

    n_eff = jnp.sum(counts)
    alpha = jnp.asarray(alpha_eff_data, dtype=counts.dtype)
    n_bins = jnp.asarray(counts.size, dtype=counts.dtype)
    denom = n_eff + alpha * n_bins
    denom = jnp.where(denom > 0, denom, jnp.asarray(1.0, dtype=counts.dtype))
    pmf_smoothed = (counts + alpha) / denom
    return pmf_smoothed / (grid_step1_data * grid_step2_data)


@eqx.filter_jit
def _probs(
    x1_data: jax.Array,
    x2_data: jax.Array,
    grid1_data: jax.Array,
    grid2_data: jax.Array,
    w_data: jax.Array | None,
    grid_step1_data: jax.Array,
    grid_step2_data: jax.Array,
    bw_data: jax.Array,
    alpha_eff_data: jax.Array,
    *,
    density: bool,
    kernel_fn: typing.Callable[[jax.Array, typing.Any], jax.Array],
) -> jax.Array:
    x1_b = x1_data[:, None]
    grid1_b = grid1_data[None, :]
    x2_b = x2_data[:, None]
    grid2_b = grid2_data[None, :]

    scale1 = grid_step1_data * bw_data
    dist1 = jnp.abs(x1_b - grid1_b) / scale1
    kernel_vals1 = kernel_fn(dist1, grid1_data.dtype)

    scale2 = grid_step2_data * bw_data
    dist2 = jnp.abs(x2_b - grid2_b) / scale2
    kernel_vals2 = kernel_fn(dist2, grid2_data.dtype)

    row_sum1 = jnp.sum(kernel_vals1, axis=1, keepdims=True)
    row_sum1 = jnp.where(
        row_sum1 > 0,
        row_sum1,
        jnp.asarray(1.0, dtype=kernel_vals1.dtype),
    )
    kernel_vals1 = kernel_vals1 / row_sum1

    row_sum2 = jnp.sum(kernel_vals2, axis=1, keepdims=True)
    row_sum2 = jnp.where(
        row_sum2 > 0,
        row_sum2,
        jnp.asarray(1.0, dtype=kernel_vals2.dtype),
    )
    kernel_vals2 = kernel_vals2 / row_sum2

    if w_data is None:
        counts = kernel_vals1.T @ kernel_vals2
    else:
        counts = (kernel_vals1 * w_data[:, None]).T @ kernel_vals2

    return _finalize_2d_counts(
        counts, grid_step1_data, grid_step2_data, alpha_eff_data, density=density
    )


@eqx.filter_jit
def _probs_local(
    x1_data: jax.Array,
    x2_data: jax.Array,
    grid1_data: jax.Array,
    grid2_data: jax.Array,
    w_data: jax.Array | None,
    grid_step1_data: jax.Array,
    grid_step2_data: jax.Array,
    bw_data: jax.Array,
    alpha_eff_data: jax.Array,
    *,
    density: bool,
    radius: int,
    kernel_fn: typing.Callable[[jax.Array, typing.Any], jax.Array],
) -> jax.Array:
    safe_idx1, k_vals1 = _local_stencil_weights_1d(
        x1_data,
        grid1_data,
        grid_step1_data,
        bw_data,
        radius=radius,
        kernel_fn=kernel_fn,
    )
    safe_idx2, k_vals2 = _local_stencil_weights_1d(
        x2_data,
        grid2_data,
        grid_step2_data,
        bw_data,
        radius=radius,
        kernel_fn=kernel_fn,
    )

    if w_data is not None:
        k_vals1 = k_vals1 * w_data[:, None]

    k1 = grid1_data.shape[0]
    k2 = grid2_data.shape[0]
    joint_vals = k_vals1[:, :, None] * k_vals2[:, None, :]
    flat_idx = safe_idx1[:, :, None] * k2 + safe_idx2[:, None, :]
    counts = (
        jnp.zeros((k1 * k2,), dtype=joint_vals.dtype)
        .at[flat_idx]
        .add(joint_vals)
        .reshape(k1, k2)
    )
    counts = (
        counts + _nan_probe(x1_data, counts.dtype) + _nan_probe(x2_data, counts.dtype)
    )

    return _finalize_2d_counts(
        counts, grid_step1_data, grid_step2_data, alpha_eff_data, density=density
    )


def kde_2d(
    x1: jax.Array,
    x2: jax.Array,
    n_grid_points1: int | None = None,
    n_grid_points2: int | None = None,
    min_max_vals1: tuple[float, float] | None = None,
    min_max_vals2: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    kernel: KDE2DKernel = 'wendland_c2',
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute a 2D JAX-compatible KDE with selectable kernel.

    This computes a JAX-compatible 2D KDE using a product of two 1D kernels
    centered at each sample, one per dimension. Supported kernels are
    ``'triangular'``, ``'exponential'``, ``'gaussian'``, and ``'wendland_c2'``.
    Each sample's kernel is renormalized over the evaluation grid to avoid
    boundary mass loss on finite support.

    Note: Dirichlet smoothing
        When ``density=True``, applies add-α smoothing to the multinomial pmf
        implied by the soft counts before converting to a pdf:
        ``p_hat = (counts + α) / (N + α*K)``.
        When ``density=False``, returns raw soft counts (no smoothing).

    Note: JIT-compatibility
        For JIT-compatibility, provide concrete binning parameters. If
        `n_grid_points1`, `n_grid_points2`, `min_max_vals1`, or `min_max_vals2`
        are ``None``, bin parameters are derived from data outside of JIT.

    Args:
        x1: 1D array of samples for the first dimension. If not 1D, it is
            flattened.
        x2: 1D array of samples for the second dimension. If not 1D, it is
            flattened. Must have the same length as ``x1``.
        n_grid_points1: Number of grid points for the first dimension. If
            ``None``, inferred from the integer span
            ``[floor(min(x1)), ceil(max(x1))]``.
        n_grid_points2: Number of grid points for the second dimension. If
            ``None``, inferred from the integer span
            ``[floor(min(x2)), ceil(max(x2))]``.
        min_max_vals1: Tuple ``(min_val, max_val)`` defining the range for the
            first dimension. If ``None``, determined from data.
        min_max_vals2: Tuple ``(min_val, max_val)`` defining the range for the
            second dimension. If ``None``, determined from data.
        density: If ``True``, returns a probability density function whose
            Riemann sum over the grid integrates to 1 (via normalization by
            ``sum * grid_step1 * grid_step2``). If ``False``, returns
            unnormalized counts/weights per grid point.
        weights: Optional nonnegative weights per sample (same length as ``x1``
            and ``x2``). When provided, kernel contributions are multiplied by
            these weights.
        bw_multiplier: Kernel scale multiplier relative to the grid step in
            each dimension.
        kernel: Kernel family. Must be one of ``'triangular'``,
            ``'exponential'``, ``'gaussian'``, or ``'wendland_c2'``.
            Default is ``'wendland_c2'``.
        dirichlet_alpha: Per-bin pseudo-count for Dirichlet smoothing. Default
            is ``0.1``. Note: ``dirichlet_kappa`` takes priority over this
            parameter if provided.
        dirichlet_kappa: Total pseudo-count for Dirichlet smoothing. If
            provided, takes priority over ``dirichlet_alpha`` and
            ``alpha = kappa / K`` where K is the total number of grid points
            (K1 * K2). If ``None``, uses ``dirichlet_alpha`` instead.

    Returns:
        A tuple ``(grid1, grid2, values)`` where:

            - ``grid1``: 1D array of evaluation points (bin centers) for the
              first dimension, shape ``(n_grid_points1,)``.
            - ``grid2``: 1D array of evaluation points (bin centers) for the
              second dimension, shape ``(n_grid_points2,)``.
            - ``values``: 2D array of KDE values at the grid points, shape
              ``(n_grid_points1, n_grid_points2)``. If ``density=True``, these
              approximate a PDF.

    Raises:
        ValueError: If ``x1`` and ``x2`` do not have the same length.
        ValueError: If ``weights`` length does not match ``x1``/``x2`` length.
        ValueError: If ``kernel`` is not a supported kernel name.
        ValueError: If grid parameters are invalid.
    """
    x1 = jnp.asarray(x1).reshape(-1)
    x2 = jnp.asarray(x2).reshape(-1)
    if x1.shape[0] != x2.shape[0]:
        raise ValueError('x1 and x2 must have the same length')

    w = None if weights is None else jnp.asarray(weights).reshape(-1)
    if w is not None and w.shape[0] != x1.shape[0]:
        raise ValueError('weights must have the same length as x1 and x2')
    if kernel not in _KERNEL_NAMES:
        raise ValueError(f'kernel must be one of {_KERNEL_NAMES}, got {kernel!r}')

    grid1, grid_step1, n_points1, is_uniform_positive1 = _build_grid(
        x1, n_grid_points=n_grid_points1, min_max_vals=min_max_vals1
    )
    grid2, grid_step2, n_points2, is_uniform_positive2 = _build_grid(
        x2, n_grid_points=n_grid_points2, min_max_vals=min_max_vals2
    )

    bw = jnp.maximum(
        jnp.asarray(bw_multiplier, dtype=grid1.dtype),
        jnp.asarray(1e-6, dtype=grid1.dtype),
    )
    alpha_eff = _resolve_dirichlet_alpha(
        n_total_bins=n_points1 * n_points2,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )
    kernel_fn = _resolve_kernel_function(kernel)

    radius = _local_stencil_radius(kernel, bw_multiplier)
    stencil_width = 0 if radius is None else (2 * radius + 1)
    use_local = (
        radius is not None
        and is_uniform_positive1
        and is_uniform_positive2
        and (stencil_width * stencil_width * 4) < (n_points1 * n_points2)
    )
    if use_local:
        values = _probs_local(
            x1_data=x1,
            x2_data=x2,
            grid1_data=grid1,
            grid2_data=grid2,
            w_data=w,
            grid_step1_data=grid_step1,
            grid_step2_data=grid_step2,
            bw_data=bw,
            alpha_eff_data=jnp.asarray(alpha_eff, dtype=grid1.dtype),
            density=density,
            radius=radius,
            kernel_fn=kernel_fn,
        )
    else:
        values = _probs(
            x1_data=x1,
            x2_data=x2,
            grid1_data=grid1,
            grid2_data=grid2,
            w_data=w,
            grid_step1_data=grid_step1,
            grid_step2_data=grid_step2,
            bw_data=bw,
            alpha_eff_data=jnp.asarray(alpha_eff, dtype=grid1.dtype),
            density=density,
            kernel_fn=kernel_fn,
        )
    return grid1, grid2, values


def kde_triangular_2d(
    x1: jax.Array,
    x2: jax.Array,
    n_grid_points1: int | None = None,
    n_grid_points2: int | None = None,
    min_max_vals1: tuple[float, float] | None = None,
    min_max_vals2: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Backward-compatible triangular specialization of ``kde_2d``."""
    return kde_2d(
        x1=x1,
        x2=x2,
        n_grid_points1=n_grid_points1,
        n_grid_points2=n_grid_points2,
        min_max_vals1=min_max_vals1,
        min_max_vals2=min_max_vals2,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='triangular',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )


def kde_exponential_2d(
    x1: jax.Array,
    x2: jax.Array,
    n_grid_points1: int | None = None,
    n_grid_points2: int | None = None,
    min_max_vals1: tuple[float, float] | None = None,
    min_max_vals2: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Backward-compatible exponential specialization of ``kde_2d``."""
    return kde_2d(
        x1=x1,
        x2=x2,
        n_grid_points1=n_grid_points1,
        n_grid_points2=n_grid_points2,
        min_max_vals1=min_max_vals1,
        min_max_vals2=min_max_vals2,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='exponential',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )


def kde_gaussian_2d(
    x1: jax.Array,
    x2: jax.Array,
    n_grid_points1: int | None = None,
    n_grid_points2: int | None = None,
    min_max_vals1: tuple[float, float] | None = None,
    min_max_vals2: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Backward-compatible Gaussian specialization of ``kde_2d``."""
    return kde_2d(
        x1=x1,
        x2=x2,
        n_grid_points1=n_grid_points1,
        n_grid_points2=n_grid_points2,
        min_max_vals1=min_max_vals1,
        min_max_vals2=min_max_vals2,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='gaussian',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )


def kde_wendland_c2_2d(
    x1: jax.Array,
    x2: jax.Array,
    n_grid_points1: int | None = None,
    n_grid_points2: int | None = None,
    min_max_vals1: tuple[float, float] | None = None,
    min_max_vals2: tuple[float, float] | None = None,
    density: bool = True,
    weights: jax.Array | None = None,
    bw_multiplier: float = 1.0,
    *,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Backward-compatible Wendland C2 specialization of ``kde_2d``."""
    return kde_2d(
        x1=x1,
        x2=x2,
        n_grid_points1=n_grid_points1,
        n_grid_points2=n_grid_points2,
        min_max_vals1=min_max_vals1,
        min_max_vals2=min_max_vals2,
        density=density,
        weights=weights,
        bw_multiplier=bw_multiplier,
        kernel='wendland_c2',
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
    )
