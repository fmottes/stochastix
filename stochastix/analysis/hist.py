"""KDE and histogram functions for simulation results."""

from __future__ import annotations

import typing

import equinox as eqx
import jax
import jax.numpy as jnp

from .._state_utils import pytree_to_state
from ._kde_common import (
    _KERNEL_NAMES,
    _build_grid,
    _local_stencil_radius,
    _resolve_dirichlet_alpha,
    _resolve_kernel_function,
)
from ._utils import normalize_time_scalar
from .kde_1d import _eval_kde_1d_on_grid

if typing.TYPE_CHECKING:
    from .._simulation_results import SimulationResults


def state_kde(
    results: SimulationResults,
    species: str | tuple[str, ...],
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    density: bool = True,
    t: typing.Any = None,
    *,
    kde_type: str = 'wendland_c2',
    bw_multiplier: float = 1.0,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> tuple[jax.Array, jax.Array]:
    """Compute a kernel density estimate (KDE) of the state distribution.

    This function is a convenience wrapper around KDE functions that specifically
    operates on the state of batched `SimulationResults`. It supports multiple
    kernel types for density estimation.

    Args:
        results: The `SimulationResults` from a `stochsimsolve` simulation.
            This should contain a batch of simulation trajectories (e.g. from
            vmapping over `stochsimsolve`).
        species: The species for which to compute the KDE. Can be a single
            species name or a tuple of names.
        n_grid_points: Number of grid points to use. If ``None``, inferred from
            the integer span ``[floor(min(x)), ceil(max(x))]``.
        min_max_vals: Tuple ``(min_val, max_val)`` defining the grid range. If
            ``None``, determined from data.
        density: If ``True``, returns a probability density function whose
            Riemann sum over the grid integrates to 1. If ``False``, returns
            unnormalized counts/weights per grid point.
        t: Scalar physical time at which to compute the KDE. If ``None``
            (default), uses the final recorded state with `time_kernel_bw=0`.
            An explicit time is required with the default adaptive kernel.
        kde_type: Type of kernel to use. One of ``'triangular'``, ``'exponential'``,
            ``'gaussian'``, or ``'wendland_c2'``. Default is ``'wendland_c2'``.
        bw_multiplier: Kernel bandwidth multiplier. Controls the width of the
            kernel relative to the grid step size. Default is ``1.0``.
        dirichlet_alpha: Per-bin pseudo-count for Dirichlet smoothing. Default is
            ``0.1``. Note: ``dirichlet_kappa`` takes priority over this parameter
            if provided.
        dirichlet_kappa: Total pseudo-count for Dirichlet smoothing. If provided,
            takes priority over ``dirichlet_alpha`` and ``alpha = kappa / K`` where
            K is the number of grid points. If ``None``, uses ``dirichlet_alpha``
            instead.
        time_kernel_bw: Event-time gradient kernel passed to `results.interpolate`.
            Zero disables it, a positive value sets a fixed width, and 'adaptive' (default)
            uses saved propensities. Forward values are unchanged. Supply enough
            trajectory coverage beyond the observation for the kernel tails.

    Returns:
        A tuple ``(grid, values)`` where:

            - ``grid``: 1D array of evaluation points (grid centers), shape
              ``(n_grid_points,)``.
            - ``values``: 2D array where ``values[:, i]`` is the KDE values for the
              i-th species at the specified time point, shape
              ``(n_grid_points, n_species)``. If ``density=True``, these approximate
              a PDF.

    Raises:
        ValueError: If a time kernel is enabled without an explicit `t`.
    """
    if isinstance(species, str):
        species = (species,)

    species_indices = jnp.array(
        [results.species.index(s) for s in species], dtype=jnp.int32
    )

    if t is None:
        message = (
            'An explicit observation time t is required when using time_kernel_bw. '
            'Pass time_kernel_bw=0 to read the final recorded state without a time kernel.'
        )
        if isinstance(time_kernel_bw, str) or (
            not eqx.is_array(time_kernel_bw) and time_kernel_bw != 0
        ):
            raise ValueError(message)
        x = pytree_to_state(results.x, results.species)[:, -1, species_indices]
        if eqx.is_array(time_kernel_bw):
            if time_kernel_bw.ndim != 0:
                raise ValueError('time_kernel_bw must be a scalar.')
            x = eqx.error_if(x, time_kernel_bw != 0, message)
    else:
        t = normalize_time_scalar(t, arg_name='t')
        results = results.interpolate(t, time_kernel_bw=time_kernel_bw)
        x = pytree_to_state(results.x, results.species)[:, species_indices]

    # Validate selected kernel before vmapping.
    if kde_type not in _KERNEL_NAMES:
        raise ValueError(
            f'kde_type must be one of {list(_KERNEL_NAMES)}, got {kde_type}'
        )

    # Determine grid once (all species share the same evaluation grid).
    grid, grid_step, n_points, is_uniform_positive = _build_grid(
        x, n_grid_points=n_grid_points, min_max_vals=min_max_vals
    )
    bw = jnp.maximum(
        jnp.asarray(bw_multiplier, dtype=grid.dtype),
        jnp.asarray(1e-6, dtype=grid.dtype),
    )
    alpha_eff = jnp.asarray(
        _resolve_dirichlet_alpha(
            n_total_bins=n_points,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_kappa=dirichlet_kappa,
        ),
        dtype=grid.dtype,
    )
    kernel_fn = _resolve_kernel_function(kde_type)
    radius = _local_stencil_radius(kde_type, bw_multiplier)
    local_radius = (
        radius
        if (radius is not None and is_uniform_positive and (2 * radius + 1) < n_points)
        else None
    )

    def _get_kde(data: jax.Array) -> jax.Array:
        return _eval_kde_1d_on_grid(
            x=data,
            grid=grid,
            grid_step=grid_step,
            w=None,
            bw=bw,
            alpha_eff=alpha_eff,
            density=density,
            kernel_fn=kernel_fn,
            local_radius=local_radius,
        )

    # Vectorize over the species
    values = eqx.filter_vmap(_get_kde, in_axes=1, out_axes=1)(x)

    return grid, values
