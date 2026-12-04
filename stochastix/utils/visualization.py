"""Plotting functions for simulation results visualization."""

from __future__ import annotations

import itertools
import typing
from typing import Any, Literal

import matplotlib.pyplot as plt

from .._state_utils import pytree_to_state

if typing.TYPE_CHECKING:
    from .._simulation_results import SimulationResults

TimeUnit = Literal['ms', 's', 'm', 'h', 'd']


def _maybe_clean(results: SimulationResults) -> SimulationResults:
    """Clean trajectory padding when reaction history is present."""
    if results.reactions is None:
        return results
    return results.clean()


def plot_abundance_dynamic(
    ssa_results: SimulationResults,
    species: str | list[str] | tuple[str, ...] = '*',
    time_unit: TimeUnit = 's',
    figsize: tuple[float, float] = (9, 6),
    line_alpha: float = 0.5,
    log_x_scale: bool = False,
    log_y_scale: bool = False,
    grid_params: dict[str, Any] | None = None,
    ax: plt.Axes | None = None,
    species_labels: list[str] | None = None,
    legend: bool = True,
    base_time_unit: TimeUnit = 's',
) -> tuple[plt.Figure | None, plt.Axes]:
    """Plot the time evolution of molecular abundances.

    Args:
        ssa_results: A SimulationResults object containing time points and abundances.
        species: The species to plot. Can be "*" for all species, a single
            species name, or a list/tuple of species names.
        time_unit: The time unit for the x-axis ('ms', 's', 'm', 'h', 'd').
        figsize: The figure size (width, height).
        line_alpha: The transparency of the plot lines.
        log_x_scale: Whether to use a logarithmic scale for the x-axis.
        log_y_scale: Whether to use a logarithmic scale for the y-axis.
        grid_params: A dictionary of parameters for grid customization.
        ax: A matplotlib.axes.Axes object to plot on. If `None`, a new
            figure and axes are created.
        species_labels: A list of custom labels for the species. If None,
            the species names from `ssa_results` are used.
        legend: Whether to display the legend.
        base_time_unit: Time unit of ssa_results.t ('ms', 's', 'm', 'h', 'd').

    Returns:
        A tuple `(fig, ax)`, where `fig` is the `matplotlib.figure.Figure`
        object (or None if `ax` was provided) and `ax` is the
        `matplotlib.axes.Axes` object.

    Raises:
        ValueError: If `ssa_results` is missing required attributes, `time_unit`
            or `base_time_unit` is invalid, a species name is not found, or
            `species_labels` length does not match the selected species.
    """
    # Input validation
    if not hasattr(ssa_results, 't') or not hasattr(ssa_results, 'x'):
        raise ValueError("ssa_results must have 't' and 'x' attributes")

    if getattr(ssa_results, 'species', None) is None:
        raise ValueError('ssa_results.species must be set to plot abundances.')

    valid_time_units = {'ms': 1e-3, 's': 1, 'm': 60, 'h': 3600, 'd': 86400}
    if time_unit not in valid_time_units:
        raise ValueError(f'time_unit must be one of {list(valid_time_units.keys())}')

    if base_time_unit not in valid_time_units:
        raise ValueError(
            f'base_time_unit must be one of {list(valid_time_units.keys())}'
        )

    # Handle species selection
    if species == '*':
        indices = list(range(len(ssa_results.species)))
    elif isinstance(species, str):
        try:
            indices = [ssa_results.species.index(species)]
        except ValueError as e:
            raise ValueError(
                f"Species '{species}' not found in ssa_results.species"
            ) from e
    else:
        indices = []
        for sp in species:
            try:
                indices.append(ssa_results.species.index(sp))
            except ValueError as e:
                raise ValueError(
                    f"Species '{sp}' not found in ssa_results.species"
                ) from e

    if species_labels is not None and len(species_labels) != len(indices):
        raise ValueError(
            f'species_labels length ({len(species_labels)}) must match number of '
            f'selected species ({len(indices)}).'
        )

    # Set default grid parameters
    grid_params = grid_params or {'alpha': 0.2}

    # Create figure and axes
    user_supplied_ax = ax is not None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = None

    rescale_time = valid_time_units[time_unit] / valid_time_units[base_time_unit]

    # Get color cycle
    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']
    color_cycle = itertools.cycle(colors)

    if user_supplied_ax:
        num_existing_lines = len(ax.get_lines())
        for _ in range(num_existing_lines):
            next(color_cycle)

    # Clean and convert trajectories once outside the species loop.
    is_batched = ssa_results.t.ndim > 1
    if not is_batched:
        cleaned = _maybe_clean(ssa_results)
        single_ts = cleaned.t / rescale_time
        single_xs = pytree_to_state(cleaned.x, ssa_results.species)
        batched_trajs = None
    else:
        n_batch = ssa_results.t.shape[0]
        batched_trajs = []
        for i in range(n_batch):
            cleaned_i = _maybe_clean(ssa_results[i])
            batched_trajs.append(
                (
                    cleaned_i.t / rescale_time,
                    pytree_to_state(cleaned_i.x, ssa_results.species),
                )
            )
        single_ts = None
        single_xs = None

    # Iterate over selected species
    for label_idx, idx in enumerate(indices):
        label = (
            ssa_results.species[idx]
            if species_labels is None
            else species_labels[label_idx]
        )
        color = next(color_cycle)

        if not is_batched:
            ax.plot(
                single_ts,
                single_xs[:, idx],
                alpha=line_alpha,
                label=label if legend else None,
                color=color,
            )
        else:
            for ts_i, xs_i in batched_trajs:
                ax.plot(
                    ts_i,
                    xs_i[:, idx],
                    alpha=line_alpha,
                    color=color,
                )

            if legend:
                ax.plot([], [], label=label, color=color, alpha=0.5, lw=2)

    ax.grid(**grid_params)

    if log_x_scale:
        ax.set_xscale('log')

    if log_y_scale:
        ax.set_yscale('log')

    ax.set_xlabel(f'time [{time_unit}]')
    ax.set_ylabel('number of molecules')

    if legend:
        ax.legend()

    return fig, ax
