import jax.numpy as jnp
import matplotlib.pyplot as plt
import pytest

from stochastix import SimulationResults
from stochastix.utils.visualization import plot_abundance_dynamic


def test_plot_abundance_dynamic_runs():
    # Create dummy data
    times = jnp.linspace(0, 10, 100)
    species_counts = jnp.vstack([jnp.sin(times), jnp.cos(times)]).T
    results = SimulationResults(
        t=times,
        x=species_counts,
        propensities=jnp.zeros((99, 2)),
        reactions=jnp.zeros((99, 1)),
        species=('S0', 'S1'),
        time_overflow=False,
    )

    # Test if it runs without error
    fig, ax = plot_abundance_dynamic(results)
    # Check return types
    assert fig is not None
    assert isinstance(ax, plt.Axes)
    plt.close(fig)  # Close the figure to avoid displaying it


def test_plot_abundance_dynamic_with_options():
    # Create dummy data
    times = jnp.linspace(0, 10, 100)
    species_counts = jnp.vstack(
        [
            jnp.sin(times) + 1,  # Add 1 to avoid log(0)
            jnp.cos(times) + 1,
        ]
    ).T
    results = SimulationResults(
        t=times,
        x=species_counts,
        propensities=jnp.zeros((99, 2)),
        reactions=jnp.zeros((99, 1)),
        species=('S0', 'S1'),
        time_overflow=False,
    )

    # Test with various options
    fig, ax = plot_abundance_dynamic(
        results,
        species=['S0'],
        species_labels=['Species A'],
        log_x_scale=True,
        log_y_scale=True,
        time_unit='m',
    )
    assert fig is not None
    assert isinstance(ax, plt.Axes)
    assert ax.get_xscale() == 'log'
    assert ax.get_yscale() == 'log'
    assert ax.get_xlabel() == 'time [m]'
    assert len(ax.get_lines()) == 1
    assert ax.get_legend().get_texts()[0].get_text() == 'Species A'
    plt.close(fig)


def test_plot_abundance_dynamic_input_validation():
    # Test with invalid ssa_results
    with pytest.raises(
        ValueError, match="ssa_results must have 't' and 'x' attributes"
    ):
        plot_abundance_dynamic(None)

    class MockResults:
        pass

    with pytest.raises(
        ValueError, match="ssa_results must have 't' and 'x' attributes"
    ):
        plot_abundance_dynamic(MockResults())

    # Test with invalid time_unit
    times = jnp.linspace(0, 10, 100)
    species_counts = jnp.zeros((100, 2))
    results = SimulationResults(
        t=times,
        x=species_counts,
        propensities=jnp.zeros((99, 2)),
        reactions=jnp.zeros((99, 1)),
        species=('S0', 'S1'),
        time_overflow=False,
    )

    with pytest.raises(ValueError, match='time_unit must be one of'):
        plot_abundance_dynamic(results, time_unit='invalid')

    with pytest.raises(ValueError, match='species_labels length'):
        plot_abundance_dynamic(results, species=['S0', 'S1'], species_labels=['only1'])


def test_plot_abundance_dynamic_batched_legend_false_ms_and_no_reactions():
    import warnings

    times = jnp.linspace(0, 10, 20)
    x_single = jnp.vstack([jnp.sin(times), jnp.cos(times)]).T

    # Batched results with legend=False should not add invisible legend lines
    batched = SimulationResults(
        t=jnp.stack([times, times], axis=0),
        x=jnp.stack([x_single, x_single * 2.0], axis=0),
        propensities=jnp.zeros((2, 19, 2)),
        reactions=jnp.zeros((2, 19), dtype=jnp.int32),
        species=('S0', 'S1'),
        time_overflow=jnp.array([False, False]),
    )
    fig, ax = plot_abundance_dynamic(
        batched, time_unit='ms', base_time_unit='s', legend=False
    )
    assert len(ax.get_lines()) == 4  # 2 trajectories x 2 species, no dummy legend lines
    assert ax.get_legend() is None
    assert ax.get_xlabel() == 'time [ms]'
    plt.close(fig)

    # Results without reactions (e.g. MeanFieldModel / interpolated) should not warn
    no_rxn = SimulationResults(
        t=times,
        x=x_single,
        propensities=None,
        reactions=None,
        species=('S0', 'S1'),
        time_overflow=None,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, ax = plot_abundance_dynamic(no_rxn)
        plt.close(fig)
    assert not caught
