"""Entropy production observables for stochastic trajectories."""

from __future__ import annotations

import math
import typing

import equinox as eqx
import jax
import jax.numpy as jnp

from ..._state_utils import pytree_to_state
from ._utils import (
    _check_window_coverage,
    _mass_action_selected_propensities,
    _normalize_time_window,
    _propensity_trajectory,
    _require_reaction_indices,
    _reverse_propensities_at_successors,
    _safe_divide_by_time,
    _select_rate,
    _total_time,
    _validate_results_for_network,
    _validate_reversible,
    _validate_time_kernel_bw_option,
    _window_time_kernel_correction,
)

if typing.TYPE_CHECKING:
    from ..._simulation_results import SimulationResults
    from ...reaction import ReactionNetwork


def _edge_entropy_surrogate(
    network: ReactionNetwork,
    x_pre: jax.Array,
    t_pre: jax.Array,
    forward_rates: jax.Array,
    reaction_weights: jax.Array,
    valid: jax.Array,
) -> jax.Array:
    """Apply the saved reaction weights to the log ratio on each candidate edge."""
    reverse = network.reverse_reaction_index
    enabled = valid[:, None] & (reverse[None, :] >= 0) & (forward_rates > 0)
    backward = _reverse_propensities_at_successors(network, x_pre, t_pre, enabled)
    # Disabled or singular candidate edges have no finite local surrogate.
    finite = (
        enabled & (backward > 0) & jnp.isfinite(backward) & jnp.isfinite(forward_rates)
    )
    log_ratio = jnp.log(jnp.where(finite, forward_rates, 1.0)) - jnp.log(
        jnp.where(finite, backward, 1.0)
    )
    return jnp.sum(reaction_weights * log_ratio, axis=-1)


def _entropy_production_increments(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    require_reversible: bool = True,
    use_stored_propensities: bool = False,
    surrogate_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-step medium entropy production increments.

    Returns ``(increments, raw_increments)`` where ``raw_increments`` holds the
    primal jump increments across all valid trajectory steps (needed on both
    sides of a time-window boundary by the event-time kernel) and
    ``increments`` attaches the reaction-choice surrogate on ``surrogate_mask``
    steps when ``results.reaction_weights`` is present.
    """
    _require_reaction_indices(results)
    _validate_results_for_network(
        network, results, check_propensities=use_stored_propensities
    )
    _validate_reversible(network, require_reversible)

    reactions = results.reactions
    mask = reactions >= 0

    safe = jnp.maximum(reactions, 0)
    reverse_index = network.reverse_reaction_index
    reverse_channel = (
        reverse_index[safe] if network.n_reactions > 0 else jnp.full_like(reactions, -1)
    )

    x = pytree_to_state(results.x, network.species)
    t = results.t
    t_pre = t[:-1]

    if use_stored_propensities:
        a_all = _propensity_trajectory(network, results, use_stored_propensities=True)
        a_pre = a_all[:-1]
        a_forward = _select_rate(a_pre, reactions)
        a_reverse = _select_rate(a_all[1:], reverse_channel)
    elif network._all_mass_action:
        if results.reaction_weights is None:
            a_pre = None
            a_forward = _mass_action_selected_propensities(network, x[:-1], reactions)
        else:
            a_pre = eqx.filter_vmap(network.propensity_fn)(x[:-1], t_pre)
            a_forward = _select_rate(a_pre, reactions)
        a_reverse = _mass_action_selected_propensities(network, x[1:], reverse_channel)
    else:
        a_pre = eqx.filter_vmap(network.propensity_fn)(x[:-1], t_pre)
        # Evaluate post-jump reverse propensities at the same interval timestamp
        # t_pre so time-dependent protocols compare forward and reverse rates at
        # the same instant.
        a_post = eqx.filter_vmap(network.propensity_fn)(x[1:], t_pre)
        a_forward = _select_rate(a_pre, reactions)
        a_reverse = _select_rate(a_post, reverse_channel)

    # Guard both logarithms against zero rates so singular edges retain their
    # +/-inf values without producing 0 * inf = NaN gradients on finite steps.
    paired = mask & (reverse_channel >= 0)
    pos_fwd = paired & (a_forward > 0)
    pos_rev = paired & (a_reverse > 0)
    pos_both = pos_fwd & pos_rev

    log_ratio = jnp.log(jnp.where(pos_both, a_forward, 1.0)) - jnp.log(
        jnp.where(pos_both, a_reverse, 1.0)
    )
    singular = jnp.where(
        pos_fwd & ~pos_rev,
        jnp.inf,
        jnp.where(~pos_fwd & pos_rev, -jnp.inf, 0.0),
    )
    raw_increments = jnp.where(pos_both, log_ratio, singular)
    # A fired reaction with no reverse channel produces infinite entropy.
    raw_increments = jnp.where(reverse_channel >= 0, raw_increments, jnp.inf)
    # Padded/invalid steps do not contribute.
    raw_increments = jnp.where(mask, raw_increments, 0.0)

    increments = raw_increments
    if results.reaction_weights is not None:
        valid_surrogate = paired & jnp.isfinite(raw_increments)
        if surrogate_mask is not None:
            valid_surrogate = valid_surrogate & surrogate_mask
        surrogate = _edge_entropy_surrogate(
            network,
            x[:-1],
            t_pre,
            a_pre,
            results.reaction_weights,
            valid_surrogate,
        )
        increments = jax.lax.stop_gradient(increments) + (
            surrogate - jax.lax.stop_gradient(surrogate)
        )

    return increments, raw_increments


def _entropy_production_windowed(
    network: ReactionNetwork,
    results: SimulationResults,
    t_initial: jax.Array,
    t_final: jax.Array,
    *,
    require_reversible: bool = True,
    use_stored_propensities: bool = False,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> jax.Array:
    """Compute windowed medium entropy production on already-normalized bounds."""
    event_times = results.t[1:]
    in_interval = (event_times > t_initial) & (event_times <= t_final)
    increments, raw_increments = _entropy_production_increments(
        network,
        results,
        require_reversible=require_reversible,
        use_stored_propensities=use_stored_propensities,
        surrogate_mask=in_interval,
    )
    ep_window = jnp.sum(jnp.where(in_interval, increments, 0.0))
    corr = _window_time_kernel_correction(
        results, raw_increments, t_initial, t_final, time_kernel_bw
    )
    return _check_window_coverage(
        ep_window + corr, network, results, t_initial, t_final
    )


def entropy_production(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    require_reversible: bool = True,
    per_step: bool = False,
    use_stored_propensities: bool = False,
    t_window: tuple[typing.Any, typing.Any] | None = None,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> jax.Array:
    r"""Compute the medium (environment) entropy production of a trajectory.

    For a Markov-jump trajectory that jumps ``x[i] -> x[i+1]`` via reaction
    ``rho``, the entropy produced in the environment is

    ``Delta s_env = sum_i log( a_rho(x[i]) / a_rho_bar(x[i+1]) )``

    where ``a_rho`` is the propensity of the fired reaction and ``a_rho_bar`` is
    the propensity of its reverse reaction evaluated at the post-jump state.
    This log path-rate ratio is the medium entropy flow of the Markov jump
    process. When the rates obey local detailed balance, it can additionally be
    identified with dissipated heat divided by ``k_B T``. Arbitrary user-defined
    kinetics need not admit that physical heat interpretation. The quantity is
    differentiable with respect to the rate parameters.

    With `save_reaction_weights=True` in `stochsimsolve`, the backward pass
    weights the complete log ratio for each candidate reaction. Each reverse
    propensity is evaluated at that reaction's own successor state. This
    preserves the realized jump values and gives a surrogate gradient through
    reaction choice.

    When ``t_window=(t_initial, t_final)`` is supplied, only jumps in
    ``(t_initial, t_final]`` are summed forward, and the backward pass applies
    the same event-time gradient kernel as `SimulationResults.interpolate`
    (controlled by ``time_kernel_bw``) so gradients capture events crossing the
    window boundary. Simulate past ``t_final`` so events exist on both sides of
    the kernel.

    Args:
        network: The reaction network that generated the trajectory.
        results: A single (non-batched) trajectory `SimulationResults`, produced
            by an exact solver with ``save_trajectory=True``.
        require_reversible: If ``True`` (default), raise if any reaction lacks a
            reverse channel (entropy production would diverge). If ``False``,
            steps firing an irreversible reaction contribute ``+inf``.
        per_step: If ``True``, return the per-step increments (shape
            ``(n_steps,)``) instead of their sum. Cannot be combined with
            ``t_window``.
        use_stored_propensities: If ``False`` (default), recompute propensities
            with `network` (safe for differentiating or re-evaluating under a
            different network, and compatible with ``save_propensities=False``).
            If ``True``, reuse `results.propensities` (requires
            ``save_propensities=True``, time-homogeneous kinetics, and an
            uncontrolled trajectory generated by the same `network`).
        t_window: Optional ``(t_initial, t_final)`` physical-time window over
            which to accumulate entropy production. The trajectory must cover
            the window (unless it terminated in an absorbing state). When
            ``None`` (default), integrates over the entire recorded trajectory
            without a boundary time kernel.
        time_kernel_bw: Event-time gradient kernel used when ``t_window`` is
            provided. ``'adaptive'`` (default) uses each event's inverse total
            pre-event propensity (requires ``save_propensities=True``), a
            positive scalar sets a fixed logistic width, and ``0`` disables the
            time kernel. Forward values are unchanged.

    Returns:
        The total medium entropy production (scalar, in nats), or the per-step
        increments if ``per_step=True``.
    """
    _validate_time_kernel_bw_option(time_kernel_bw)
    if t_window is not None:
        if per_step:
            raise ValueError('t_window cannot be combined with per_step=True.')
        t_initial, t_final = _normalize_time_window(t_window)
        return _entropy_production_windowed(
            network,
            results,
            t_initial,
            t_final,
            require_reversible=require_reversible,
            use_stored_propensities=use_stored_propensities,
            time_kernel_bw=time_kernel_bw,
        )

    increments, _ = _entropy_production_increments(
        network,
        results,
        require_reversible=require_reversible,
        use_stored_propensities=use_stored_propensities,
    )
    if per_step:
        return increments
    return jnp.sum(increments)


def entropy_production_rate(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    require_reversible: bool = True,
    use_stored_propensities: bool = False,
    t_window: tuple[typing.Any, typing.Any] | None = None,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> jax.Array:
    """Compute the average medium entropy production rate of a trajectory.

    This is `entropy_production` divided by the observation duration:
    ``t_final - t_initial`` when ``t_window=(t_initial, t_final)`` is given, or
    ``results.t[-1] - results.t[0]`` otherwise. For fixed-time rate gradients,
    pass ``t_window=(t_initial, t_final)`` on a trajectory simulated past
    ``t_final`` so the event-time kernel captures the event-count derivative.
    On ``max_steps``-limited trajectories with ``t_window=None``, gradients flow
    through the elapsed waiting time directly.

    Args:
        network: The reaction network that generated the trajectory.
        results: A single (non-batched) trajectory `SimulationResults`.
        require_reversible: See `entropy_production`.
        use_stored_propensities: See `entropy_production`.
        t_window: Optional ``(t_initial, t_final)`` physical-time window.
        time_kernel_bw: Event-time gradient kernel used when ``t_window`` is
            provided. See `entropy_production`.

    Returns:
        The entropy production rate (scalar, nats per unit time).
    """
    _validate_time_kernel_bw_option(time_kernel_bw)
    if t_window is not None:
        t_initial, t_final = _normalize_time_window(t_window)
        ep = _entropy_production_windowed(
            network,
            results,
            t_initial,
            t_final,
            require_reversible=require_reversible,
            use_stored_propensities=use_stored_propensities,
            time_kernel_bw=time_kernel_bw,
        )
        duration = t_final - t_initial
    else:
        ep = entropy_production(
            network,
            results,
            require_reversible=require_reversible,
            use_stored_propensities=use_stored_propensities,
        )
        duration = _total_time(results)
    return _safe_divide_by_time(ep, duration)


def system_entropy(
    results: SimulationResults,
    species_at_t: tuple[str, typing.Any],
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    *,
    kde_type: str = 'wendland_c2',
    bw_multiplier: float = 1.0,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> jax.Array:
    """Compute the system (Shannon) entropy of a species marginal, in nats.

    In the stochastic-thermodynamics formulation the system entropy is the
    Shannon entropy ``S_sys = -sum p log p`` of the state distribution. This is
    a thin wrapper around `analysis.state_entropy` fixed to natural units
    (nats), estimating the entropy of a single species' marginal from a batched
    ensemble at a chosen physical time.

    Note: Dimensionality, grid resolution, and differentiation
        The KDE estimator supports one species (this function) or two species
        (`analysis.mutual_information` / `kde_2d`). Because `state_entropy`
        computes discrete bin-mass entropy on the evaluation grid, choose a
        unit-spaced integer grid (``min_max_vals=(lo, hi)``,
        ``n_grid_points=hi - lo + 1``) when comparing ``Delta S_sys`` directly
        with microscopic medium entropy production. For gradient-based
        optimization with ``kde_type='wendland_c2'`` on an integer grid, pass
        ``bw_multiplier`` around ``1.5`` (at ``1.0``, integer counts sit at
        zero-slope kernel peaks and yield zero state gradients).

    Args:
        results: Batched `SimulationResults` from an ensemble of simulations.
        species_at_t: Tuple ``(species_name, t)`` with ``t`` a scalar physical
            time.
        n_grid_points: KDE grid points. If ``None``, inferred from data (not
            JIT-able).
        min_max_vals: KDE grid range. If ``None``, inferred from data.
        kde_type: KDE kernel. Default ``'wendland_c2'``.
        bw_multiplier: KDE bandwidth multiplier.
        dirichlet_alpha: Per-bin pseudo-count for Dirichlet smoothing.
        dirichlet_kappa: Total pseudo-count for Dirichlet smoothing (takes
            priority over ``dirichlet_alpha``).
        time_kernel_bw: Event-time gradient kernel passed to
            `analysis.state_entropy`. Pass ``0`` when ``save_propensities=False``.

    Returns:
        The system entropy of the selected species at the requested time, in
        nats.
    """
    # Imported here to keep the analysis.entropy dependency local and avoid any
    # import-order coupling within the analysis package.
    from ..entropy import state_entropy

    return state_entropy(
        results,
        species_at_t,
        n_grid_points=n_grid_points,
        min_max_vals=min_max_vals,
        base=math.e,
        kde_type=kde_type,
        bw_multiplier=bw_multiplier,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_kappa=dirichlet_kappa,
        time_kernel_bw=time_kernel_bw,
    )


def total_entropy_production(
    network: ReactionNetwork,
    results: SimulationResults,
    species: str,
    t_initial: typing.Any,
    t_final: typing.Any,
    *,
    require_reversible: bool = True,
    use_stored_propensities: bool = False,
    n_grid_points: int | None = None,
    min_max_vals: tuple[float, float] | None = None,
    kde_type: str = 'wendland_c2',
    bw_multiplier: float = 1.0,
    dirichlet_alpha: float | None = 0.1,
    dirichlet_kappa: float | None = None,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> jax.Array:
    r"""Compute the ensemble total entropy production between two times.

    The total entropy production decomposes as

    ``Delta S_tot = Delta S_sys + <Delta s_env>``

    where ``<Delta s_env>`` is the ensemble-mean medium entropy production and
    ``Delta S_sys = S_sys(t_final) - S_sys(t_initial)`` is the change in Shannon
    system entropy, estimated for the given species' marginal via KDE. A jump is
    included in the medium term when its event time lies in
    ``(t_initial, t_final]``, and both terms share the same event-time gradient
    kernel (``time_kernel_bw``). Simulate past ``t_final`` so events populate
    both sides of the kernel.

    Note: System-entropy scope
        ``Delta S_sys`` here is the marginal Shannon entropy change of a single
        ``species`` (exact when the system state is determined by that species;
        a marginal approximation otherwise, since a joint entropy over many
        species is not yet available). Pass matching fixed ``n_grid_points`` and
        ``min_max_vals`` (ideally unit-spaced integer bins) so both endpoints
        share the same grid and Dirichlet mass.

    Args:
        network: The reaction network that generated the trajectories.
        results: A **batched** ensemble `SimulationResults` (leading batch axis),
            produced by an exact solver with ``save_trajectory=True``.
        species: The species whose marginal system entropy is used.
        t_initial: Initial physical time for the observation interval.
        t_final: Final physical time for the observation interval (must satisfy
            ``t_final >= t_initial``).
        require_reversible: See `entropy_production`.
        use_stored_propensities: See `entropy_production`.
        n_grid_points: KDE grid points for ``S_sys``.
        min_max_vals: KDE grid range for ``S_sys``.
        kde_type: KDE kernel for ``S_sys``.
        bw_multiplier: KDE bandwidth multiplier for ``S_sys``.
        dirichlet_alpha: Dirichlet smoothing per-bin pseudo-count for ``S_sys``.
        dirichlet_kappa: Dirichlet smoothing total pseudo-count for ``S_sys``.
        time_kernel_bw: Event-time gradient kernel applied to both ``S_sys`` and
            ``<Delta s_env>`` (pass ``0`` if ``save_propensities=False``).

    Returns:
        The total entropy production over ``[t_initial, t_final]`` (scalar, nats).
    """
    if results.reactions is None:
        raise ValueError(
            'total_entropy_production requires trajectories with saved reaction '
            'indices (`save_trajectory=True` with an exact solver).'
        )
    if (
        results.t.ndim != 2
        or results.reactions.ndim != 2
        or not jnp.issubdtype(results.reactions.dtype, jnp.integer)
    ):
        raise ValueError(
            'total_entropy_production requires batched exact-solver '
            '`SimulationResults` (leading batch axis, 2D `t` and integer 2D '
            '`reactions`).'
        )

    _validate_time_kernel_bw_option(time_kernel_bw)
    t_initial, t_final = _normalize_time_window(
        (t_initial, t_final), arg_names=('t_initial', 't_final')
    )

    def _medium(single_results: SimulationResults) -> jax.Array:
        return _entropy_production_windowed(
            network,
            single_results,
            t_initial,
            t_final,
            require_reversible=require_reversible,
            use_stored_propensities=use_stored_propensities,
            time_kernel_bw=time_kernel_bw,
        )

    mean_medium = jnp.mean(eqx.filter_vmap(_medium)(results))

    kde_kwargs = {
        'n_grid_points': n_grid_points,
        'min_max_vals': min_max_vals,
        'kde_type': kde_type,
        'bw_multiplier': bw_multiplier,
        'dirichlet_alpha': dirichlet_alpha,
        'dirichlet_kappa': dirichlet_kappa,
        'time_kernel_bw': time_kernel_bw,
    }
    s_initial = system_entropy(results, (species, t_initial), **kde_kwargs)
    s_final = system_entropy(results, (species, t_final), **kde_kwargs)

    return mean_medium + (s_final - s_initial)
