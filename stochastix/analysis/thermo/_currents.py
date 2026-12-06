"""Reaction currents and thermodynamic affinities."""

from __future__ import annotations

import typing

import equinox as eqx
import jax
import jax.numpy as jnp

from ..._state_utils import pytree_to_state
from ._utils import (
    _check_window_coverage,
    _normalize_time_window,
    _propensity_trajectory,
    _require_reaction_indices,
    _reverse_propensities_at_successors,
    _safe_divide_by_time,
    _total_time,
    _validate_results_for_network,
    _validate_reversible,
    _validate_time_kernel_bw_option,
    _window_time_kernel_correction,
)

if typing.TYPE_CHECKING:
    from ..._simulation_results import SimulationResults
    from ...reaction import ReactionNetwork

_AFFINITY_REDUCTIONS = ('none', 'mean', 'time_average')


def affinities(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    reduce: str = 'mean',
    require_reversible: bool = True,
    use_stored_propensities: bool = False,
) -> jax.Array:
    r"""Compute stochastic edge affinities along a trajectory.

    For reaction ``rho`` with state change ``nu_rho``, the affinity of the
    stochastic transition edge leaving state ``x`` at time ``t`` is

    ``A_rho(x, t) = log( a_rho(x, t) / a_rho_bar(x + nu_rho, t) )``

    Thus the reverse propensity is evaluated at the state on the other end of
    the same Markov-jump edge (at the same timestamp ``t``), not at ``x``. This
    finite-copy correction is what distinguishes the stochastic affinity from
    the macroscopic same-state reaction-coordinate convention. Channels that
    cannot fire at a state are assigned zero affinity because no outgoing edge
    exists there.

    Args:
        network: The reaction network that generated the trajectory.
        results: A single (non-batched) trajectory `SimulationResults`.
        reduce: How to reduce over the visited states. One of ``'none'`` (return
            the per-step affinity of every channel, shape ``(n_steps,
            n_reactions)``), ``'mean'`` (uniform average over valid reaction
            steps, shape ``(n_reactions,)``), or ``'time_average'``
            (dwell-time-weighted average over all positive-duration intervals,
            including the censored terminal dwell, shape ``(n_reactions,)``).
        require_reversible: If ``True`` (default), raise if any reaction lacks a
            reverse channel. If ``False``, channels without a reverse have
            affinity ``+inf`` wherever enabled.
        use_stored_propensities: If ``False`` (default), recompute forward
            propensities with `network` (safe when re-evaluating or
            differentiating with respect to a new network, and compatible with
            ``save_propensities=False``). If ``True``, reuse
            `results.propensities` for the forward propensities (requires
            ``save_propensities=True`` and an uncontrolled trajectory generated
            by the same `network`). Reverse propensities at successor states are
            always computed.

    Returns:
        The reaction affinities, reduced as requested (see ``reduce``).
    """
    if reduce not in _AFFINITY_REDUCTIONS:
        raise ValueError(
            f'reduce must be one of {list(_AFFINITY_REDUCTIONS)}, got {reduce!r}.'
        )
    _require_reaction_indices(results)
    _validate_results_for_network(
        network, results, check_propensities=use_stored_propensities
    )
    _validate_reversible(network, require_reversible)

    x = pytree_to_state(results.x, network.species)
    x_pre = x[:-1]
    t_pre = results.t[:-1]

    if use_stored_propensities:
        a_pre = _propensity_trajectory(network, results, use_stored_propensities=True)[
            :-1
        ]
    else:
        a_pre = eqx.filter_vmap(network.propensity_fn)(x_pre, t_pre)

    enabled = a_pre > 0
    has_reverse = network.reverse_reaction_index >= 0
    a_reverse = _reverse_propensities_at_successors(
        network, x_pre, t_pre, enabled & has_reverse[None, :]
    )

    # Guard both logarithms against zero reverse propensity so singular edges
    # retain +inf without poisoning gradients of other finite channels.
    finite_edge = enabled & has_reverse[None, :] & (a_reverse > 0)
    safe_forward = jnp.where(finite_edge, a_pre, 1.0)
    safe_reverse = jnp.where(finite_edge, a_reverse, 1.0)
    log_ratio = jnp.log(safe_forward) - jnp.log(safe_reverse)

    affinity = jnp.where(
        finite_edge,
        log_ratio,
        jnp.where(enabled, jnp.inf, 0.0),
    )

    mask = results.reactions >= 0
    if reduce == 'none':
        return jnp.where(mask[:, None], affinity, 0.0)

    if reduce == 'mean':
        weights = mask.astype(a_pre.dtype)
        reduction_mask = mask
    else:  # 'time_average'
        dt = jnp.diff(results.t)
        weights = dt
        # Include the censored dwell from the final reaction to the observation
        # endpoint even though no reaction fires at the end of that interval.
        reduction_mask = dt > 0

    # Mask affinity before multiplying by weights so padded steps never form
    # inf * 0 = NaN in either the forward or backward pass.
    masked_affinity = jnp.where(reduction_mask[:, None], affinity, 0.0)
    masked_weights = jnp.where(reduction_mask, weights, 0.0)[:, None]
    # Keep non-finite channels (+inf) forward without letting 0 * inf in their
    # backward pass poison the shared dwell-time cotangent for finite channels.
    finite_affinity = jnp.isfinite(masked_affinity)
    safe_affinity = jnp.where(finite_affinity, masked_affinity, 0.0)
    weighted = jnp.where(
        finite_affinity, safe_affinity * masked_weights, masked_affinity
    )
    tiny = jnp.finfo(a_pre.dtype).tiny
    denom = jnp.maximum(jnp.sum(masked_weights), tiny)
    num = jnp.sum(weighted, axis=0)
    finite_num = jnp.isfinite(num)
    safe_num = jnp.where(finite_num, num, 0.0)
    return jnp.where(finite_num, safe_num / denom, num)


def reaction_currents(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    normalize_by_time: bool = True,
    t_window: tuple[typing.Any, typing.Any] | None = None,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> jax.Array:
    r"""Compute the net current through each reaction channel.

    The net current of channel ``rho`` counts its firings minus those of its
    reverse channel ``rho_bar``:

    ``J_rho = (#rho - #rho_bar) / T``

    (the ``/ T`` applied only when ``normalize_by_time=True``). Irreversible
    channels have no reverse to subtract, so their current is just their firing
    count.

    Note: Differentiability
        With `save_reaction_weights=True` in `stochsimsolve`, the forward
        counts remain exact and the backward pass uses the solver's
        surrogate derivative through reaction choice. When
        ``t_window=(t_initial, t_final)`` is supplied on a trajectory simulated
        past ``t_final``, the backward pass also applies the event-time gradient
        kernel (``time_kernel_bw``) so gradients capture events crossing the
        window boundaries. Without saved weights or a time window, counts come
        from integer reaction indices and carry no gradient.

    Args:
        network: The reaction network that generated the trajectory.
        results: A single (non-batched) trajectory `SimulationResults`.
        normalize_by_time: If ``True`` (default), divide counts by the
            observation duration (``t_final - t_initial`` when ``t_window`` is
            given, or ``results.t[-1] - results.t[0]`` otherwise) to give a
            rate; otherwise return net counts.
        t_window: Optional ``(t_initial, t_final)`` physical-time window over
            which to accumulate firings. The trajectory must cover the window
            (unless it terminated in an absorbing state). When ``None``
            (default), counts all recorded firings without a boundary time
            kernel.
        time_kernel_bw: Event-time gradient kernel used when ``t_window`` is
            provided. ``'adaptive'`` (default) uses each event's inverse total
            pre-event propensity (requires ``save_propensities=True``), a
            positive scalar sets a fixed width, and ``0`` disables the kernel.

    Returns:
        The per-channel net current, shape ``(n_reactions,)``.
    """
    _require_reaction_indices(results)
    _validate_results_for_network(network, results)
    _validate_time_kernel_bw_option(time_kernel_bw)

    reactions = results.reactions
    valid = reactions >= 0
    if t_window is not None:
        t_initial, t_final = _normalize_time_window(t_window)
        event_times = results.t[1:]
        in_interval = (event_times > t_initial) & (event_times <= t_final)
        mask = valid & in_interval
    else:
        mask = valid

    if results.reaction_weights is None:
        if network.n_reactions == 0:
            counts = jnp.zeros(0, dtype=reactions.dtype)
        else:
            safe = jnp.maximum(reactions, 0)
            counts = (
                jnp.zeros(network.n_reactions, dtype=reactions.dtype)
                .at[safe]
                .add(mask.astype(reactions.dtype))
            )
    else:
        fired = jnp.where(mask[:, None], results.reaction_weights, 0.0)
        counts = jnp.sum(fired, axis=0)

    if t_window is not None and (eqx.is_array(time_kernel_bw) or time_kernel_bw != 0):
        float_dtype = jnp.result_type(counts, results.t, float)
        if results.reaction_weights is not None:
            step_fired = results.reaction_weights.astype(float_dtype)
        elif network.n_reactions == 0:
            step_fired = jnp.zeros((reactions.shape[0], 0), dtype=float_dtype)
        else:
            safe = jnp.maximum(reactions, 0)
            step_fired = jnp.where(
                valid[:, None],
                jax.nn.one_hot(safe, network.n_reactions, dtype=float_dtype),
                0.0,
            )
        corr = _window_time_kernel_correction(
            results, step_fired, t_initial, t_final, time_kernel_bw
        )
        counts = counts.astype(float_dtype) + corr

    reverse_index = network.reverse_reaction_index
    safe_reverse = jnp.maximum(reverse_index, 0)
    reverse_counts = (
        jnp.where(reverse_index >= 0, counts[safe_reverse], 0)
        if network.n_reactions > 0
        else counts
    )

    net = counts - reverse_counts
    if normalize_by_time:
        duration = t_final - t_initial if t_window is not None else _total_time(results)
        out = _safe_divide_by_time(net, duration)
    else:
        out = net
    if t_window is not None:
        out = _check_window_coverage(out, network, results, t_initial, t_final)
    return out


def schnakenberg_epr(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    require_reversible: bool = True,
    use_stored_propensities: bool = False,
    t_window: tuple[typing.Any, typing.Any] | None = None,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
) -> jax.Array:
    r"""Estimate the steady-state Schnakenberg entropy production rate.

    Schnakenberg's decomposition is a state-edge-resolved current-affinity
    contraction. For a stationary trajectory, its empirical pathwise estimator
    is the time-averaged sum of the realized jump affinities,

    ``sigma_dot = (1 / T) sum_i log(a_rho_i(x_i) /
    a_rho_i_bar(x_{i+1}))``.

    This equals the medium entropy production rate trajectory by trajectory and
    converges to the total Schnakenberg entropy production rate at steady state,
    where the mean system-entropy change vanishes.

    Note: State resolution
        It is generally incorrect to multiply a channel-aggregated net firing
        current by a separately time-averaged same-state affinity: propensity
        ratios depend on the state, and that aggregation discards their
        correlation with individual jumps. This function therefore uses the
        post-jump reverse propensity for every realized transition.

    Args:
        network: The reaction network that generated the trajectory.
        results: A single (non-batched) trajectory `SimulationResults`.
        require_reversible: See `entropy_production`.
        use_stored_propensities: See `entropy_production`.
        t_window: Optional ``(t_initial, t_final)`` physical-time window. See
            `entropy_production_rate`.
        time_kernel_bw: Event-time gradient kernel used when ``t_window`` is
            provided. See `entropy_production`.

    Returns:
        The steady-state trajectory estimator of the Schnakenberg entropy
        production rate (scalar, nats per unit time).
    """
    from ._entropy_production import entropy_production_rate

    return entropy_production_rate(
        network,
        results,
        require_reversible=require_reversible,
        use_stored_propensities=use_stored_propensities,
        t_window=t_window,
        time_kernel_bw=time_kernel_bw,
    )
