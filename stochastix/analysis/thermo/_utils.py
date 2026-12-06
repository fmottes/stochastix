"""Shared internals for stochastic-thermodynamics observables."""

from __future__ import annotations

import typing
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..._simulation_results import (
    _time_kernel_corrections,
    _time_kernel_parameters,
)
from ..._state_utils import pytree_to_state
from ...kinetics._massaction import (
    _mass_action_propensity_low_order2_unchecked,
    mass_action_propensity,
)
from .._utils import normalize_time_scalar

if typing.TYPE_CHECKING:
    from ..._simulation_results import SimulationResults
    from ...reaction import ReactionNetwork


def _require_reaction_indices(results: SimulationResults) -> None:
    """Raise if the per-step exact fired-reaction record is missing or invalid.

    Pathwise thermodynamic observables need to know which single reaction fired
    at each step. That record is only available from a single (non-batched)
    exact-solver trajectory saved with ``save_trajectory=True``.
    """
    if results.reactions is None:
        raise ValueError(
            'This observable needs the per-step fired-reaction record, but '
            '`results.reactions` is None. Produce the trajectory with '
            '`stochsimsolve(..., save_trajectory=True)` using an exact solver '
            '(e.g. `DirectMethod` or `DifferentiableDirect`).'
        )
    if results.reactions.ndim != 1 or not jnp.issubdtype(
        results.reactions.dtype, jnp.integer
    ):
        raise ValueError(
            'This observable requires a single (non-batched) trajectory with '
            '1D integer reaction indices from an exact solver '
            '(`save_trajectory=True`). For batched results, wrap the call in '
            '`eqx.filter_vmap`.'
        )


def _warn_if_ambiguous_reverse_pairing(network: ReactionNetwork) -> None:
    """Warn if paired reactions have duplicate stoichiometric signatures."""
    n_reactions = network.n_reactions
    r_mat = np.asarray(network.reactant_matrix)
    p_mat = np.asarray(network.product_matrix)
    counts: dict[tuple, int] = {}
    sigs: list[tuple] = []
    for i in range(n_reactions):
        sig = (tuple(r_mat[:, i].tolist()), tuple(p_mat[:, i].tolist()))
        sigs.append(sig)
        counts[sig] = counts.get(sig, 0) + 1

    for i, rev_j in enumerate(network._reverse_reaction_index):
        if rev_j >= 0 and (counts[sigs[i]] > 1 or counts[sigs[rev_j]] > 1):
            warnings.warn(
                'The network contains multiple reactions with identical '
                '(reactants, products) stoichiometry that participate in '
                'reverse-channel pairing. Automatic pairing matches duplicate '
                'signatures greedily in index order, which may cross-pair '
                'distinct parallel pathways.',
                UserWarning,
                stacklevel=3,
            )
            return


def _validate_reversible(network: ReactionNetwork, require_reversible: bool) -> None:
    """Raise if `require_reversible` and some reaction has no reverse channel.

    A structural reverse channel is necessary, but not sufficient, for finite
    entropy production and affinities; its propensity must also be positive on
    every traversed reverse edge.
    """
    if require_reversible and not network.has_reverse_channels:
        missing = network._reactions_missing_reverse()
        raise ValueError(
            'Entropy production requires every reaction to have a reverse '
            'channel, but the following reactions have none: '
            f'{missing}. Add the missing reverse reactions, or pass '
            '`require_reversible=False` to let those steps contribute `+inf`.'
        )
    _warn_if_ambiguous_reverse_pairing(network)


def _validate_results_for_network(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    check_propensities: bool = False,
) -> None:
    """Validate that per-step trajectory arrays match `network.n_reactions`."""
    n_steps = results.reactions.shape[0]
    expected_shape = (n_steps, network.n_reactions)
    if results.reaction_weights is not None and (
        results.reaction_weights.shape != expected_shape
    ):
        raise ValueError(
            f'`results.reaction_weights` has shape {results.reaction_weights.shape}, '
            f'expected {expected_shape} to match `network.n_reactions={network.n_reactions}`.'
        )
    if (
        check_propensities
        and results.propensities is not None
        and (results.propensities.shape != expected_shape)
    ):
        raise ValueError(
            f'`results.propensities` has shape {results.propensities.shape}, '
            f'expected {expected_shape} to match `network.n_reactions={network.n_reactions}`.'
        )


def _select_rate(rates: jax.Array, channels: jax.Array) -> jax.Array:
    """Select per-row rate entries by channel index, returning 0 for negative indices."""
    safe = jnp.maximum(channels, 0)
    selected = jnp.take_along_axis(rates, safe[..., None], axis=-1)[..., 0]
    return jnp.where(channels >= 0, selected, jnp.zeros_like(selected))


def _propensity_trajectory(
    network: ReactionNetwork,
    results: SimulationResults,
    *,
    use_stored_propensities: bool = False,
) -> jax.Array:
    """Return the propensity vector at every state of a trajectory.

    Produces ``a(x[k], t[k])`` for all states ``k = 0 .. N`` (shape
    ``(N + 1, n_reactions)``).

    Args:
        network: The reaction network.
        results: A single (non-batched) trajectory `SimulationResults`.
        use_stored_propensities: If ``True``, reuse `results.propensities`
            (``a(x[0 .. N-1])``) and recompute only the terminal state
            ``a(x[n_valid], t[n_valid])``; requires ``save_propensities=True``
            and a trajectory generated by the same `network` without
            mid-trajectory controller interventions. If ``False`` (default),
            recompute the propensities at every state.

    Returns:
        The propensity trajectory, shape ``(N + 1, n_reactions)``.
    """
    x = pytree_to_state(results.x, network.species)
    t = results.t

    if use_stored_propensities:
        if results.propensities is None:
            raise ValueError(
                '`use_stored_propensities=True` requires results produced with '
                '`save_propensities=True`, but `results.propensities` is None.'
            )
        _validate_results_for_network(network, results, check_propensities=True)
        # Stored propensities cover pre-jump states x[0 .. n_valid-1], are zero
        # on padded/censored/controller steps, and omit the terminal state x[N].
        # Recompute the single state at index `n_valid` (both the post-jump
        # state of the last valid jump and the left endpoint of the censored
        # terminal dwell).
        n_valid = jnp.sum(results.reactions >= 0)
        terminal = network.propensity_fn(x[n_valid], t[n_valid])
        a_all = jnp.concatenate([results.propensities, terminal[None, :]], axis=0)
        a_all = a_all.at[n_valid].set(terminal)
        return eqx.error_if(
            a_all,
            jnp.any(results.reactions < -1),
            '`use_stored_propensities=True` does not support trajectories with '
            'controller interventions (reaction_idx < -1); pass '
            '`use_stored_propensities=False`.',
        )

    return eqx.filter_vmap(network.propensity_fn)(x, t)


def _mass_action_selected_propensities(
    network: ReactionNetwork,
    x: jax.Array,
    channels: jax.Array,
) -> jax.Array:
    """Evaluate a single mass-action channel per step in O(N) time and memory."""
    if network.n_reactions == 0:
        return jnp.zeros(x.shape[0], dtype=jnp.result_type(x, float))

    rate_constants = jnp.array(
        [r.kinetics.transform(r.kinetics.k) for r in network.reactions]
    )
    dtype = jnp.result_type(x, rate_constants, float)
    x_f = jnp.asarray(x, dtype=dtype)
    rates = rate_constants.astype(dtype)
    safe = jnp.maximum(channels, 0)

    if network._massaction_elementary_order2:
        # Sparse O(N) path independent of both n_reactions and n_species.
        r1_idx = jnp.asarray(network._ma_r1_idx)
        r2_idx = jnp.asarray(network._ma_r2_idx)
        kind = jnp.asarray(network._ma_kind)[safe]
        order = jnp.asarray(network._ma_order, dtype=dtype)

        rows = jnp.arange(x_f.shape[0])
        x1 = x_f[rows, r1_idx[safe]]
        x2 = x_f[rows, r2_idx[safe]]
        c1 = jnp.where(x1 >= 1.0, x1, 0.0)
        c2 = jnp.where(x2 >= 1.0, x2, 0.0)
        h2 = jnp.where(x1 >= 2.0, 0.5 * x1 * (x1 - 1.0), 0.0)
        comb = jnp.where(
            kind == 0,
            1.0,
            jnp.where(kind == 1, c1, jnp.where(kind == 2, h2, c1 * c2)),
        )
        if not eqx.is_array(network.volume) and network.volume == 1.0:
            k_corrected = rates
        else:
            k_corrected = rates * jnp.power(
                jnp.asarray(network.volume, dtype=dtype), 1.0 - order
            )
        selected = k_corrected[safe] * comb
    elif network._massaction_fast_low_order2:
        # Reactant coefficients are statically verified to be in {0, 1, 2}.
        reactants_t = jnp.asarray(network.reactant_matrix, dtype=dtype).T
        orders = jnp.sum(reactants_t, axis=1)
        if not eqx.is_array(network.volume) and network.volume == 1.0:
            k_corrected = rates
        else:
            k_corrected = rates * jnp.power(
                jnp.asarray(network.volume, dtype=dtype), 1.0 - orders
            )
        r_sel = reactants_t[safe]
        term_1 = jnp.where(x_f >= 1.0, x_f, 0.0)
        term_2 = jnp.where(x_f >= 2.0, 0.5 * x_f * (x_f - 1.0), 0.0)
        terms = jnp.where(
            r_sel == 0.0,
            1.0,
            jnp.where(r_sel == 1.0, term_1, term_2),
        )
        selected = k_corrected[safe] * jnp.prod(terms, axis=1)
    else:
        reactants = jnp.asarray(network.reactant_matrix, dtype=dtype)
        selected = eqx.filter_vmap(mass_action_propensity, in_axes=(0, 0, 1, None))(
            rates[safe], x_f, reactants[:, safe], network.volume
        )

    return jnp.where(channels >= 0, selected, jnp.zeros_like(selected))


def _reverse_propensities_at_successors(
    network: ReactionNetwork,
    x_pre: jax.Array,
    t_pre: jax.Array,
    enabled: jax.Array,
) -> jax.Array:
    """Evaluate each channel's reverse propensity at its own successor state.

    Computes ``a_{rho_bar}(x_pre[i] + nu_rho, t_pre[i])`` for every step ``i``
    and reaction ``rho`` in ``O(N * R)`` time and memory. Disabled channels are
    evaluated at ``x_pre[i]`` to keep arbitrary user kinetics away from invalid
    negative-count successor states, and channels without a reverse return ``0``.

    Args:
        network: The reaction network.
        x_pre: Pre-jump state trajectory, shape ``(N, n_species)``.
        t_pre: Pre-jump timestamps, shape ``(N,)``.
        enabled: Boolean mask of enabled channels, shape ``(N, n_reactions)``.

    Returns:
        Reverse propensities evaluated at candidate successor states, shape
        ``(N, n_reactions)``.
    """
    n_steps = x_pre.shape[0]
    n_reactions = network.n_reactions
    if n_reactions == 0:
        return jnp.zeros((n_steps, 0), dtype=jnp.result_type(x_pre, float))

    reverse_index = network.reverse_reaction_index
    has_reverse = reverse_index >= 0

    if network._all_mass_action:
        safe_reverse = jnp.maximum(reverse_index, 0)
        rate_constants = jnp.array(
            [r.kinetics.transform(r.kinetics.k) for r in network.reactions]
        )
        dtype = jnp.result_type(x_pre, rate_constants, float)
        x_f = jnp.asarray(x_pre, dtype=dtype)
        reverse_rates = rate_constants[safe_reverse].astype(dtype)

        if network._massaction_elementary_order2:
            # Sparse O(N * R) path: each elementary reverse channel depends on
            # at most two species (r1, r2), avoiding (N, R, S) successor tensors.
            r1_arr = np.asarray(network._ma_r1_idx)
            r2_arr = np.asarray(network._ma_r2_idx)
            kind_arr = np.asarray(network._ma_kind)
            order_arr = np.asarray(network._ma_order)
            stoich_arr = np.asarray(network.stoichiometry_matrix)
            safe_rev_np = np.maximum(np.asarray(network._reverse_reaction_index), 0)
            rxn_arange = np.arange(n_reactions)

            rev_r1_np = r1_arr[safe_rev_np]
            rev_r2_np = r2_arr[safe_rev_np]
            d1 = jnp.asarray(stoich_arr[rev_r1_np, rxn_arange], dtype=dtype)
            d2 = jnp.asarray(stoich_arr[rev_r2_np, rxn_arange], dtype=dtype)
            rev_r1 = jnp.asarray(rev_r1_np)
            rev_r2 = jnp.asarray(rev_r2_np)
            rev_kind = jnp.asarray(kind_arr[safe_rev_np])
            rev_order = jnp.asarray(order_arr[safe_rev_np], dtype=dtype)

            step_mask = enabled & has_reverse[None, :]
            x1 = x_f[:, rev_r1] + jnp.where(step_mask, d1[None, :], 0.0)
            x2 = x_f[:, rev_r2] + jnp.where(step_mask, d2[None, :], 0.0)
            c1 = jnp.where(x1 >= 1.0, x1, 0.0)
            c2 = jnp.where(x2 >= 1.0, x2, 0.0)
            h2 = jnp.where(x1 >= 2.0, 0.5 * x1 * (x1 - 1.0), 0.0)
            comb = jnp.where(
                rev_kind[None, :] == 0,
                1.0,
                jnp.where(
                    rev_kind[None, :] == 1,
                    c1,
                    jnp.where(rev_kind[None, :] == 2, h2, c1 * c2),
                ),
            )
            if not eqx.is_array(network.volume) and network.volume == 1.0:
                rev_k_corr = reverse_rates
            else:
                rev_k_corr = reverse_rates * jnp.power(
                    jnp.asarray(network.volume, dtype=dtype), 1.0 - rev_order
                )
            rates = rev_k_corr[None, :] * comb
            return jnp.where(has_reverse[None, :], rates, jnp.zeros_like(rates))

        changes = jnp.asarray(network.stoichiometry_matrix, dtype=dtype).T
        reverse_reactants = jnp.asarray(network.reactant_matrix, dtype=dtype)[
            :, safe_reverse
        ]
        propensity_kernel = (
            _mass_action_propensity_low_order2_unchecked
            if network._massaction_fast_low_order2
            else mass_action_propensity
        )

        per_channel = eqx.filter_vmap(propensity_kernel, in_axes=(0, 0, 1, None))

        def _step_reverse(state: jax.Array, enabled_step: jax.Array) -> jax.Array:
            step_mask = enabled_step & has_reverse
            safe_successors = jnp.where(
                step_mask[:, None], state[None, :] + changes, state[None, :]
            )
            rates = per_channel(
                reverse_rates, safe_successors, reverse_reactants, network.volume
            )
            return jnp.where(has_reverse, rates, jnp.zeros_like(rates))

        return eqx.filter_vmap(_step_reverse)(x_f, enabled)

    # Heterogeneous kinetics: evaluate only the single reverse channel per rho.
    dtype = jnp.result_type(x_pre, float)
    x_f = jnp.asarray(x_pre, dtype=dtype)
    changes = jnp.asarray(network.stoichiometry_matrix, dtype=dtype).T
    reactants = jnp.asarray(network.reactant_matrix, dtype=dtype)
    reverse_cols = []
    for rho, reverse_rho in enumerate(network._reverse_reaction_index):
        if reverse_rho < 0:
            reverse_cols.append(jnp.zeros(n_steps, dtype=dtype))
        else:
            en_rho = enabled[:, rho]
            safe_successor = jnp.where(en_rho[:, None], x_f + changes[rho], x_f)
            reverse_reaction = network.reactions[reverse_rho]
            reverse_reactants = reactants[:, reverse_rho]

            def _reverse_propensity(
                state,
                t_val,
                reaction=reverse_reaction,
                reactant_counts=reverse_reactants,
            ):
                return jnp.asarray(
                    reaction.kinetics.propensity_fn(
                        state, reactant_counts, t_val, volume=network.volume
                    ),
                    dtype=dtype,
                )

            reverse_cols.append(
                eqx.filter_vmap(_reverse_propensity)(safe_successor, t_pre)
            )

    return jnp.stack(reverse_cols, axis=1)


def _validate_time_kernel_bw_option(
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'],
) -> None:
    """Validate the static type/shape of `time_kernel_bw` even if unused."""
    if isinstance(time_kernel_bw, str):
        if time_kernel_bw != 'adaptive':
            raise ValueError("time_kernel_bw must be non-negative or 'adaptive'.")
    else:
        bw = jnp.asarray(time_kernel_bw)
        if bw.ndim != 0:
            raise ValueError('time_kernel_bw must be a scalar.')


def _normalize_time_window(
    t_window: tuple[typing.Any, typing.Any],
    *,
    arg_names: tuple[str, str] = ('t_window[0]', 't_window[1]'),
) -> tuple[jax.Array, jax.Array]:
    """Validate and normalize a ``(t_initial, t_final)`` observation window."""
    if not isinstance(t_window, (tuple, list)) or len(t_window) != 2:
        raise ValueError(
            't_window must be a (t_initial, t_final) pair of scalar times.'
        )
    t_initial = normalize_time_scalar(t_window[0], arg_name=arg_names[0])
    t_final = normalize_time_scalar(t_window[1], arg_name=arg_names[1])
    t_initial = eqx.error_if(
        t_initial,
        ~jnp.isfinite(t_initial),
        't_initial must be finite.',
    )
    t_final = eqx.error_if(
        t_final,
        ~jnp.isfinite(t_final) | (t_final < t_initial),
        't_final must be finite and greater than or equal to t_initial.',
    )
    return t_initial, t_final


def _check_window_coverage(
    value: jax.Array,
    network: ReactionNetwork,
    results: SimulationResults,
    t_initial: jax.Array,
    t_final: jax.Array,
) -> jax.Array:
    """Attach a runtime guard requiring the trajectory to cover the window.

    Rejects windows starting before ``results.t[0]`` and windows ending past
    ``results.t[-1]`` unless the trajectory terminated in an absorbing state.
    """
    t_end = results.t[-1]
    overflow = (
        jnp.asarray(results.time_overflow, dtype=bool)
        if results.time_overflow is not None
        else jnp.asarray(False)
    )
    after_end = t_final > t_end
    active = jax.lax.cond(
        after_end & ~overflow,
        lambda _: (
            jnp.sum(
                network.propensity_fn(
                    pytree_to_state(results.x, network.species)[-1], t_end
                )
            )
            > 0
        ),
        lambda _: jnp.asarray(False),
        None,
    )
    uncovered = (t_initial < results.t[0]) | (after_end & (overflow | active))
    return eqx.error_if(
        value,
        uncovered,
        'Observation window is not covered by the simulated trajectory '
        '(increase `T` or `max_steps`, or check `results.t[0]`).',
    )


def _window_time_kernel_correction(
    results: SimulationResults,
    increments: jax.Array,
    t_initial: jax.Array,
    t_final: jax.Array,
    time_kernel_bw: float | jax.Array | typing.Literal['adaptive'],
) -> jax.Array:
    """Return zero-primal event-time gradient correction for a windowed jump sum.

    Smooths the indicator ``1[t_initial < t_i <= t_final]`` in the backward pass
    using the same logistic time kernel as `SimulationResults.interpolate`.
    When ``t_initial <= results.t[0]``, no event can cross the lower boundary
    and only the upper boundary ``t_final`` contributes.
    """
    if not eqx.is_array(time_kernel_bw) and time_kernel_bw == 0:
        return jnp.zeros(increments.shape[1:], dtype=increments.dtype)

    times, valid, scale = _time_kernel_parameters(results, time_kernel_bw)
    mask = valid.reshape((valid.size,) + (1,) * (increments.ndim - 1))
    finite = jnp.isfinite(increments)
    dx = jnp.where(mask & finite, jax.lax.stop_gradient(increments), 0.0)

    obs_dtype = jnp.result_type(t_initial, t_final, results.t, float)
    observations = jnp.stack([t_initial, t_final]).astype(obs_dtype)
    corrs = _time_kernel_corrections(
        times,
        valid,
        scale,
        dx,
        observations,
        isinstance(time_kernel_bw, str),
    )

    t0 = results.t[0]
    corr_initial = jnp.where(t_initial > t0, corrs[0], 0.0)
    corr_final = jnp.where(t_final > t0, corrs[1], 0.0)
    corr = (corr_final - corr_initial).astype(increments.dtype)

    if not isinstance(time_kernel_bw, str):
        bw_arr = jnp.asarray(time_kernel_bw)
        corr = eqx.error_if(
            corr,
            ~jnp.isfinite(bw_arr) | (bw_arr < 0),
            'time_kernel_bw must be finite and non-negative.',
        )
    return corr


def _total_time(results: SimulationResults) -> jax.Array:
    """Return the observation duration represented by a trajectory.

    For an uncleaned trajectory that reaches the requested terminal time ``T``,
    ``results.t[-1]`` equals the constant ``T`` (so its gradient is zero). For
    a ``max_steps``-limited trajectory, ``results.t[-1] - results.t[0]``
    retains its waiting-time derivative so rate observables remain sensitive to
    uniform timescale rescalings.
    """
    return results.t[-1] - results.t[0]


def _safe_divide_by_time(numerator: jax.Array, total_time: jax.Array) -> jax.Array:
    """Divide an integrated observable by observation duration without 0/0 NaNs.

    When ``total_time <= 0`` (e.g. a trajectory initialized in an absorbing
    state where ``a0 == 0``), zero numerators yield ``0.0`` with zero gradient
    while non-zero numerators yield signed infinity.
    """
    positive = total_time > 0
    safe_time = jnp.where(positive, total_time, jnp.ones_like(total_time))
    ratio = numerator / safe_time
    zero_time_val = jnp.where(
        numerator == 0,
        jnp.zeros_like(ratio),
        jnp.sign(numerator) * jnp.inf,
    )
    return jnp.where(positive, ratio, zero_time_val)
