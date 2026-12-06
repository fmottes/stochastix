"""High-level interface for stochastic simulation algorithm execution."""

from __future__ import annotations

import typing

import equinox as eqx
import jax
import jax.numpy as jnp

from ._simulation_results import SimulationResults
from ._state_utils import pytree_to_state, state_to_pytree
from .solvers import DifferentiableDirect, DifferentiableFirstReaction, SimulationStep

if typing.TYPE_CHECKING:
    from .controllers import AbstractController
    from .reaction import ReactionNetwork
    from .solvers import AbstractStochasticSolver

_DEFAULT_STOCHASTIC_SOLVER = DifferentiableDirect()


def _time_horizon_tol(t0: jax.Array, T: jax.Array) -> jax.Array:
    """Return floating-point tolerance for horizon comparisons near T."""
    finite_T = jnp.isfinite(T)
    safe_T = jnp.where(finite_T, T, t0)
    span = jnp.abs(safe_T - t0)
    eps = jnp.finfo(T.dtype).eps
    scale = jnp.maximum(jnp.abs(safe_T), span)
    tol = jnp.minimum(
        jnp.asarray(16.0, dtype=T.dtype) * eps * scale,
        jnp.asarray(0.01, dtype=T.dtype) * span,
    )
    return jnp.where(finite_T, tol, jnp.asarray(0.0, dtype=T.dtype))


def _clamp_step_to_horizon(
    t: jax.Array,
    x: jax.Array,
    T: float | jax.Array,
    step_result: SimulationStep,
    reaction_null: jax.Array,
    a_zeros: jax.Array,
) -> tuple[jax.Array, jax.Array, SimulationStep]:
    """Reject state updates whose proposed event time exceeds horizon T."""
    new_t_candidate = t + step_result.dt
    would_exceed_T = new_t_candidate > T
    new_t = jnp.where(would_exceed_T, T, new_t_candidate)
    new_dt = jnp.where(would_exceed_T, T - t, step_result.dt)
    new_x = jnp.where(would_exceed_T, x, step_result.x_new)
    new_r = jnp.where(would_exceed_T, reaction_null, step_result.reaction_idx)
    new_a = jnp.where(would_exceed_T, a_zeros, step_result.propensities)

    new_step_result = SimulationStep(
        x_new=new_x,
        dt=new_dt,
        reaction_idx=new_r,
        propensities=new_a,
    )
    return new_t, new_x, new_step_result


def _do_step_logic(
    network: ReactionNetwork,
    solver: AbstractStochasticSolver,
    controller: AbstractController | None,
    T: float | jax.Array,
    t: jax.Array,
    x: jax.Array,
    controller_state: typing.Any,
    solver_state: typing.Any,
    key_step: jax.Array,
    reaction_null: jax.Array,
    a_zeros: jax.Array,
    save_reaction_weights: bool = False,
):
    """Core stepping logic that performs one simulation step for `stochsimsolve`."""
    key_solver, key_controller = jax.random.split(key_step)
    zero_dt = jnp.asarray(0.0, dtype=t.dtype)

    def _stop_step(args):
        _network, _t, x_cur, s_state, _k_solver = args
        step_result = SimulationStep(
            x_new=x_cur,
            dt=zero_dt,
            reaction_idx=reaction_null,
            propensities=a_zeros,
        )
        return step_result, s_state, a_zeros if save_reaction_weights else None

    def _active_step(args):
        net, t_cur, x_cur, s_state, k_solver = args
        a = solver.propensities(net, x_cur, t_cur)
        a0 = jnp.sum(a)

        def _do_step(a_arg):
            if save_reaction_weights:
                return solver._step_with_weights(
                    net, t_cur, x_cur, a_arg, s_state, key=k_solver
                )
            step_result, s_new = solver.step(
                net, t_cur, x_cur, a_arg, s_state, key=k_solver
            )
            return step_result, s_new, None

        def _no_rxn(_a_arg):
            # When a controller is active and t < T, propose dt=inf so scheduled
            # controller events before T can fire; otherwise horizon clamping ends at T.
            no_rxn_dt = (
                jnp.asarray(jnp.inf, dtype=t.dtype)
                if controller is not None
                else zero_dt
            )
            return (
                SimulationStep(
                    x_new=x_cur,
                    dt=no_rxn_dt,
                    reaction_idx=reaction_null,
                    propensities=a_zeros,
                ),
                s_state,
                a_zeros if save_reaction_weights else None,
            )

        return jax.lax.cond(a0 > 0, _do_step, _no_rxn, a)

    # Gate propensity evaluation on t < T so non-vmapped runs skip trailing steps.
    step_args = (network, t, x, solver_state, key_solver)
    step_result, solver_state_new, weights = jax.lax.cond(
        t < T, _active_step, _stop_step, step_args
    )

    if controller is not None:
        step_result, controller_state = jax.lax.cond(
            t < T,
            lambda args: controller.step(*args),
            lambda args: (args[2], args[3]),
            (t, x, step_result, controller_state, key_controller),
        )

    new_t, new_x, new_step_result = _clamp_step_to_horizon(
        t, x, T, step_result, reaction_null, a_zeros
    )
    if weights is not None:
        weights = jnp.where(new_step_result.reaction_idx >= 0, weights, 0.0)

    return new_t, new_x, controller_state, solver_state_new, new_step_result, weights


def _initialize_simulation(
    key: jax.Array,
    network: ReactionNetwork,
    solver: AbstractStochasticSolver,
    controller: AbstractController | None,
    x0: jax.Array | dict[str, float] | typing.Any,
    t0: float | jax.Array,
):
    """Initialize solver and controller states.

    Returns:
        tuple: (key_loop, t0, x_init, a_init, solver_state0, controller_state, reaction_null)
    """
    key_init, key_loop = jax.random.split(key)

    t0 = jnp.asarray(t0, dtype=jnp.result_type(float))

    x_init = pytree_to_state(x0, network.species)

    a_init = solver.propensities(network, x_init, t0)

    solver_state0 = solver.init(network, t0, x_init, a_init, key=key_init)

    controller_state = None
    if controller is not None:
        key_init, key_controller_init = jax.random.split(key_init)
        controller_state = controller.init(
            network, t0, x_init, a_init, key=key_controller_init
        )

    # Define reaction_null matching solver type and shapes
    if solver.is_exact_solver:
        reaction_null = jnp.array(-1).astype(jnp.result_type(int))
    else:
        reaction_null = jnp.zeros_like(a_init)

    return key_loop, t0, x_init, a_init, solver_state0, controller_state, reaction_null


@eqx.filter_jit
def stochsimsolve(
    key: jax.Array,
    network: ReactionNetwork,
    x0: jax.Array | dict[str, float] | typing.Any,
    t0: float = 0.0,
    T: float = 3600.0,
    max_steps: int = int(1e5),
    solver: AbstractStochasticSolver = _DEFAULT_STOCHASTIC_SOLVER,
    controller: AbstractController | None = None,
    save_trajectory: bool = True,
    save_propensities: bool = True,
    checkpoint: bool = False,
    *,
    save_reaction_weights: bool = False,
) -> SimulationResults:
    """Run a stochastic simulation of a reaction network.

    This function performs stochastic simulation of reaction networks. The simulation
    continues until either the specified time limit is reached, no more reactions can
    occur, or the maximum number of updates is exceeded.

    Args:
        key: JAX random number generator key.
        network: The reaction network object containing reactions and their properties.
        x0: Initial state vector (counts). Can be an array, a dictionary mapping
            species names to their initial counts, a named tuple, or an Equinox module.
        t0: Initial time.
        T: Final simulation time in seconds.
        max_steps: Maximum number of simulation steps (needed for jit compilation).
        solver: The stochastic solver to use.
        controller: External state control during simulation.
        save_trajectory: If True, store full trajectory. If False, store only initial
            and final states (shape (2, ...)). Defaults to True.
        save_propensities: If True, store propensities at each step. If False, set
            propensities to None. Defaults to True.
        checkpoint: If True, use `jax.checkpoint` (gradient checkpointing) on the
            simulation step. This reduces memory usage during backpropagation by
            recomputing intermediate states, at the cost of increased computation time.
            This is particularly useful for:
            1. Very long simulations (large `max_steps`), where storing the
               gradient tape for every step would cause OOM.
            2. Simulations with complex kinetics (e.g., neural network propensities),
               where the computational graph per step is large.
            When `save_trajectory=True`, checkpointing is especially efficient as
            recomputation starts from the stored trajectory states. Defaults to False.
        save_reaction_weights: Save straight-through reaction choices for entropy
            gradients. Requires a full trajectory and an exact forward
            `DifferentiableDirect` or `DifferentiableFirstReaction` solver.
            Defaults to False.

    Returns:
        SimulationResults. An object with the following attributes:

            - `x`: State trajectory over time. Shape (n_timepoints, n_species) if
              `save_trajectory=True`, or (2, n_species) if `save_trajectory=False`.
            - `t`: Time points corresponding to state changes. Shape (n_timepoints,)
              if `save_trajectory=True`, or (2,) if `save_trajectory=False`.
            - `propensities`: Reaction propensities at each time step, or None if
              `save_propensities=False`.
            - `reactions`: Index of reactions that occurred at each step.
            - `time_overflow`: True if simulation stopped due to reaching
              max_steps before time T.

    Note: Performance considerations.
        This function is automatically JIT-compiled with `equinox.filter_jit`.
        The `save_trajectory` and `save_propensities` parameters are static (compile-time
        constants) and changing them will trigger re-compilation.
        Both modes support backward differentiation through `jax.lax.scan`. For maximum
        performance without differentiation (early stopping), use `faststochsimsolve`.

    Example: Basic usage
        See [Running Simulations](../user-guide/running-simulations.md) for more details.

        ```python
        network = stochastix.ReactionNetwork(...)
        x0 = jax.numpy.array(...)
        ssa_results = stochastix.stochsimsolve(key, network, x0, T=1000.0)
        ```

    Example: Memory-efficient simulation
        ```python
        # Only save initial and final states, no propensities
        results = stochastix.stochsimsolve(
            key, network, x0, T=1000.0,
            save_trajectory=False, save_propensities=False
        )
        ```
    """
    #########################################################
    # Solver and Controller Initialization
    #########################################################
    key_loop, t0, x_init, a_init, solver_state0, controller_state, reaction_null = (
        _initialize_simulation(key, network, solver, controller, x0, t0)
    )
    if save_reaction_weights and (
        not save_trajectory
        or not solver.is_exact_solver
        or not isinstance(solver, (DifferentiableDirect, DifferentiableFirstReaction))
    ):
        raise ValueError(
            'save_reaction_weights requires a full trajectory and an exact forward '
            'DifferentiableDirect or DifferentiableFirstReaction solver.'
        )
    T_arr = jnp.asarray(T, dtype=t0.dtype)
    a_zeros = jnp.zeros_like(a_init)

    #########################################################
    # Simulation Loop using scan (supports differentiation)
    #########################################################
    # Stepping function for jax.lax.scan
    # Use recursive key splitting for consistency
    def _step(carry, _):
        t, x, controller_state, solver_state, key_current = carry

        # Recursive split for consistent random sequence
        key_step, key_next = jax.random.split(key_current)

        (
            new_t,
            new_x,
            new_controller_state,
            new_solver_state,
            new_step_result,
            weights,
        ) = _do_step_logic(
            network,
            solver,
            controller,
            T_arr,
            t,
            x,
            controller_state,
            solver_state,
            key_step,
            reaction_null,
            a_zeros,
            save_reaction_weights,
        )
        new_carry = (new_t, new_x, new_controller_state, new_solver_state, key_next)

        if not save_trajectory:
            # Return None to avoid allocating history arrays
            return new_carry, None

        if not save_propensities:
            # Create a step result without propensities to save memory
            new_step_result = new_step_result._replace(propensities=None)

        return new_carry, (new_t, new_step_result, weights)

    if checkpoint:
        _step = jax.checkpoint(_step)

    # Include key_loop in the carry and use length parameter
    carry0 = (t0, x_init, controller_state, solver_state0, key_loop)

    final_carry, history = jax.lax.scan(_step, carry0, None, length=max_steps)

    # Extract final state from carry
    t_final, x_final, _controller_state_final, _solver_state_final, _ = final_carry

    # Check overflow using propensities at the actual final state (x_final, t_final),
    # with an ULP-scaled tolerance so FP rounding near T does not trigger false positives.
    a_final = solver.propensities(network, x_final, t_final)
    reached_horizon = t_final >= T_arr - _time_horizon_tol(t0, T_arr)
    time_overflow = jnp.logical_and(~reached_horizon, a_final.sum() > 0)

    if save_trajectory:
        # Mode: Full trajectory
        t_h, step_history, reaction_weights = history
        x_h = step_history.x_new
        a_h = step_history.propensities
        r_h = step_history.reaction_idx

        # Prepend initial state; t_h directly records carried times without cumsum drift
        xs = jnp.vstack([x_init, x_h])
        ts = jnp.hstack([t0, t_h])

        xs = state_to_pytree(x0, network.species, xs)

        results = SimulationResults(
            x=xs,
            t=ts,
            propensities=a_h,  # Already None when save_propensities=False
            reactions=r_h,
            reaction_weights=reaction_weights,
            time_overflow=time_overflow,
            species=network.species,
        )
    else:
        # Mode: Only initial and final states
        xs = jnp.vstack([x_init, x_final])
        ts = jnp.array([t0, t_final])

        if save_propensities:
            a_stack = jnp.vstack([a_init, a_final])
        else:
            a_stack = None

        xs = state_to_pytree(x0, network.species, xs)

        results = SimulationResults(
            x=xs,
            t=ts,
            propensities=a_stack,
            reactions=None,
            time_overflow=time_overflow,
            species=network.species,
        )

    return results


@eqx.filter_jit
def faststochsimsolve(
    key: jax.Array,
    network: ReactionNetwork,
    x0: jax.Array | dict[str, float] | typing.Any,
    t0: float = 0.0,
    T: float = 3600.0,
    max_steps: int = int(1e5),
    solver: AbstractStochasticSolver = _DEFAULT_STOCHASTIC_SOLVER,
    controller: AbstractController | None = None,
    save_propensities: bool = True,
) -> SimulationResults:
    """Fast stochastic simulation using while_loop (stops early, forward differentiation only).

    This function performs stochastic simulation using `jax.lax.while_loop`, which allows
    early termination when the simulation finishes before reaching max_steps. This makes
    it considerably faster than `stochsimsolve` for simulations that finish early, but it does NOT
    support backward differentiation (reverse-mode autodiff). It also does not support saving the trajectory.

    Args:
        key: JAX random number generator key.
        network: The reaction network object containing reactions and their properties.
        x0: Initial state vector (counts). Can be an array, a dictionary mapping
            species names to their initial counts, a named tuple, or an Equinox module.
        t0: Initial time.
        T: Final simulation time in seconds.
        max_steps: Maximum number of simulation steps (safety limit).
        solver: The stochastic solver to use.
        controller: External state control during simulation.
        save_propensities: If True, store initial and final propensities. If False, set
            propensities to None. Defaults to True.

    Returns:
        SimulationResults. An object with the following attributes:

            - `x`: Initial and final states only, shape (2, n_species).
            - `t`: Initial and final times, shape (2,).
            - `propensities`: Initial and final propensities (shape (2, n_reactions)) if
              `save_propensities=True`, or None otherwise.
            - `reactions`: None (not tracked in while_loop mode).
            - `time_overflow`: True if simulation stopped due to reaching max_steps before time T.

    Note: Forward differentiation only.
        This function is automatically JIT-compiled with `equinox.filter_jit`.
        Supports forward differentiation, DOES NOT support backward differentiation.
        Use `stochsimsolve` if you need backward differentiation.

    Note: No trajectory saving.
        This function does not support saving the whole trajectory. Use `stochsimsolve` if you need to save the trajectory.

    Example:
        ```python
        # Fast simulation without backward differentiation
        results = stochastix.faststochsimsolve(key, network, x0, T=1000.0)
        ```
    """
    #########################################################
    # Solver and Controller Initialization
    #########################################################
    key_loop, t0, x_init, a_init, solver_state0, controller_state, reaction_null = (
        _initialize_simulation(key, network, solver, controller, x0, t0)
    )
    T_arr = jnp.asarray(T, dtype=t0.dtype)
    a_zeros = jnp.zeros_like(a_init)

    #########################################################
    # Simulation Loop using while_loop (stops early)
    #########################################################
    def _cond(carry):
        t, _x, a, _controller_state, _solver_state, step_count, _key_current = carry
        if controller is not None:
            return jnp.logical_and(t < T_arr, step_count < max_steps)
        a0 = jnp.sum(a)
        return jnp.logical_and(
            jnp.logical_and(t < T_arr, a0 > 0), step_count < max_steps
        )

    def _body(carry):
        t, x, a, controller_state, solver_state, step_count, key_current = carry
        key_step, key_next = jax.random.split(key_current)
        key_solver, key_controller = jax.random.split(key_step)

        if controller is not None:
            a0 = jnp.sum(a)
            step_result, new_solver_state = jax.lax.cond(
                a0 > 0,
                lambda a_arg: solver.step(
                    network, t, x, a_arg, solver_state, key=key_solver
                ),
                lambda _a_arg: (
                    SimulationStep(
                        x_new=x,
                        dt=jnp.asarray(jnp.inf, dtype=t.dtype),
                        reaction_idx=reaction_null,
                        propensities=a_zeros,
                    ),
                    solver_state,
                ),
                a,
            )
            step_result, new_controller_state = controller.step(
                t, x, step_result, controller_state, key_controller
            )
        else:
            step_result, new_solver_state = solver.step(
                network, t, x, a, solver_state, key=key_solver
            )
            new_controller_state = controller_state

        new_t, new_x, _ = _clamp_step_to_horizon(
            t, x, T_arr, step_result, reaction_null, a_zeros
        )
        new_a = solver.propensities(network, new_x, new_t)

        return (
            new_t,
            new_x,
            new_a,
            new_controller_state,
            new_solver_state,
            step_count + 1,
            key_next,
        )

    carry0 = (t0, x_init, a_init, controller_state, solver_state0, 0, key_loop)
    final_carry = jax.lax.while_loop(_cond, _body, carry0)
    (
        t_final,
        x_final,
        a_final,
        _controller_state_final,
        _solver_state_final,
        step_count_final,
        _,
    ) = final_carry

    # Stack initial and final states
    xs = jnp.vstack([x_init, x_final])
    ts = jnp.array([t0, t_final])

    # Reuse carried a_final for both saved propensities and overflow check
    if save_propensities:
        a_stack = jnp.vstack([a_init, a_final])
    else:
        a_stack = None

    reached_horizon = t_final >= T_arr - _time_horizon_tol(t0, T_arr)
    time_overflow = jnp.logical_and(
        ~reached_horizon,
        jnp.logical_and(a_final.sum() > 0, step_count_final >= max_steps),
    )

    xs = state_to_pytree(x0, network.species, xs)

    results = SimulationResults(
        x=xs,
        t=ts,
        propensities=a_stack,
        reactions=None,
        time_overflow=time_overflow,
        species=network.species,
    )

    return results
