"""Timer-based controller for species count manipulation at predefined time points."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..solvers import SimulationStep
from ._base import AbstractController


class Timer(AbstractController):
    """A controller that activates at specific time points.

    This controller allows for direct manipulation of species counts at predefined
    time points during a simulation. When a trigger time is reached, the controller
    updates the counts of the specified species to predefined values without
    applying the cancelled chemical reaction.

    Attributes:
        controlled_species: The species whose counts will be manipulated.
        time_triggers: Sorted 1D array of time points at which the controller activates.
        species_at_triggers: 2D array of shape `(n_triggers, n_controlled_species)`
            with the new counts for the controlled species at each trigger time.

    Methods:
        init: Initialize the controller's state for the simulation.
        step: Execute a step of the Timer controller.
    """

    controlled_species: tuple[str, ...] = eqx.field(static=True)
    time_triggers: jax.Array
    species_at_triggers: jax.Array

    def __init__(
        self,
        controlled_species: str | list[str] | tuple[str, ...],
        time_triggers: jax.Array | list[float] | tuple[float, ...],
        species_at_triggers: jax.Array | list | tuple,
    ):
        """Initialize the Timer controller.

        Args:
            controlled_species: The name of the species or a list/tuple of
                species names to be controlled.
            time_triggers: A 1D sequence or JAX array of time points at which
                the controller should activate. Unsorted triggers are sorted
                automatically.
            species_at_triggers: A 2D array of shape `(n_triggers, n_species)`
                where each row corresponds to a time trigger and contains the new
                counts for the controlled species. For a single controlled species,
                a 1D array of shape `(n_triggers,)` is also accepted.

        Raises:
            TypeError: If `controlled_species` is not a string, list, or tuple.
            ValueError: If trigger and state array shapes are invalid or mismatched.
        """
        if isinstance(controlled_species, str):
            _controlled_species = (controlled_species,)
        elif isinstance(controlled_species, list):
            _controlled_species = tuple(controlled_species)
        elif isinstance(controlled_species, tuple):
            _controlled_species = controlled_species
        else:
            raise TypeError(
                '`controlled_species` must be a string, a list or a tuple of strings of species names'
            )

        dtype = jnp.result_type(float)
        triggers_arr = jnp.asarray(time_triggers, dtype=dtype)
        if triggers_arr.ndim != 1:
            raise ValueError('`time_triggers` must be a 1D sequence or array.')

        species_arr = jnp.asarray(species_at_triggers, dtype=dtype)
        if species_arr.ndim == 1 and len(_controlled_species) == 1:
            species_arr = species_arr[:, None]
        elif species_arr.ndim != 2:
            if triggers_arr.shape[0] == 0 and species_arr.size == 0:
                species_arr = jnp.zeros((0, len(_controlled_species)), dtype=dtype)
            else:
                raise ValueError(
                    '`species_at_triggers` must be a 2D array of shape '
                    '(n_triggers, n_controlled_species).'
                )

        if triggers_arr.shape[0] != species_arr.shape[0]:
            raise ValueError('The number of triggers and states must be the same')

        if species_arr.shape[1] != len(_controlled_species):
            raise ValueError(
                'The number of controlled species and provided updates must be the same'
            )

        if triggers_arr.shape[0] > 1:
            order = jnp.argsort(triggers_arr)
            triggers_arr = triggers_arr[order]
            species_arr = species_arr[order]

        self.controlled_species = _controlled_species
        self.time_triggers = triggers_arr
        self.species_at_triggers = species_arr

    def init(self, network, t, x, a, *, key=None):
        """Initialize the controller's state for the simulation.

        Args:
            network: The reaction network model.
            t: The initial time of the simulation.
            x: The initial species counts.
            a: The initial propensities.
            key: A JAX random key (not used by this controller).

        Returns:
            A tuple representing the initial state of the controller, containing:
                - The index of the next time trigger.
                - The time of the next trigger (or `inf` if none remain).
                - An array of indices for the controlled species.
        """
        n_triggers = self.time_triggers.shape[0]
        species_idx = jnp.array(
            [network.species.index(species) for species in self.controlled_species],
            dtype=jnp.int32,
        )
        t_dtype = jnp.result_type(t, self.time_triggers.dtype)
        inf_time = jnp.asarray(jnp.inf, dtype=t_dtype)

        if n_triggers == 0:
            trigger_idx = jnp.int32(0)
            next_trigger_time = inf_time
        else:
            # Skip triggers strictly before initial simulation time t
            trigger_idx = jnp.searchsorted(
                self.time_triggers, jnp.asarray(t, dtype=t_dtype), side='left'
            ).astype(jnp.int32)
            has_next = trigger_idx < n_triggers
            safe_idx = jnp.minimum(trigger_idx, n_triggers - 1)
            next_trigger_time = jnp.where(
                has_next,
                self.time_triggers[safe_idx].astype(t_dtype),
                inf_time,
            )

        return trigger_idx, next_trigger_time, species_idx

    def step(self, t, x, step_result, controller_state, key):
        """Execute a step of the Timer controller.

        This method checks if the proposed simulation step crosses the next
        trigger point. If so, it cancels the proposed reaction, updates the
        pre-step state `x` for the controlled species to the scheduled values,
        and advances to the next trigger time. Otherwise, it returns the
        proposed simulation step unchanged.

        Args:
            t: The current simulation time (before the proposed step).
            x: The current species counts (before the proposed step).
            step_result: A `SimulationStep` object proposed by the solver.
            controller_state: The current state of the controller.
            key: A JAX random key (not used by this controller).

        Returns:
            A tuple containing the (potentially modified) `SimulationStep` and
            the updated controller state.
        """
        n_triggers = self.time_triggers.shape[0]
        if n_triggers == 0:
            return step_result, controller_state

        def _triggered(x_cur, step_res, c_state):
            a = step_res.propensities
            trigger_idx, next_trigger_time, species_idx = c_state

            safe_cur_idx = jnp.minimum(trigger_idx, n_triggers - 1)
            new_species = self.species_at_triggers[safe_cur_idx].astype(x_cur.dtype)

            x_new = x_cur.at[species_idx].set(new_species)
            dt = (next_trigger_time - t).astype(step_res.dt.dtype)
            a_new = jnp.zeros_like(a)
            if step_res.reaction_idx.ndim == 0:
                r_new = jnp.asarray(-2, dtype=step_res.reaction_idx.dtype)
            else:
                r_new = jnp.zeros_like(step_res.reaction_idx)

            new_trigger_idx = trigger_idx + jnp.int32(1)
            has_next = new_trigger_idx < n_triggers
            safe_next_idx = jnp.minimum(new_trigger_idx, n_triggers - 1)
            new_next_trigger_time = jnp.where(
                has_next,
                self.time_triggers[safe_next_idx].astype(next_trigger_time.dtype),
                jnp.asarray(jnp.inf, dtype=next_trigger_time.dtype),
            )
            new_state = (new_trigger_idx, new_next_trigger_time, species_idx)

            new_step_result = SimulationStep(
                x_new=x_new,
                dt=dt,
                reaction_idx=r_new,
                propensities=a_new,
            )
            return new_step_result, new_state

        def _not_triggered(_x_cur, step_res, c_state):
            return step_res, c_state

        trigger_idx, next_trigger_time, _ = controller_state
        triggered = (trigger_idx < n_triggers) & (
            t + step_result.dt >= next_trigger_time
        )

        return jax.lax.cond(
            triggered,
            _triggered,
            _not_triggered,
            x,
            step_result,
            controller_state,
        )
