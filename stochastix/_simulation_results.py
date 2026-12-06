"""Data structures for storing and managing simulation results."""

from __future__ import annotations

import functools
import typing
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

_TIME_KERNEL_BATCH_SIZE = 32
_TIME_KERNEL_HISTORY_ERROR = (
    'Time kernels require a full saved trajectory (save_trajectory=True). '
    'Pass time_kernel_bw=0 to use forward-fill without a time kernel.'
)


def _time_kernel_parameters(results, bandwidth):
    """Validate a trajectory and prepare masked event times and kernel scales."""
    if results.reactions is None:
        raise ValueError(_TIME_KERNEL_HISTORY_ERROR)

    # t includes the initial state; propensities belong to intervals ending at t[1:].
    times = results.t[1:]
    valid = jnp.isfinite(times) & jnp.isfinite(results.t[:-1])
    if results.reactions.ndim == 1:
        valid = valid & (results.reactions >= 0)
    else:
        valid = valid & (times > results.t[:-1])

    if isinstance(bandwidth, str):
        if bandwidth != 'adaptive':
            raise ValueError("time_kernel_bw must be non-negative or 'adaptive'.")
        if results.propensities is None:
            raise ValueError(
                "time_kernel_bw='adaptive' requires saved per-step propensities "
                '(save_propensities=True). Pass time_kernel_bw=0 to disable '
                'the time kernel, or a positive fixed width to use it without propensities.'
            )
        if results.propensities.shape[:-1] != times.shape:
            raise ValueError(
                'Adaptive time kernels require one propensity vector per event interval.'
            )
        rate = jax.lax.stop_gradient(results.propensities.sum(axis=-1))
        valid = valid & jnp.isfinite(rate) & (rate > 0)
        # Evaluate u/h as u*a0 without forming an extreme reciprocal width.
        scale = jnp.where(valid, rate, 0.0)
    else:
        bandwidth = jnp.asarray(bandwidth)
        if bandwidth.ndim != 0:
            raise ValueError('time_kernel_bw must be a scalar.')
        bandwidth = eqx.error_if(
            bandwidth,
            ~jnp.isfinite(bandwidth) | (bandwidth < 0),
            'time_kernel_bw must be finite and non-negative.',
        )
        bandwidth = jax.lax.stop_gradient(bandwidth)
        valid = valid & (bandwidth > 0)
        scale = jnp.where(bandwidth > 0, bandwidth, 1.0)

    return jnp.where(valid, times, 0.0), valid, scale


def _zero_correction_tree(
    times: jax.Array,
    valid: jax.Array,
    scale: jax.Array,
    increments: typing.Any,
    observations: jax.Array,
):
    """Build exact-zero corrections anchored to all primal inputs for vmap+jit+JVP."""
    out_dtype_base = jnp.result_type(times, observations, scale)
    zero = jnp.asarray(0.0, dtype=out_dtype_base)
    # Depend on times, scale, observations, and increments via masked finite zeros
    # so vmap over any input gives primal_out and tangent_out matching batch axes
    # when wrapped in jit.
    safe_times = jnp.where(valid, times, 0.0)
    safe_obs = jnp.where(jnp.isfinite(observations), observations, 0.0)
    safe_scale = jnp.where(jnp.isfinite(scale), scale, 0.0)
    zero_anchor = (
        jnp.sum(safe_times).astype(out_dtype_base)
        + jnp.sum(safe_obs).astype(out_dtype_base)
        + jnp.sum(safe_scale).astype(out_dtype_base)
    ) * zero

    def _zero_leaf(dx):
        if dx is None:
            return None
        dtype = jnp.result_type(dx.dtype, out_dtype_base)
        safe_dx = jnp.where(jnp.isfinite(dx), dx, 0.0)
        leaf_zero = zero_anchor.astype(dtype) + jnp.sum(safe_dx).astype(
            dtype
        ) * jnp.asarray(0.0, dtype=dtype)
        return jnp.broadcast_to(
            leaf_zero,
            (observations.shape[0],) + dx.shape[1:],
        )

    return jtu.tree_map(_zero_leaf, increments, is_leaf=lambda leaf: leaf is None)


@functools.partial(jax.custom_jvp, nondiff_argnums=(5,))
def _time_kernel_corrections_impl(
    times: jax.Array,
    valid: jax.Array,
    scale: jax.Array,
    increments: typing.Any,
    observations: jax.Array,
    adaptive: bool,
):
    """Return zero forward; inject time-kernel tangent/cotangent in AD."""
    return _zero_correction_tree(times, valid, scale, increments, observations)


@_time_kernel_corrections_impl.defjvp
def _time_kernel_corrections_jvp(adaptive: bool, primals, tangents):
    times, valid, scale, increments, observations = primals
    d_times, _d_valid, _d_scale, _d_increments, d_observations = tangents

    primal_out = _zero_correction_tree(times, valid, scale, increments, observations)

    def _tangent_for_obs(obs_pair):
        observation, d_observation = obs_pair
        # Mask before arithmetic to keep padding out of autodiff.
        offset = jnp.where(valid, observation - times, 0.0)
        logits = offset * scale if adaptive else offset / scale
        s = jax.nn.sigmoid(logits)
        ds_dlogit = s * (1.0 - s)
        d_offset = jnp.where(valid, d_observation - d_times, 0.0)
        d_logit = d_offset * scale if adaptive else d_offset / scale
        d_weights = jnp.where(valid, ds_dlogit * d_logit, 0.0)
        return jtu.tree_map(
            lambda dx: None if dx is None else jnp.tensordot(d_weights, dx, axes=1),
            increments,
            is_leaf=lambda leaf: leaf is None,
        )

    # Checkpoint each observation so the scan transpose recomputes weights
    # rather than saving one event-sized residual per observation time.
    tangent_out = jax.lax.map(
        eqx.filter_checkpoint(_tangent_for_obs, prevent_cse=False),
        (observations, d_observations),
        batch_size=_TIME_KERNEL_BATCH_SIZE,
    )
    return primal_out, tangent_out


@eqx.filter_jit
def _time_kernel_corrections(times, valid, scale, increments, observations, adaptive):
    """Evaluate time-gradient corrections in cached, memory-bounded batches."""
    return _time_kernel_corrections_impl(
        times, valid, scale, increments, observations, adaptive
    )


class SimulationResults(eqx.Module):
    """Container for simulation results.

    This class is used to store the results of a stochastic simulation. Includes
    utilities for indexing, cleaning, and interpolating the results.

    Attributes:
        x: State trajectory over time. Shape (n_timepoints, n_species) for full
            trajectory, or (2, n_species) for initial/final only mode.
        t: Time points corresponding to state changes. Shape (n_timepoints,) for
            full trajectory, or (2,) for initial/final only mode.
        propensities: Reaction propensities at each time step, or None if not saved.
        reactions: Index of reactions that occurred at each step, or None if not saved.
        reaction_weights: Straight-through one-hot weights per interval, when saved.
            Intervals without a reaction have all-zero weights.
        time_overflow: True if simulation stopped due to reaching max_steps before time T.
        species: Names of the species in the simulation.

    Methods:
        clean: Remove padding steps from the simulation results (returns a new object).
        interpolate: Interpolate the simulation results to new time points (returns a new object).

    Example: Indexing into batched simulation results
        It is pretty common to generate a batch of simulation results, e.g. by doing:

        ```python
        keys = jax.random.split(key, num_simulations)
        results = equinox.filter_vmap(stochsimsolve, in_axes=(0, None, None, None))(keys, network, x0, T)
        ```

        In this case, `results` is a `SimulationResults` object where each field but `species` has an extra first dimension of size `num_simulations`. For convenience, you can directly index into the batch of results (this is *not* standard JAX behavior):

        ```python
        >>> results[0]  # First simulation result
        # SimulationResults(x[0, ...], t[0, ...], propensities[0, ...], reactions[0, ...], time_overflow=[0, ...], species=species)
        >>> results[1:]  # All but the first simulation result
        # SimulationResults(x[1:, ...], t[1:, ...], propensities[1:, ...], reactions[1:, ...], time_overflow=[1, ...], species=species)
        ```

    Example: Removing padding from simulation results
        If simulation time did not overflow, i.e. `max_steps` was not reached,
        `SimulationResults` will contain unused steps at the end of the simulation,
        with `reactions` set to `-1`. You can remove these steps using the `clean` method:

        ```python
        cleaned_results = results.clean()
        ```

    Example: Interpolating simulation results
        You can interpolate the simulation results to new time points using the `interpolate` method. This is especially useful for plotting or calculating statistics over the simulation results that require a regular time grid.

        ```python
        t_interp = jnp.linspace(0, T, 100)
        interpolated_results = results.interpolate(t_interp)
        ```

    """

    x: typing.Any
    t: jax.Array
    propensities: jax.Array
    reactions: jax.Array
    time_overflow: bool
    species: tuple[str, ...]
    reaction_weights: jax.Array | None

    def __init__(
        self,
        x: typing.Any,
        t: jax.Array,
        propensities: jax.Array | None = None,
        reactions: jax.Array | None = None,
        time_overflow: bool | None = None,
        species: tuple[str, ...] | None = None,
        *,
        reaction_weights: jax.Array | None = None,
    ):
        self.x = x
        self.t = t
        self.propensities = propensities
        self.reactions = reactions
        self.time_overflow = time_overflow
        self.species = species
        self.reaction_weights = reaction_weights

    def __getitem__(self, idx: int | slice | jax.Array) -> SimulationResults:
        """Allows indexing into a batch of simulation results.

        This method enables accessing individual or slices of simulations from a
        batched `SimulationResults` object. For non-batched results, it behaves
        as if indexing a batch of size 1, following the standard JAX convention.

        Args:
            idx: An integer index, slice, or other valid JAX array index.

        Returns:
            SimulationResults: A new container with the subset of results
                corresponding to the given index.
        """
        is_batched = self.t.ndim > 1

        def _apply_idx(arr, is_scalar=False):
            if arr is None:
                return None

            arr_is_pytree = not eqx.is_array(arr)

            promoted_arr = arr
            if not is_batched:
                if arr_is_pytree:
                    promoted_arr = jtu.tree_map(
                        lambda leaf: (
                            leaf[None, ...]
                            if eqx.is_array(leaf) and leaf.ndim > 0
                            else leaf
                        ),
                        arr,
                    )
                else:
                    promoted_arr = arr[None] if is_scalar else arr[None, ...]

            if arr_is_pytree:  # is batched, index into pytree array leaves
                return jtu.tree_map(
                    lambda leaf: (
                        leaf[idx] if eqx.is_array(leaf) and leaf.ndim > 0 else leaf
                    ),
                    promoted_arr,
                )

            # else input is batched array, just index into array
            return promoted_arr[idx]

        # time_overflow is a scalar in the non-batched case.
        return SimulationResults(
            x=_apply_idx(self.x),
            t=_apply_idx(self.t),
            propensities=_apply_idx(self.propensities),
            reactions=_apply_idx(self.reactions),
            time_overflow=_apply_idx(self.time_overflow, is_scalar=True),
            species=self.species,
            reaction_weights=_apply_idx(self.reaction_weights),
        )

    def clean(self) -> SimulationResults:
        """Cleans simulation results by removing padded, unused steps.

        Note:
            Does not work with batched simulations. If reaction history is not
            present (e.g., initial/final only mode), a warning is emitted and
            the original object is returned unchanged.

        Stochastic simulations pre-allocate arrays of a fixed size for JIT
        compilation. This function removes the trailing steps that were allocated
        but not used because the simulation terminated early (e.g., reached the
        final time or ran out of reactants).

        Time-advancing steps and controller interventions (e.g., `Timer` events
        encoded as `-2`) are preserved even when no reaction occurs; only trailing
        zero-duration padding (`-1`) is removed. Exact results may therefore end
        with `-1`, and approximate results may retain zero-count steps.

        Returns:
            SimulationResults: A new container with only the valid steps of the simulation trajectory.

        Raises:
            NotImplementedError: If called on batched simulation results.
        """
        if self.reactions is None:
            warnings.warn(
                'This object does not contain reaction information, returning original object.'
            )
            return self

        if self.t.ndim > 1:
            raise NotImplementedError(
                'The `clean` method does not currently support batched simulation results '
                'because trajectories may have different lengths. To clean a specific '
                'trajectory from a batch, first select it using indexing. For example: '
                '`cleaned_result = batched_results[0].clean()`'
            )

        is_pytree = not eqx.is_array(self.x)
        dt = jnp.diff(self.t)

        # Handle both exact solvers (1D reactions) and approximate solvers (2D reactions)
        if self.reactions.ndim == 1:
            # `-1` denotes either the censored terminal interval or padding;
            # the former advances time, the latter does not. Controller sentinels
            # (such as Timer's `-2`) are preserved even at zero dt.
            mask = (self.reactions != -1) | (dt > 0)
        else:
            # Approximate solvers store non-negative reaction counts, so padding cannot
            # be identified by sign. Preserve both time-advancing zero-reaction leaps
            # and any step in which a reaction occurred.
            mask = jnp.any(self.reactions != 0, axis=-1) | (dt > 0)

        if is_pytree:
            clean_leaf = lambda leaf: jnp.hstack([leaf[0], leaf[1:][mask]])
            x_cleaned = jtu.tree_map(clean_leaf, self.x)
        else:
            x_cleaned = jnp.vstack([self.x[0], self.x[1:][mask]])

        t = jnp.hstack([self.t[0], self.t[1:][mask]])
        a = self.propensities[mask] if self.propensities is not None else None
        r = self.reactions[mask]

        weights = (
            self.reaction_weights[mask] if self.reaction_weights is not None else None
        )
        return SimulationResults(
            x_cleaned,
            t,
            a,
            r,
            self.time_overflow,
            self.species,
            reaction_weights=weights,
        )

    def interpolate(
        self,
        t_interp: jax.Array,
        *,
        time_kernel_bw: float | jax.Array | typing.Literal['adaptive'] = 'adaptive',
    ) -> SimulationResults:
        """Interpolates stochastic simulation results to new time points.

        This function performs a piecewise-constant (or "forward-fill") interpolation
        of the simulation's state trajectory `x`. The state `x[i]` is considered
        constant over the time interval `[t[i], t[i+1])`.

        Args:
            t_interp: A sorted array of time points at which to interpolate
                the state. Values outside the simulation time range [self.t[0], self.t[-1]]
                will be automatically clamped to the nearest boundary.
            time_kernel_bw: Time-gradient estimator. 'adaptive' (default) uses
                each event's inverse total pre-event propensity and requires
                `save_propensities=True`. A positive number uses a logistic
                time kernel with that fixed width. Zero disables the time kernel
                and keeps forward-fill gradients with no event-time contribution.
                Bandwidths are stop-gradiented. Forward values and state/choice
                gradients are preserved. Both kernels require `save_trajectory=True`.

        Returns:
            SimulationResults: A new container with the interpolated state trajectory
                at the specified time points. The `reactions` and `propensities` fields
                are set to None, as they are not meaningful at arbitrary time points.
                `time_overflow` is also set to None, since interpolations do not exceed
                the simulation time range.

        Raises:
            ValueError: If the bandwidth is invalid or required trajectory data
                are missing or misaligned.

        Note: JIT-compatibility
            This method is JIT-compatible. Time points outside the simulation range
            are automatically clamped to `[self.t[0], self.t[-1]]` to prevent
            out-of-bounds errors. Input validation should be performed before calling
            this method if strict bounds checking is required.

        Note: Time kernels
            Time kernels only smooth the trajectory times in the gradient pass, giving biased
            surrogate gradients. Simulate beyond the last observation to include events
            on both sides of its kernel; this is the caller's responsibility and is not
            checked here.

            Observation times are processed in batches of at most 32, with kernel weights
            recomputed during reverse-mode differentiation to bound temporary
            memory instead of retaining an events-by-observations matrix.
        """
        # The explicit opt-out avoids all kernel work and trajectory requirements.
        array_without_history = eqx.is_array(time_kernel_bw) and self.reactions is None
        if array_without_history and time_kernel_bw.ndim != 0:
            raise ValueError('time_kernel_bw must be a scalar.')
        use_kernel = not array_without_history and (
            eqx.is_array(time_kernel_bw) or time_kernel_bw != 0
        )

        def _interpolate(results, t_interp):
            # Find the index of the last event for each interpolation time point (forward-fill).
            # Clamp t_interp to valid range to ensure indices are within bounds
            t_clamped = jnp.clip(t_interp, results.t[0], results.t[-1])
            indices = jnp.searchsorted(results.t, t_clamped, side='right') - 1

            corrections = None
            if use_kernel:
                times, valid, scale = _time_kernel_parameters(results, time_kernel_bw)

                def _increments(leaf):
                    if not eqx.is_array(leaf) or leaf.ndim == 0:
                        return None
                    mask = valid.reshape((valid.size,) + (1,) * (leaf.ndim - 1))
                    return jnp.where(
                        mask, jax.lax.stop_gradient(jnp.diff(leaf, axis=0)), 0.0
                    )

                increments = jtu.tree_map(_increments, results.x)

                observations = jnp.asarray(
                    jnp.atleast_1d(t_interp),
                    dtype=jnp.result_type(t_interp, results.t, float),
                )
                corrections = _time_kernel_corrections(
                    times,
                    valid,
                    scale,
                    increments,
                    observations,
                    isinstance(time_kernel_bw, str),
                )

            def _read_leaf(leaf, correction=None):
                # Preserve static metadata in custom state PyTrees.
                if not eqx.is_array(leaf) or leaf.ndim == 0:
                    return leaf
                observed = leaf[indices]
                if correction is not None:
                    if jnp.ndim(t_interp) == 0:
                        correction = correction[0]
                    # Corrections are exactly zero forward; only gradients act.
                    observed = observed + correction
                return observed

            x_interp = (
                jtu.tree_map(_read_leaf, results.x, corrections)
                if corrections is not None
                else jtu.tree_map(_read_leaf, results.x)
            )
            if array_without_history:
                # The array's value may be traced. Require zero at runtime,
                # checking the returned states so JIT cannot discard the guard.
                x_interp = eqx.error_if(
                    x_interp, time_kernel_bw != 0, _TIME_KERNEL_HISTORY_ERROR
                )
            elif use_kernel and not isinstance(time_kernel_bw, str):
                # Attach bandwidth validation to returned states so primal-only
                # custom_jvp execution cannot DCE the runtime guard.
                bw_arr = jnp.asarray(time_kernel_bw)
                x_interp = eqx.error_if(
                    x_interp,
                    ~jnp.isfinite(bw_arr) | (bw_arr < 0),
                    'time_kernel_bw must be finite and non-negative.',
                )

            return SimulationResults(
                x=x_interp,
                t=t_interp,
                propensities=None,
                reactions=None,
                time_overflow=None,
                species=results.species,
            )

        is_batched = self.t.ndim > 1

        if is_batched:
            # vmap over batch dimension of self, t_interp is broadcast
            vmap_interp = eqx.filter_vmap(
                _interpolate,
                in_axes=(eqx.if_array(0), None),
                out_axes=eqx.if_array(0),
            )
            new_results = vmap_interp(self, t_interp)
        else:
            new_results = _interpolate(self, t_interp)

        return new_results
