"""Pathwise differentiable stochastic simulation algorithms for gradient-based optimization."""

from __future__ import annotations

import functools
import math
import typing
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as rng

from ._base import AbstractStochasticSolver, SimulationStep

if typing.TYPE_CHECKING:
    from ..reaction import ReactionNetwork

#####################################################################################
# Differentiable Direct method (Gumbel-max trick)
#####################################################################################


def _validate_reaction_grad(reaction_grad, exact_fwd, logits_scale):
    """Validate the shared reaction-gradient options for differentiable solvers."""
    if reaction_grad not in ('stgs', 'reinmax'):
        raise ValueError("reaction_grad must be 'stgs' or 'reinmax'")
    if reaction_grad == 'reinmax':
        if not exact_fwd:
            raise ValueError(
                "ReinMax requires exact_fwd=True; pass reaction_grad='stgs' for a "
                'relaxed forward pass.'
            )
        if not math.isfinite(logits_scale) or logits_scale < 1:
            raise ValueError('ReinMax requires a finite logits_scale >= 1')


def _reinmax(
    logits: jax.Array, sample: jax.Array, temperature: float | jax.Array
) -> jax.Array:
    """Return a hard sample with ReinMax's surrogate derivative in logit space."""
    finite_mask = jnp.isfinite(logits)
    has_finite = jnp.any(finite_mask)
    safe_logits = jnp.where(has_finite, logits, 0.0)
    probabilities = jax.nn.softmax(safe_logits)
    midpoint = jax.lax.stop_gradient(
        (sample + jax.nn.softmax(safe_logits / temperature)) / 2
    )
    # This perturbation is zero forward, with the logit derivative backward.
    # Mask disabled reactions before subtraction to avoid -inf - (-inf).
    finite_logits = jnp.where(finite_mask, logits, 0.0)
    perturbation = finite_logits - jax.lax.stop_gradient(finite_logits)
    weights = midpoint * jnp.exp(perturbation)
    weight_sum = jnp.sum(weights)
    safe_weight_sum = jnp.where(weight_sum > 0, weight_sum, 1.0)
    corrected = weights / safe_weight_sum
    surrogate = 2 * corrected - probabilities / 2
    result = sample + (surrogate - jax.lax.stop_gradient(surrogate))
    return jnp.where(has_finite, result, jnp.zeros_like(result))


def _direct_soft_weights(
    a: jax.Array,
    gumbels: jax.Array,
    r_hard: jax.Array,
    scale: jax.Array,
    reaction_grad: str,
) -> jax.Array:
    """Compute ReinMax or STGS reaction-choice weights for DifferentiableDirect."""
    positive = a > 0
    any_positive = jnp.any(positive)
    safe_a = jnp.where(positive, a, jnp.ones_like(a))
    logits = jnp.where(positive, jnp.log(safe_a), -jnp.inf)
    if reaction_grad == 'reinmax':
        sample = jax.nn.one_hot(r_hard, a.size, dtype=a.dtype)
        return _reinmax(logits, sample, scale)
    perturbed = logits + gumbels
    safe_perturbed = jnp.where(positive, perturbed, 0.0)
    scaled = jnp.where(positive, safe_perturbed / scale, -jnp.inf)
    logits_scaled = jnp.where(any_positive, scaled, 0.0)
    return jnp.where(
        any_positive,
        jax.nn.softmax(logits_scaled),
        0.0,
    )


@functools.partial(jax.custom_jvp, nondiff_argnums=(5,))
def _direct_straight_through_delta_x_and_weights(
    a: jax.Array,
    gumbels: jax.Array,
    stoichiometry_matrix: jax.Array,
    r_hard: jax.Array,
    logits_scale: jax.Array,
    reaction_grad: str,
) -> tuple[jax.Array, jax.Array]:
    """Exact state update and one-hot choice forward; single ReinMax/STGS JVP in AD."""
    zero_anchor = jnp.asarray(0.0, dtype=a.dtype) * jnp.where(
        jnp.isfinite(logits_scale), logits_scale, 0.0
    )
    any_positive = jnp.any(a > 0)
    sample = jax.nn.one_hot(r_hard, a.size, dtype=a.dtype)
    weights = jnp.where(any_positive, sample, jnp.zeros_like(sample)) + zero_anchor
    delta_x = stoichiometry_matrix[:, r_hard] + zero_anchor
    return delta_x, weights


@_direct_straight_through_delta_x_and_weights.defjvp
def _direct_straight_through_delta_x_and_weights_jvp(
    reaction_grad: str, primals, tangents
):
    a, gumbels, stoichiometry_matrix, r_hard, logits_scale = primals
    da, _, _, _, d_scale = tangents
    zero_anchor = jnp.asarray(0.0, dtype=a.dtype) * jnp.where(
        jnp.isfinite(logits_scale), logits_scale, 0.0
    )
    any_positive = jnp.any(a > 0)
    sample = jax.nn.one_hot(r_hard, a.size, dtype=a.dtype)
    primal_weights = (
        jnp.where(any_positive, sample, jnp.zeros_like(sample)) + zero_anchor
    )
    primal_delta_x = stoichiometry_matrix[:, r_hard] + zero_anchor

    _, tangent_weights = jax.jvp(
        lambda a_val, scale: _direct_soft_weights(
            a_val, gumbels, r_hard, scale, reaction_grad
        ),
        (a, logits_scale),
        (da, d_scale),
    )
    tangent_delta_x = stoichiometry_matrix @ tangent_weights
    return (primal_delta_x, primal_weights), (tangent_delta_x, tangent_weights)


@functools.partial(jax.custom_jvp, nondiff_argnums=(5,))
def _direct_straight_through_delta_x(
    a: jax.Array,
    gumbels: jax.Array,
    stoichiometry_matrix: jax.Array,
    r_hard: jax.Array,
    logits_scale: jax.Array,
    reaction_grad: str,
) -> jax.Array:
    """Exact state update forward; STGS or ReinMax surrogate derivative in AD."""
    return stoichiometry_matrix[:, r_hard]


@_direct_straight_through_delta_x.defjvp
def _direct_straight_through_delta_x_jvp(reaction_grad: str, primals, tangents):
    a, gumbels, stoichiometry_matrix, r_hard, logits_scale = primals
    da, _, _, _, d_scale = tangents
    primal_out = stoichiometry_matrix[:, r_hard]

    _, tangent_out = jax.jvp(
        lambda a_val, scale: (
            stoichiometry_matrix
            @ _direct_soft_weights(a_val, gumbels, r_hard, scale, reaction_grad)
        ),
        (a, logits_scale),
        (da, d_scale),
    )
    return primal_out, tangent_out


class DifferentiableDirect(AbstractStochasticSolver):
    """Differentiable Direct Method with ReinMax or STGS reaction gradients.

    This solver implements the Direct Method in a form that is pathwise
    differentiable with respect to reaction parameters. Differentiation is
    enabled by the Gumbel-max trick, which reparameterizes the discrete choice
    of which reaction fires next.

    The forward pass can be either exact or approximate (relaxed):
    - If `exact_fwd=True` (default), it uses a straight-through estimator,
        making the forward pass of the simulation exact.
    - If `exact_fwd=False`, it uses a continuous relaxation of the reaction
        choice (requires `reaction_grad='stgs'`), making the forward pass approximate.

    By default, reaction gradients use ReinMax (`reaction_grad='reinmax'`, with
    `exact_fwd=True`). Set `reaction_grad='stgs'` to use Straight-Through
    Gumbel-Softmax (STGS) instead. This changes only the reaction-choice
    gradient; the sampled reactions and reparameterized waiting times are
    unchanged. Both estimators are biased.

    Note: Zero-propensity gradients
        At each step, the selection relaxation has zero local derivative for
        zero-propensity reactions.

    Attributes:
        logits_scale: The temperature for the reaction-choice gradient estimator.
        reaction_grad: Reaction-choice gradient estimator, 'reinmax' or 'stgs'.
        is_exact_solver: Boolean flag indicating exactness based on exact_fwd.
        is_pathwise_differentiable: Boolean flag indicating differentiability.

    Methods:
        propensities: Calculate reaction propensities for the current state.
        step: Execute one step of the differentiable Direct Method.
    """

    logits_scale: float
    reaction_grad: typing.Literal['stgs', 'reinmax'] = eqx.field(static=True)

    def __init__(
        self,
        logits_scale: float = 1.0,
        exact_fwd: bool = True,
        *,
        reaction_grad: typing.Literal['stgs', 'reinmax'] = 'reinmax',
    ):
        """Initialize the DifferentiableDirect solver.

        Args:
            logits_scale: Temperature for the reaction-choice gradient estimator.
                ReinMax requires a finite value >= 1; 1 gives standard ReinMax.
                For STGS, smaller values sharpen the relaxation but may increase
                gradient variance. Defaults to 1.0.
            exact_fwd: If True, the forward pass is exact, using a straight-
                through gradient estimator. If False, the forward pass is relaxed
                and approximate (requires `reaction_grad='stgs'`).
            reaction_grad: Reaction-choice gradient estimator. ReinMax requires
                `exact_fwd=True`. Defaults to 'reinmax'.

        Raises:
            ValueError: If the estimator is unknown, or ReinMax is requested
                with a relaxed forward pass or an invalid temperature.
        """
        _validate_reaction_grad(reaction_grad, exact_fwd, logits_scale)
        super().__init__(is_exact_solver=exact_fwd, is_pathwise_differentiable=True)
        self.logits_scale = logits_scale
        self.reaction_grad = reaction_grad

    def propensities(self, network, x, t):
        """Calculate reaction propensities for the current state.

        Args:
            network: The reaction network containing the propensity function.
            x: Current state vector (species concentrations/counts).
            t: Current time.

        Returns:
            Array of propensities for each reaction.
        """
        return network.propensity_fn(x, t)

    def _delta_x(self, stoichiometry_matrix, reaction_idx):
        """Calculate the change in state for a single reaction event."""
        stoichiometry_matrix = jnp.asarray(stoichiometry_matrix)
        return stoichiometry_matrix[:, reaction_idx]

    def _delta_x_soft(self, stoichiometry_matrix, p_gumbel):
        """Calculate the change in state for a single reaction event."""
        stoichiometry_matrix = jnp.asarray(stoichiometry_matrix)
        return stoichiometry_matrix @ p_gumbel

    def step(
        self,
        network: ReactionNetwork,
        t: jax.Array,
        x: jax.Array,
        a: jax.Array,
        state,
        *,
        key: jax.Array,
    ) -> tuple[SimulationStep, None]:
        """Execute one step of the differentiable Direct Method.

        This method uses the Gumbel-max trick to make the reaction selection
        differentiable.

        1. The next reaction time is sampled from an exponential distribution.
        2. A reaction is sampled using Gumbel-perturbed propensities.
        3. The backward pass uses ReinMax or STGS for reaction selection.
        4. If `exact_fwd=True`, the state is updated using the exact selection,
            but gradients are propagated through the soft selection via a
            straight-through estimator.

        Args:
            network: The reaction network.
            t: The current time.
            x: The current state vector.
            a: The current propensity vector.
            state: The current solver state (unused).
            key: A JAX random key.

        Returns:
            Tuple containing the SimulationStep result and the new solver
            state (None for this stateless solver).
        """
        step, state_out, _ = self._step_impl(
            network, t, x, a, state, key=key, return_weights=False
        )
        return step, state_out

    def _step_with_weights(self, network, t, x, a, state, *, key):
        """Return the step and its straight-through reaction choice."""
        return self._step_impl(network, t, x, a, state, key=key, return_weights=True)

    def _step_impl(self, network, t, x, a, state, *, key, return_weights: bool):
        """Shared implementation for `step` and `_step_with_weights`."""
        key_dt, key_gumbel = jax.random.split(key)

        stoichiometry_matrix = jnp.asarray(network.stoichiometry_matrix)

        a0 = jnp.sum(a)

        # Keep log and division finite even when the result is masked.
        dtype = jnp.result_type(float)
        u = rng.uniform(key_dt, dtype=dtype, minval=jnp.finfo(dtype).tiny)
        safe_a0 = jnp.where(a0 > 0, a0, 1.0)
        dt = jnp.where(a0 > 0, -jnp.log(u) / safe_a0, jnp.inf)

        gumbels = rng.gumbel(key_gumbel, shape=a.shape)
        positive = a > 0
        any_positive = jnp.any(positive)
        safe_a = jnp.where(positive, a, jnp.ones_like(a))
        logits = jnp.where(positive, jnp.log(safe_a), -jnp.inf)
        perturbed_logits = logits + gumbels
        r_hard = jnp.argmax(perturbed_logits)

        if self.is_exact_solver:
            # Exact forward pass via custom_jvp: skips softmax + matvec on forward-only runs
            # while preserving exact ReinMax / STGS JVP and VJP derivatives.
            reaction_idx = r_hard
            scale = jnp.asarray(self.logits_scale, dtype=a.dtype)
            if return_weights:
                delta_x, saved_weights = _direct_straight_through_delta_x_and_weights(
                    a, gumbels, stoichiometry_matrix, r_hard, scale, self.reaction_grad
                )
            else:
                saved_weights = None
                delta_x = _direct_straight_through_delta_x(
                    a, gumbels, stoichiometry_matrix, r_hard, scale, self.reaction_grad
                )
            x_new = x + delta_x
        else:
            # Soft forward pass (inexact)
            safe_perturbed = jnp.where(positive, perturbed_logits, 0.0)
            scaled = jnp.where(positive, safe_perturbed / self.logits_scale, -jnp.inf)
            logits_scaled = jnp.where(any_positive, scaled, 0.0)
            reaction_weights = jnp.where(
                any_positive,
                jax.nn.softmax(logits_scaled),
                0.0,
            )
            delta_x_soft = self._delta_x_soft(stoichiometry_matrix, reaction_weights)
            x_new = x + delta_x_soft
            reaction_idx = reaction_weights
            saved_weights = None

        step_result = SimulationStep(
            x_new=x_new,
            dt=dt,
            reaction_idx=reaction_idx,
            propensities=a,
        )

        return step_result, None, saved_weights


#####################################################################################
# Differentiable First Reaction method
#####################################################################################


class DifferentiableFirstReaction(AbstractStochasticSolver):
    """Differentiable First Reaction Method with ReinMax or relaxed gradients.

    This solver implements the First Reaction Method in a form that is
    pathwise differentiable. It is the differentiable counterpart to FirstReactionMethod.

    The forward pass can be either exact or approximate (relaxed), controlled
    by `exact_fwd`:
    - If `exact_fwd=True` (default), it uses a straight-through estimator for
        both the reaction choice and the time step `dt`, ensuring an exact
        forward pass.
    - If `exact_fwd=False`, it uses a continuous relaxation for both the
        state update and `dt` (requires `reaction_grad='stgs'`), making the
        forward pass approximate.

    By default, `reaction_grad='reinmax'` selects the earliest candidate forward,
    while the backward pass uses ReinMax on the reaction probabilities and
    differentiates the waiting time through total propensity. This separates
    reaction choice from the clock, as in the Direct Method. ReinMax requires
    `exact_fwd=True`. Set `reaction_grad='stgs'` to use the soft-argmin
    relaxation of candidate firing times for both reaction and time gradients.
    Both gradient estimators are biased.

    Note: Zero-propensity gradients
        At each step, the selection relaxation has zero local derivative for
        zero-propensity reactions.

    Attributes:
        logits_scale: ReinMax temperature (>= 1), or soft-argmin time scale.
        reaction_grad: Reaction-choice gradient estimator, 'reinmax' or 'stgs'.
        is_exact_solver: Boolean flag indicating exactness based on exact_fwd.
        is_pathwise_differentiable: Boolean flag indicating differentiability.

    Methods:
        propensities: Calculate reaction propensities for the current state.
        step: Execute one step of the differentiable First Reaction Method.
    """

    logits_scale: float
    reaction_grad: typing.Literal['stgs', 'reinmax'] = eqx.field(static=True)

    def __init__(
        self,
        logits_scale: float = 1.0,
        exact_fwd: bool = True,
        *,
        reaction_grad: typing.Literal['stgs', 'reinmax'] = 'reinmax',
    ):
        """Initialize the DifferentiableFirstReaction solver.

        Args:
            logits_scale: For ReinMax (default), a dimensionless temperature
                that must be finite and >= 1; 1 gives standard ReinMax. For
                STGS, the time scale for the soft-argmin relaxation where
                smaller values sharpen reaction selection. Defaults to 1.0.
            exact_fwd: If True, the forward pass is exact, using a straight-
                through estimator. If False, the forward pass is relaxed and
                approximate (requires `reaction_grad='stgs'`).
            reaction_grad: Reaction-choice gradient estimator. ReinMax requires
                `exact_fwd=True`. Defaults to 'reinmax'.

        Raises:
            ValueError: If the estimator is unknown, or ReinMax is requested
                with a relaxed forward pass or an invalid temperature.
        """
        _validate_reaction_grad(reaction_grad, exact_fwd, logits_scale)
        super().__init__(is_exact_solver=exact_fwd, is_pathwise_differentiable=True)
        self.logits_scale = logits_scale
        self.reaction_grad = reaction_grad

    def propensities(self, network, x, t):
        """Calculate reaction propensities for the current state.

        Args:
            network: The reaction network containing the propensity function.
            x: Current state vector (species concentrations/counts).
            t: Current time.

        Returns:
            Array of propensities for each reaction.
        """
        return network.propensity_fn(x, t)

    def _delta_x(self, stoichiometry_matrix, reaction_idx):
        """Calculate the change in state for a single reaction event."""
        stoichiometry_matrix = jnp.asarray(stoichiometry_matrix)
        return stoichiometry_matrix[:, reaction_idx]

    def _delta_x_soft(self, stoichiometry_matrix, p_gumbel):
        """Calculate the change in state for a single reaction event."""
        stoichiometry_matrix = jnp.asarray(stoichiometry_matrix)
        return stoichiometry_matrix @ p_gumbel

    def step(
        self,
        network: ReactionNetwork,
        t: jax.Array,
        x: jax.Array,
        a: jax.Array,
        state,
        *,
        key: jax.Array,
    ) -> tuple[SimulationStep, None]:
        """Execute one step of the differentiable First Reaction Method.

        1. Samples candidate firing times for all reactions.
        2. The backward pass uses ReinMax with a waiting-time gradient through
            total propensity, or the soft-argmin relaxation when `reaction_grad='stgs'`.
        3. If `exact_fwd=True`, the forward pass selects the reaction with the
            minimum firing time (`argmin`) and its `dt`, while gradients are
            propagated through the soft values via a straight-through estimator.

        Args:
            network: The reaction network.
            t: The current time.
            x: The current state vector.
            a: The current propensity vector.
            state: The current solver state (unused).
            key: A JAX random key.

        Returns:
            Tuple containing the SimulationStep result and the new solver
            state (None for this stateless solver).
        """
        step, state_out, _ = self._step_with_weights(network, t, x, a, state, key=key)
        return step, state_out

    def _step_with_weights(self, network, t, x, a, state, *, key):
        """Return the step and its straight-through reaction choice."""
        stoichiometry_matrix = jnp.asarray(network.stoichiometry_matrix)

        # Exclude uniform zero to keep candidate waiting-time derivatives finite.
        dtype = jnp.result_type(float)
        u = rng.uniform(key, shape=a.shape, dtype=dtype, minval=jnp.finfo(dtype).tiny)
        positive = a > 0
        any_positive = jnp.any(positive)
        safe_a = jnp.where(positive, a, jnp.ones_like(a))
        dt_vec = jnp.where(
            positive,
            -jnp.log(u) / safe_a,
            jnp.inf,
        )
        r_hard = jnp.argmin(dt_vec)
        dt_hard = dt_vec[r_hard]

        if self.reaction_grad == 'reinmax':
            logits = jnp.where(positive, jnp.log(safe_a), -jnp.inf)
            sample = jax.nn.one_hot(r_hard, a.size, dtype=a.dtype)
            reaction_weights = _reinmax(logits, sample, self.logits_scale)

            # The minimum is Exp(sum(a)), independently of the winning reaction.
            # Keep its forward sample, but use d(dt) = -dt * d(log(sum(a))).
            # Guard a0 == 0 and inf dt_hard so absorbing dead branches never form NaN.
            a0 = jnp.sum(a)
            safe_a0 = jnp.where(a0 > 0, a0, 1.0)
            log_a0 = jnp.log(safe_a0)
            safe_dt_hard = jnp.where(any_positive, dt_hard, 0.0)
            dt_soft = jax.lax.stop_gradient(safe_dt_hard) * jnp.exp(
                jax.lax.stop_gradient(log_a0) - log_a0
            )
        else:
            safe_neg_dt = jnp.where(positive, -dt_vec, 0.0)
            scaled_neg_dt = jnp.where(
                positive, safe_neg_dt / self.logits_scale, -jnp.inf
            )
            logits_scaled = jnp.where(any_positive, scaled_neg_dt, 0.0)
            reaction_weights = jnp.where(
                any_positive, jax.nn.softmax(logits_scaled), 0.0
            )
            dt_soft = jnp.sum(reaction_weights * jnp.where(positive, dt_vec, 0.0))

        delta_x_soft = self._delta_x_soft(stoichiometry_matrix, reaction_weights)

        if self.is_exact_solver:
            # Exact forward pass with straight-through estimator
            reaction_idx = r_hard
            hard_weights = jax.nn.one_hot(r_hard, a.size, dtype=a.dtype)
            saved_weights = jnp.where(
                any_positive,
                hard_weights
                + (reaction_weights - jax.lax.stop_gradient(reaction_weights)),
                0.0,
            )

            # compute delta_x for the exact forward pass
            delta_x_hard = self._delta_x(stoichiometry_matrix, r_hard)
            delta_x = jax.lax.stop_gradient(delta_x_hard) + (
                delta_x_soft - jax.lax.stop_gradient(delta_x_soft)
            )
            x_new = x + delta_x

            # compute dt for the exact forward pass
            dt_st = jax.lax.stop_gradient(jnp.where(any_positive, dt_hard, 0.0)) + (
                dt_soft - jax.lax.stop_gradient(dt_soft)
            )
            dt = jnp.where(any_positive, dt_st, jnp.inf)

        else:
            # Soft forward pass (inexact)
            x_new = x + delta_x_soft
            dt = jnp.where(any_positive, dt_soft, jnp.inf)
            reaction_idx = reaction_weights
            saved_weights = None

        step_result = SimulationStep(
            x_new=x_new,
            dt=dt,
            reaction_idx=reaction_idx,
            propensities=a,
        )
        return step_result, None, saved_weights


#####################################################################################
# Differentiable Gillespie Algorithm (DGA)
#####################################################################################


class DGA(AbstractStochasticSolver):
    """Approximate simulation using the Differentiable Gillespie Algorithm.

    This solver is highly unstable and sensitive to hyperparameter choices. In
    most cases, reparameterized versions of exact solvers should be preferred.

    The method has two key approximations:
    1. **Differentiable reaction selection**: The discrete choice of which
        reaction fires is replaced by a "soft" selection using sigmoid functions,
        controlled by the steepness parameter `a`.
    2. **Differentiable state update**: The state is updated using a
        Gaussian-based weighting scheme centered around a soft reaction index,
        controlled by the sharpness parameter `sigma`.

    Attributes:
        is_exact_solver: Boolean flag indicating this is an approximate method.
        is_pathwise_differentiable: Boolean flag indicating differentiability.
        a: Steepness parameter for the sigmoid function.
        sigma: Width parameter (standard deviation) for the Gaussian function.

    Methods:
        propensities: Compute reaction propensities at the current state.
        step: Perform a single step of the Differentiable Gillespie Algorithm.

    References:
        Rijal, K., & Mehta, P. (2025). A differentiable Gillespie algorithm for
        simulating chemical kinetics, parameter estimation, and designing synthetic
        biological circuits. eLife, 14, RP103877.
        https://doi.org/10.7554/eLife.103877.2
    """

    a: float  # sigmoid steepness parameter
    sigma: float  # Gaussian width parameter

    def __init__(self, a: float = 0.005, sigma: float = 0.1581):
        """Initialize the Differentiable Gillespie Algorithm (DGA) solver.

        Args:
            a: Steepness parameter for the sigmoid function. Must be positive.
                Smaller values make the sigmoid steeper, approaching a true
                Heaviside function. Defaults to 0.005.
            sigma: Standard deviation of the Gaussian for smoothing the state
                update. Must be positive. Smaller values make the Gaussian
                sharper, approaching a true discrete update. Defaults to ~0.1581.

        Raises:
            ValueError: If `a` or `sigma` are not positive.
        """
        if a <= 0:
            raise ValueError('a must be positive')
        if sigma <= 0:
            raise ValueError('sigma must be positive')

        super().__init__(is_exact_solver=False, is_pathwise_differentiable=True)

        self.a = a
        self.sigma = sigma

    def propensities(self, network, x, t):
        """Compute reaction propensities at the current state.

        Args:
            network: Chemical reaction network model with propensities method.
            x: Current species populations.
            t: Current time.

        Returns:
            Reaction propensities.
        """
        return network.propensity_fn(x, t)

    def _delta_x(self, stoichiometry_matrix, i_prime):
        """Compute the smoothed, differentiable state update.

        This method approximates the standard discrete state update by applying a
        Gaussian function centered at the soft reaction index `i_prime`. The
        update is a weighted sum of all possible reaction state changes.

        Args:
            stoichiometry_matrix: The stoichiometry matrix of the network.
            i_prime: The soft reaction index from the differentiable selection.

        Returns:
            The computed change in state.
        """
        stoichiometry_matrix = jnp.asarray(stoichiometry_matrix)
        num_reactions = stoichiometry_matrix.shape[1]
        i_values = jnp.arange(num_reactions, dtype=i_prime.dtype)

        # Approximate Kronecker delta with a Gaussian function
        weights = jnp.exp(-((i_prime - i_values) ** 2) / (2 * self.sigma**2))

        delta_x = jnp.dot(stoichiometry_matrix, weights)
        return delta_x

    def step(
        self,
        network: ReactionNetwork,
        t: jnp.floating,
        x: jax.Array,
        a: jax.Array,
        state: Any,
        *,
        key: jax.Array,
    ) -> tuple[SimulationStep, None]:
        """Perform a single step of the Differentiable Gillespie Algorithm.

        Args:
            network: The reaction network.
            t: The current simulation time.
            x: The current species populations.
            a: The current propensities.
            state: The solver state (not used).
            key: A JAX random key.

        Returns:
            Tuple containing the SimulationStep result and the new solver
            state (None for this stateless solver).
        """
        key_dt, key_r = rng.split(key)
        a0 = jnp.sum(a)

        # 1. Sample time step dt, same as in exact Gillespie
        # Keep log and division finite even when the result is masked.
        dtype = jnp.result_type(float)
        u = rng.uniform(key_dt, dtype=dtype, minval=jnp.finfo(dtype).tiny)
        safe_a0 = jnp.where(a0 > 0, a0, 1.0)
        dt = jnp.where(a0 > 0, -jnp.log(u) / safe_a0, jnp.inf)

        # 2. Differentiable reaction selection
        p = a / safe_a0
        c = jnp.cumsum(p)

        # Sample uniform random number for selection
        u = rng.uniform(key_r)

        # The soft index is the sum of sigmoids, approximating the sum of Heaviside
        # functions.
        i_prime = jnp.sum(jax.nn.sigmoid((u - c[:-1]) / self.a))

        # 3. Differentiable state update
        delta_x = self._delta_x(network.stoichiometry_matrix, i_prime)
        x_new = x + delta_x

        # Ensure non-negative populations
        x_new = jnp.maximum(x_new, 0.0)

        # Handle case where no reactions are possible
        i_prime = jnp.where(a0 > 0, i_prime, -1.0)
        x_new = jnp.where(a0 > 0, x_new, x)

        step_result = SimulationStep(
            x_new=x_new,
            dt=dt,
            reaction_idx=jnp.full_like(a, i_prime),
            propensities=a,
        )

        return step_result, None
