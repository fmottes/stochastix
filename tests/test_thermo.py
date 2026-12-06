"""Tests for stochastic-thermodynamics observables (`analysis.thermo`)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import stochastix as stx
from stochastix.analysis import thermo


# --------------------------------------------------------------------------- #
# Network builders
# --------------------------------------------------------------------------- #
def _reversible_pair(kf=2.0, kr=1.0, transform=None):
    """Closed reversible system A <-> B."""
    if transform is None:
        fk, rk = kf, kr
        kwargs = {}
    else:
        fk, rk = jnp.log(kf), jnp.log(kr)
        kwargs = {'transform': transform}
    return stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=fk, **kwargs), name='fwd'),
            stx.Reaction('B -> A', stx.kinetics.MassAction(k=rk, **kwargs), name='rev'),
        ]
    )


def _driven_cycle(k_fwd=2.0, k_rev=1.0):
    """Closed 3-cycle A -> B -> C -> A with reverses; a NESS with net current."""
    return stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=k_fwd)),
            stx.Reaction('B -> A', stx.kinetics.MassAction(k=k_rev)),
            stx.Reaction('B -> C', stx.kinetics.MassAction(k=k_fwd)),
            stx.Reaction('C -> B', stx.kinetics.MassAction(k=k_rev)),
            stx.Reaction('C -> A', stx.kinetics.MassAction(k=k_fwd)),
            stx.Reaction('A -> C', stx.kinetics.MassAction(k=k_rev)),
        ]
    )


def _simulate(network, x0, key, T, solver=None, **kwargs):
    solver = solver or stx.DirectMethod()
    return stx.stochsimsolve(key, network, x0, T=T, solver=solver, **kwargs)


@pytest.mark.parametrize(
    'solver_class', [stx.DifferentiableDirect, stx.DifferentiableFirstReaction]
)
@pytest.mark.parametrize('save_propensities', [False, True])
def test_entropy_reaction_gradient_through_two_jumps(solver_class, save_propensities):
    keys = jax.random.split(jax.random.key(22), 16)
    solver = solver_class(reaction_grad='reinmax')

    def simulate(theta, save_weights):
        network = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(theta, jnp.exp)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(1.0)),
            ]
        )
        results = eqx.filter_vmap(
            lambda key: stx.stochsimsolve(
                key,
                network,
                jnp.array([1.0]),
                T=100.0,
                max_steps=2,
                solver=solver,
                save_propensities=save_propensities,
                save_reaction_weights=save_weights,
            )
        )(keys)
        return network, results

    def increments(theta, save_weights):
        network, results = simulate(theta, save_weights)
        return eqx.filter_vmap(
            lambda result: thermo.entropy_production(
                network,
                result,
                per_step=True,
                use_stored_propensities=save_propensities,
            )
        )(results)

    theta = jnp.log(2.0)
    _, results = simulate(theta, True)
    paths = jnp.all(results.reactions == jnp.array([1, 0]), axis=1)
    assert paths.any()
    assert jnp.array_equal(
        results.reaction_weights, jax.nn.one_hot(results.reactions, 2)
    )
    assert jnp.array_equal(increments(theta, True), increments(theta, False))

    def loss(theta):
        ep = increments(theta, True).sum(axis=1)
        return jnp.where(paths, ep, 0.0).sum() / paths.sum()

    value, gradient = eqx.filter_jit(eqx.filter_value_and_grad(loss))(theta)
    # The death/birth path is 1 -> 0 -> 1. The first jump's ReinMax
    # birth-weight derivative is 1/3, so the tangent of the state at zero
    # is 2/3. The first log ratio contributes -1 + log(2)/3 and the
    # second contributes 1 - 2/3.
    assert value == pytest.approx(0.0, abs=1e-6)
    assert float(gradient) == pytest.approx((math.log(2.0) - 2.0) / 3.0, abs=1e-6)


def test_reaction_weights_survive_indexing_and_cleaning():
    network = _reversible_pair()
    keys = jax.random.split(jax.random.key(19), 2)
    batch = eqx.filter_vmap(
        lambda key: stx.stochsimsolve(
            key,
            network,
            jnp.array([3.0, 2.0]),
            T=1.0,
            max_steps=64,
            save_reaction_weights=True,
        )
    )(keys)
    result = batch[0]
    mask = result.reactions >= 0
    assert mask.any() and (~mask).any()
    assert jnp.all(result.reaction_weights[~mask] == 0.0)
    cleaned = result.clean()
    keep = mask | (jnp.diff(result.t) > 0)
    assert jnp.array_equal(cleaned.reaction_weights, result.reaction_weights[keep])
    assert thermo.schnakenberg_epr(network, cleaned) == pytest.approx(
        thermo.entropy_production_rate(network, result)
    )


# --------------------------------------------------------------------------- #
# Reverse-reaction pairing (structural primitive)
# --------------------------------------------------------------------------- #
def test_reverse_reaction_index_pairs_forward_and_reverse():
    net = _driven_cycle()
    # species sorted -> A,B,C; reactions in construction order.
    assert list(net.reverse_reaction_index) == [1, 0, 3, 2, 5, 4]
    assert net.has_reverse_channels


def test_reverse_reaction_index_marks_irreversible():
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=1.0)),
            stx.Reaction('B -> A', stx.kinetics.MassAction(k=1.0)),
            stx.Reaction('0 -> A', stx.kinetics.MassAction(k=1.0), name='synth'),
        ]
    )
    assert list(net.reverse_reaction_index) == [1, 0, -1]
    assert not net.has_reverse_channels
    missing = net._reactions_missing_reverse()
    assert len(missing) == 1 and 'synth' in missing[0]


def test_self_reverse_reaction_has_no_partner():
    # A -> A has a signature that equals its own swap but must not pair with itself.
    net = stx.ReactionNetwork([stx.Reaction('A -> A', stx.kinetics.MassAction(k=1.0))])
    assert list(net.reverse_reaction_index) == [-1]


def test_to_latex_still_pairs_reversible_reactions():
    net = _driven_cycle()
    latex = net.to_latex()
    # Three reversible pairs -> three leftrightarrow lines, no rightarrow.
    assert latex.count(r'\leftrightarrow') == 3
    assert r'\rightarrow' not in latex

    net_irr = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=1.0)),
            stx.Reaction('B -> A', stx.kinetics.MassAction(k=1.0)),
            stx.Reaction('0 -> A', stx.kinetics.MassAction(k=1.0)),
        ]
    )
    latex_irr = net_irr.to_latex()
    assert latex_irr.count(r'\leftrightarrow') == 1
    assert latex_irr.count(r'\rightarrow') == 1


# --------------------------------------------------------------------------- #
# Entropy production physics
# --------------------------------------------------------------------------- #
def test_detailed_balance_has_zero_entropy_production_rate():
    kf, kr = 2.0, 1.0
    net = _reversible_pair(kf, kr)
    n = 300.0
    a_eq = n * kr / (kf + kr)
    x0 = jnp.array([a_eq, n - a_eq])  # start at equilibrium
    keys = jax.random.split(jax.random.PRNGKey(0), 128)

    def epr(key):
        return thermo.entropy_production_rate(net, _simulate(net, x0, key, T=10.0))

    mean_epr = jnp.mean(eqx.filter_vmap(epr)(keys))
    assert jnp.abs(mean_epr) < 0.5  # ~0 up to sampling noise


def test_low_copy_driven_cycle_epr_matches_schnakenberg():
    # Regression: channel-aggregated current times a separately averaged
    # same-state affinity gives the wrong answer at low copy number (about
    # log(2) / 3 for this system). The edge-resolved jump estimator gives log(2).
    net = _driven_cycle()
    x0 = jnp.array([1.0, 0.0, 0.0])
    keys = jax.random.split(jax.random.PRNGKey(1), 128)

    def both(key):
        res = _simulate(net, x0, key, T=50.0, max_steps=500)
        return (
            thermo.entropy_production_rate(net, res),
            thermo.schnakenberg_epr(net, res),
        )

    medium, schnak = eqx.filter_vmap(both)(keys)
    mean_medium, mean_schnak = jnp.mean(medium), jnp.mean(schnak)

    assert jnp.allclose(medium, schnak, rtol=2e-5, atol=1e-6)
    assert jnp.abs(mean_medium - jnp.log(2.0)) < 0.08
    assert jnp.abs(mean_schnak - jnp.log(2.0)) < 0.08


def test_low_copy_edge_affinity_uses_post_jump_reverse_propensity():
    net = _driven_cycle()
    res = _simulate(
        net,
        jnp.array([1.0, 0.0, 0.0]),
        jax.random.PRNGKey(21),
        T=10.0,
        max_steps=100,
    )

    edge_affinity = thermo.affinities(net, res, reduce='none')
    rows = jnp.arange(res.reactions.shape[0])
    mask = res.reactions >= 0
    safe_reactions = jnp.maximum(res.reactions, 0)
    realized = edge_affinity[rows, safe_reactions]
    medium_increments = thermo.entropy_production(net, res, per_step=True)

    assert jnp.allclose(realized, medium_increments)
    assert jnp.allclose(jnp.abs(realized[mask]), jnp.log(2.0), rtol=1e-5, atol=1e-5)


def test_entropy_production_per_step_sums_to_total():
    net = _reversible_pair()
    x0 = jnp.array([40.0, 60.0])
    res = _simulate(net, x0, jax.random.PRNGKey(2), T=3.0).clean()
    per_step = thermo.entropy_production(net, res, per_step=True)
    total = thermo.entropy_production(net, res)
    assert per_step.shape == res.reactions.shape
    assert jnp.allclose(jnp.sum(per_step), total)


# --------------------------------------------------------------------------- #
# Currents and affinities
# --------------------------------------------------------------------------- #
def test_reaction_current_gradient_with_saved_weights():
    keys = jax.random.split(jax.random.key(4), 32)

    def loss(theta):
        network = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(theta, jnp.exp)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(1.0)),
            ]
        )
        solver = stx.DifferentiableDirect(reaction_grad='reinmax')
        results = eqx.filter_vmap(
            lambda key: stx.stochsimsolve(
                key,
                network,
                jnp.array([1.0]),
                T=100.0,
                max_steps=1,
                solver=solver,
                save_reaction_weights=True,
            )
        )(keys)
        currents = eqx.filter_vmap(
            lambda result: thermo.reaction_currents(
                network, result, normalize_by_time=False
            )
        )(results)
        birth = results.reactions[:, 0] == 0
        # At theta = log(2), integrate the conditional derivatives over both
        # outcomes using the exact probabilities, held fixed in this gradient.
        mean = (2 / 3) * jnp.where(birth, currents[:, 0], 0.0).sum() / birth.sum()
        mean += (1 / 3) * jnp.where(birth, 0.0, currents[:, 0]).sum() / (~birth).sum()
        return mean, (currents, birth)

    (value, (currents, birth)), grad = eqx.filter_jit(
        eqx.filter_value_and_grad(loss, has_aux=True)
    )(jnp.log(2.0))
    assert birth.any() and (~birth).any()
    assert jnp.array_equal(currents[:, 0], jnp.where(birth, 1, -1))
    assert jnp.array_equal(currents[:, 0], -currents[:, 1])
    assert value == pytest.approx(1 / 3)
    # The exact one-event mean is 2 * sigmoid(theta) - 1.
    assert grad == pytest.approx(4 / 9, abs=1e-6)


def test_reaction_currents_are_antisymmetric_across_pairs():
    net = _driven_cycle()
    x0 = jnp.array([100.0, 100.0, 100.0])
    res = _simulate(net, x0, jax.random.PRNGKey(3), T=15.0)
    currents = thermo.reaction_currents(net, res)
    # Each pair (rho, rho_bar) carries equal-and-opposite net current.
    assert jnp.allclose(currents[0], -currents[1])
    assert jnp.allclose(currents[2], -currents[3])
    assert jnp.allclose(currents[4], -currents[5])


def test_rate_normalization_uses_full_observation_window():
    net = _reversible_pair(kf=2e-6, kr=1e-6)
    res = _simulate(
        net,
        jnp.array([1.0, 0.0]),
        jax.random.PRNGKey(22),
        T=2.0,
        max_steps=8,
        solver=stx.DirectMethod(),
    )

    assert jnp.all(res.reactions < 0)
    assert jnp.allclose(res.t[-1] - res.t[0], 2.0)
    assert jnp.allclose(thermo.reaction_currents(net, res), jnp.zeros(2))
    assert jnp.allclose(thermo.entropy_production_rate(net, res), 0.0)
    time_average_affinity = thermo.affinities(net, res, reduce='time_average')
    assert jnp.allclose(time_average_affinity[0], jnp.log(2.0))


def test_edge_affinities_reductions():
    net = _reversible_pair(2.0, 1.0)
    x0 = jnp.array([80.0, 20.0])
    res = _simulate(net, x0, jax.random.PRNGKey(4), T=4.0)

    none = thermo.affinities(net, res, reduce='none')
    mean = thermo.affinities(net, res, reduce='mean')
    tavg = thermo.affinities(net, res, reduce='time_average')
    assert none.shape == (res.reactions.shape[0], net.n_reactions)
    assert mean.shape == (net.n_reactions,)
    assert tavg.shape == (net.n_reactions,)
    assert jnp.all(jnp.isfinite(mean))
    assert jnp.all(jnp.isfinite(tavg))


def test_affinities_rejects_bad_reduce():
    net = _reversible_pair()
    res = _simulate(net, jnp.array([40.0, 60.0]), jax.random.PRNGKey(5), T=2.0)
    with pytest.raises(ValueError, match='reduce must be one of'):
        thermo.affinities(net, res, reduce='sum')


# --------------------------------------------------------------------------- #
# Differentiability, JIT, vmap
# --------------------------------------------------------------------------- #
def test_entropy_production_rate_is_differentiable_under_jit():
    net = _reversible_pair(2.0, 1.0, transform=jnp.exp)
    x0 = jnp.array([70.0, 30.0])

    @eqx.filter_jit
    def loss(network, key):
        res = _simulate(network, x0, key, T=5.0, solver=stx.DifferentiableDirect())
        return thermo.entropy_production_rate(network, res)

    value, grads = eqx.filter_value_and_grad(loss)(net, jax.random.PRNGKey(6))
    grad_k = grads.reactions[0].kinetics.k
    assert jnp.isfinite(value)
    assert jnp.isfinite(grad_k)
    assert jnp.abs(grad_k) > 1e-6  # gradient actually flows through the rate


# --------------------------------------------------------------------------- #
# Error handling and edge cases
# --------------------------------------------------------------------------- #
def test_missing_reverse_raises_by_default():
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=1.0), name='decay'),
        ]
    )
    res = _simulate(net, jnp.array([50.0, 0.0]), jax.random.PRNGKey(7), T=2.0)
    with pytest.raises(ValueError, match='reverse channel'):
        thermo.entropy_production(net, res)


def test_missing_reverse_gives_inf_when_allowed():
    net = stx.ReactionNetwork([stx.Reaction('A -> B', stx.kinetics.MassAction(k=1.0))])
    res = _simulate(net, jnp.array([50.0, 0.0]), jax.random.PRNGKey(8), T=2.0)
    ep = thermo.entropy_production(net, res, require_reversible=False)
    assert jnp.isinf(ep)


def test_zero_reverse_propensity_gives_inf():
    net = _reversible_pair(kf=1.0, kr=0.0)
    res = _simulate(
        net,
        jnp.array([1.0, 0.0]),
        jax.random.PRNGKey(1),
        T=10.0,
        max_steps=4,
        solver=stx.DirectMethod(),
    )

    assert res.reactions[0] == 0
    assert jnp.isinf(thermo.entropy_production(net, res))
    edge_affinity = thermo.affinities(net, res, reduce='none')
    assert jnp.isinf(edge_affinity[0, 0])


def test_missing_reactions_record_raises():
    net = _reversible_pair()
    res = _simulate(
        net,
        jnp.array([40.0, 60.0]),
        jax.random.PRNGKey(9),
        T=2.0,
        save_trajectory=False,
    )
    assert res.reactions is None
    with pytest.raises(ValueError, match='save_trajectory'):
        thermo.entropy_production(net, res)


# --------------------------------------------------------------------------- #
# Stored-propensity reuse
# --------------------------------------------------------------------------- #
def test_stored_propensities_match_recompute():
    net = _reversible_pair(2.0, 1.0)
    x0 = jnp.array([60.0, 40.0])
    res = _simulate(net, x0, jax.random.PRNGKey(10), T=4.0).clean()

    recomputed = thermo.entropy_production(net, res, use_stored_propensities=False)
    reused = thermo.entropy_production(net, res, use_stored_propensities=True)
    assert jnp.allclose(recomputed, reused, rtol=1e-5, atol=1e-5)


def test_stored_propensities_match_recompute_uncleaned():
    # Regression: stored propensities are zeroed on padded steps, which must not
    # corrupt the last valid jump's reverse term on an uncleaned trajectory.
    net = _reversible_pair(2.0, 1.0)
    x0 = jnp.array([60.0, 40.0])
    res = _simulate(net, x0, jax.random.PRNGKey(20), T=4.0)  # NOT cleaned -> padded
    assert bool(jnp.any(res.reactions < 0))  # padding present

    recomputed = thermo.entropy_production(net, res, use_stored_propensities=False)
    reused = thermo.entropy_production(net, res, use_stored_propensities=True)
    assert jnp.allclose(recomputed, reused, rtol=1e-5, atol=1e-5)


def test_stored_propensities_requires_saved_propensities():
    net = _reversible_pair()
    res = _simulate(
        net,
        jnp.array([40.0, 60.0]),
        jax.random.PRNGKey(11),
        T=2.0,
        save_propensities=False,
    )
    assert res.propensities is None
    with pytest.raises(ValueError, match='save_propensities'):
        thermo.entropy_production(net, res, use_stored_propensities=True)


def test_log_prob_stored_propensities_match_recompute():
    net = _reversible_pair(2.0, 1.0)
    res = _simulate(net, jnp.array([60.0, 40.0]), jax.random.PRNGKey(12), T=3.0).clean()
    recomputed = net.log_prob(res)
    reused = net.log_prob(res, use_stored_propensities=True)
    assert jnp.allclose(recomputed, reused, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# Total entropy production and TUR bounds
# --------------------------------------------------------------------------- #
def test_total_entropy_production_uses_requested_interval():
    net = _reversible_pair(3.0, 1.0)
    x0 = jnp.array([80.0, 20.0])  # start away from equilibrium
    keys = jax.random.split(jax.random.PRNGKey(13), 64)
    results = eqx.filter_vmap(lambda k: _simulate(net, x0, k, T=6.0, max_steps=2000))(
        keys
    )

    t_initial, t_final = 0.5, 5.5
    kwargs = {'n_grid_points': 40, 'min_max_vals': (0.0, 100.0)}
    total = thermo.total_entropy_production(
        net, results, 'A', t_initial, t_final, **kwargs
    )

    def interval_medium(single_results):
        increments = thermo.entropy_production(net, single_results, per_step=True)
        event_times = single_results.t[1:]
        mask = (
            (single_results.reactions >= 0)
            & (event_times > t_initial)
            & (event_times <= t_final)
        )
        return jnp.sum(jnp.where(mask, increments, 0.0))

    mean_medium = jnp.mean(eqx.filter_vmap(interval_medium)(results))
    delta_system = thermo.system_entropy(
        results, ('A', t_final), **kwargs
    ) - thermo.system_entropy(results, ('A', t_initial), **kwargs)

    assert jnp.isfinite(total)
    assert jnp.allclose(total, mean_medium + delta_system)


def test_tur_bound_is_below_realized_entropy_production():
    net = _driven_cycle()
    x0 = jnp.array([100.0, 100.0, 100.0])
    keys = jax.random.split(jax.random.PRNGKey(14), 128)

    def per_traj(key):
        res = _simulate(net, x0, key, T=10.0)
        # integrated current through the first pair over the window
        current = thermo.reaction_currents(net, res, normalize_by_time=False)[0]
        ep = thermo.entropy_production(net, res)
        return current, ep

    currents, eps = eqx.filter_vmap(per_traj)(keys)
    bound = thermo.tur_bound(jnp.mean(currents), jnp.var(currents))
    q = thermo.thermodynamic_efficiency(
        jnp.mean(currents), jnp.var(currents), jnp.mean(eps)
    )
    assert bound <= jnp.mean(eps) + 1e-6
    assert q <= 1.0 + 1e-6


# --------------------------------------------------------------------------- #
# Regression tests for mathematical correctness and edge cases
# --------------------------------------------------------------------------- #
def test_reevaluating_with_different_network_uses_passed_network_by_default():
    net_a = _reversible_pair(2.0, 1.0)
    res_a = _simulate(net_a, jnp.array([20.0, 10.0]), jax.random.key(30), T=2.0)

    net_b = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=jnp.array(10.0))),
            stx.Reaction('B -> A', stx.kinetics.MassAction(k=jnp.array(1.0))),
        ]
    )
    ep_default = thermo.entropy_production(net_b, res_a)
    ep_recomp = thermo.entropy_production(net_b, res_a, use_stored_propensities=False)
    assert jnp.allclose(ep_default, ep_recomp)

    # Exact derivative of sum_i log(a_fwd / a_rev) w.r.t. k_fwd is (#fwd - #rev) / k_fwd.
    net_counts = thermo.reaction_currents(net_b, res_a, normalize_by_time=False)
    grads = eqx.filter_grad(lambda n: thermo.entropy_production(n, res_a))(net_b)
    assert float(grads.reactions[0].kinetics.k) == pytest.approx(
        float(net_counts[0]) / 10.0, abs=1e-5
    )
    assert float(grads.reactions[1].kinetics.k) == pytest.approx(
        float(net_counts[1]) / 1.0, abs=1e-5
    )

    # Affinities also differentiate through both forward and reverse rates by default.
    aff_grads = eqx.filter_grad(
        lambda n: thermo.affinities(n, res_a, reduce='mean')[0]
    )(net_b)
    assert float(aff_grads.reactions[0].kinetics.k) > 0.0
    assert float(aff_grads.reactions[1].kinetics.k) < 0.0


def test_absorbing_initial_state_returns_zero_rates_and_finite_grads():
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=jnp.array(2.0))),
            stx.Reaction('B -> A', stx.kinetics.MassAction(k=jnp.array(1.0))),
        ]
    )
    res = _simulate(net, jnp.array([0.0, 0.0]), jax.random.key(31), T=5.0, max_steps=10)
    assert float(res.t[-1] - res.t[0]) == 0.0
    assert float(thermo.entropy_production_rate(net, res)) == 0.0
    assert float(thermo.schnakenberg_epr(net, res)) == 0.0
    assert jnp.allclose(thermo.reaction_currents(net, res), jnp.zeros(2))

    grads = eqx.filter_grad(lambda n: thermo.entropy_production_rate(n, res))(net)
    assert jnp.all(jnp.isfinite(grads.reactions[0].kinetics.k))
    assert jnp.all(jnp.isfinite(grads.reactions[1].kinetics.k))


def test_rejects_approximate_solver_and_batched_inputs():
    net = _reversible_pair()
    res_tau = _simulate(
        net,
        jnp.array([50.0, 50.0]),
        jax.random.key(32),
        T=1.0,
        max_steps=10,
        solver=stx.TauLeaping(),
    )
    with pytest.raises(ValueError, match='1D integer reaction indices'):
        thermo.entropy_production(net, res_tau)
    with pytest.raises(ValueError, match='1D integer reaction indices'):
        thermo.reaction_currents(net, res_tau)
    with pytest.raises(ValueError, match='1D integer reaction indices'):
        thermo.affinities(net, res_tau)

    keys = jax.random.split(jax.random.key(33), 4)
    batch = eqx.filter_vmap(
        lambda k: _simulate(net, jnp.array([10.0, 10.0]), k, T=1.0, max_steps=20)
    )(keys)
    with pytest.raises(ValueError, match='1D integer reaction indices'):
        thermo.entropy_production(net, batch)

    single = batch[0]
    with pytest.raises(ValueError, match='batched exact-solver'):
        thermo.total_entropy_production(net, single, 'A', 0.0, 1.0)


def test_time_dependent_equilibrium_protocol_has_zero_affinity_and_ep():
    class TimeDepKinetics(stx.kinetics.AbstractKinetics):
        k: float
        omega: float

        def __init__(self, k, omega=2.0):
            self.k = k
            self.omega = omega
            self._requires_species = ()

        def propensity_fn(self, x, reactants, t=None, volume=1.0):
            rate = self.k * (1.0 + 0.5 * jnp.sin(self.omega * t))
            return rate * jnp.prod(jnp.where(reactants > 0, x, 1.0))

        def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
            return self.propensity_fn(x, reactants, t, volume)

    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', TimeDepKinetics(1.0)),
            stx.Reaction('B -> A', TimeDepKinetics(1.0)),
        ]
    )
    res = _simulate(net, jnp.array([1.0, 0.0]), jax.random.key(34), T=5.0, max_steps=30)
    assert jnp.any(res.reactions >= 0)
    assert jnp.allclose(thermo.affinities(net, res, reduce='none'), 0.0, atol=1e-6)
    assert jnp.allclose(thermo.entropy_production(net, res), 0.0, atol=1e-6)


def test_controller_trajectory_entropy_production():
    net = _reversible_pair(2.0, 1.0)
    ctrl = stx.controllers.Timer('A', jnp.array([0.5]), jnp.array([[50.0]]))
    res = _simulate(
        net,
        jnp.array([10.0, 10.0]),
        jax.random.key(35),
        T=1.0,
        max_steps=100,
        controller=ctrl,
    )
    assert bool(jnp.any(res.reactions == -2))
    ep = thermo.entropy_production(net, res)
    assert jnp.isfinite(ep)
    with pytest.raises(Exception, match='controller interventions'):
        thermo.entropy_production(net, res, use_stored_propensities=True)


def test_zero_reverse_propensity_does_not_poison_other_gradients():
    # Pair 0 has kr = 0 (singular +inf edge); pair 1 is healthy.
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(k=jnp.array(1.0))),
            stx.Reaction('B -> A', stx.kinetics.MassAction(k=jnp.array(0.0))),
            stx.Reaction('C -> D', stx.kinetics.MassAction(k=jnp.array(2.0))),
            stx.Reaction('D -> C', stx.kinetics.MassAction(k=jnp.array(1.0))),
        ]
    )
    res = _simulate(
        net, jnp.array([1.0, 0.0, 5.0, 5.0]), jax.random.key(36), T=2.0, max_steps=30
    )
    assert bool(jnp.any(res.reactions == 0))
    healthy_step = int(jnp.argmax((res.reactions == 2) | (res.reactions == 3)))

    ep_grads = eqx.filter_grad(
        lambda n: thermo.entropy_production(n, res, per_step=True)[healthy_step]
    )(net)
    assert all(jnp.isfinite(r.kinetics.k) for r in ep_grads.reactions)

    for reduce in ('none', 'mean', 'time_average'):
        aff_grads = eqx.filter_grad(
            lambda n, red=reduce: jnp.sum(thermo.affinities(n, res, reduce=red)[..., 2])
        )(net)
        assert all(jnp.isfinite(r.kinetics.k) for r in aff_grads.reactions)


def test_schnakenberg_epr_matches_entropy_production_rate_gradients():
    def make_net(theta):
        return stx.ReactionNetwork(
            [
                stx.Reaction('A -> B', stx.kinetics.MassAction(theta, jnp.exp)),
                stx.Reaction('B -> A', stx.kinetics.MassAction(1.0)),
            ]
        )

    for save_weights in (False, True):

        def loss_epr(theta, sw=save_weights):
            net = make_net(theta)
            res = stx.stochsimsolve(
                jax.random.key(37),
                net,
                jnp.array([5.0, 5.0]),
                T=2.0,
                max_steps=50,
                solver=stx.DifferentiableDirect(reaction_grad='reinmax'),
                save_reaction_weights=sw,
            )
            return thermo.entropy_production_rate(net, res)

        def loss_sch(theta, sw=save_weights):
            net = make_net(theta)
            res = stx.stochsimsolve(
                jax.random.key(37),
                net,
                jnp.array([5.0, 5.0]),
                T=2.0,
                max_steps=50,
                solver=stx.DifferentiableDirect(reaction_grad='reinmax'),
                save_reaction_weights=sw,
            )
            return thermo.schnakenberg_epr(net, res)

        th = jnp.log(2.0)
        v_epr, g_epr = eqx.filter_value_and_grad(loss_epr)(th)
        v_sch, g_sch = eqx.filter_value_and_grad(loss_sch)(th)
        assert jnp.allclose(v_epr, v_sch)
        assert jnp.allclose(g_epr, g_sch)


def test_max_steps_limited_rate_differentiates_through_elapsed_time():
    # Uniform rate scaling c -> c * k scales steady-state EPR linearly in c.
    def loss(scale):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('A -> B', stx.kinetics.MassAction(2.0 * scale)),
                stx.Reaction('B -> A', stx.kinetics.MassAction(1.0 * scale)),
                stx.Reaction('B -> C', stx.kinetics.MassAction(2.0 * scale)),
                stx.Reaction('C -> B', stx.kinetics.MassAction(1.0 * scale)),
                stx.Reaction('C -> A', stx.kinetics.MassAction(2.0 * scale)),
                stx.Reaction('A -> C', stx.kinetics.MassAction(1.0 * scale)),
            ]
        )
        res = stx.stochsimsolve(
            jax.random.key(38),
            net,
            jnp.array([1.0, 0.0, 0.0]),
            T=1e6,
            max_steps=20,
            solver=stx.DifferentiableDirect(reaction_grad='reinmax'),
            save_reaction_weights=True,
        )
        return thermo.entropy_production_rate(net, res)

    val, grad = eqx.filter_value_and_grad(loss)(jnp.array(1.0))
    assert float(val) != 0.0
    assert float(grad) == pytest.approx(float(val), rel=1e-5)


def test_total_entropy_production_without_stored_propensities_and_invalid_window():
    net = _reversible_pair(2.0, 1.0)
    keys = jax.random.split(jax.random.key(39), 8)
    results = eqx.filter_vmap(
        lambda k: _simulate(
            net,
            jnp.array([10.0, 10.0]),
            k,
            T=2.0,
            max_steps=200,
            save_propensities=False,
        )
    )(keys)

    total = thermo.total_entropy_production(
        net,
        results,
        'A',
        0.2,
        1.8,
        n_grid_points=21,
        min_max_vals=(0.0, 20.0),
        time_kernel_bw=0,
    )
    assert jnp.isfinite(total)

    with pytest.raises(Exception, match='greater than or equal to t_initial'):
        thermo.total_entropy_production(
            net,
            results,
            'A',
            1.8,
            0.2,
            n_grid_points=21,
            min_max_vals=(0.0, 20.0),
            time_kernel_bw=0,
        )


def test_heterogeneous_kinetics_affinities_and_surrogate_gradients():
    def loss(theta):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.Constant(theta, transform=jnp.exp)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(1.0)),
            ]
        )
        res = stx.stochsimsolve(
            jax.random.key(40),
            net,
            jnp.array([2.0]),
            T=3.0,
            max_steps=40,
            solver=stx.DifferentiableDirect(reaction_grad='reinmax'),
            save_reaction_weights=True,
        )
        aff = thermo.affinities(net, res, reduce='time_average')
        ep = thermo.entropy_production(net, res)
        return ep + jnp.sum(aff)

    val, grad = eqx.filter_value_and_grad(loss)(jnp.log(2.0))
    assert jnp.isfinite(val)
    assert jnp.isfinite(grad)


def test_ambiguous_parallel_reverse_pairing_warns():
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(2.0), name='fwd1'),
            stx.Reaction('A -> B', stx.kinetics.MassAction(3.0), name='fwd2'),
            stx.Reaction('B -> A', stx.kinetics.MassAction(1.0), name='rev1'),
            stx.Reaction('B -> A', stx.kinetics.MassAction(1.0), name='rev2'),
        ]
    )
    res = _simulate(net, jnp.array([5.0, 5.0]), jax.random.key(41), T=1.0, max_steps=20)
    with pytest.warns(UserWarning, match='identical'):
        thermo.entropy_production(net, res)


def test_elementary_order2_bimolecular_catalyst_and_trainable_volume():
    # Exercises all four elementary kinds (0, 1, 2, 3) plus catalyst and volume.
    def make_net(vol):
        return stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(2.0)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(0.5)),
                stx.Reaction('2 A -> B', stx.kinetics.MassAction(1.5)),
                stx.Reaction('B -> 2 A', stx.kinetics.MassAction(0.8)),
                stx.Reaction('A + B -> C', stx.kinetics.MassAction(1.2)),
                stx.Reaction('C -> A + B', stx.kinetics.MassAction(0.9)),
                stx.Reaction('A + E -> B + E', stx.kinetics.MassAction(0.7)),
                stx.Reaction('B + E -> A + E', stx.kinetics.MassAction(0.6)),
            ],
            volume=vol,
        )

    vol = jnp.array(2.5)
    net = make_net(vol)
    assert net._massaction_elementary_order2
    x0 = jnp.array([6.0, 4.0, 3.0, 2.0])  # A, B, C, E
    res = _simulate(net, x0, jax.random.key(42), T=2.0, max_steps=60)

    ep_recomp = thermo.entropy_production(net, res, use_stored_propensities=False)
    ep_stored = thermo.entropy_production(net, res, use_stored_propensities=True)
    assert jnp.allclose(ep_recomp, ep_stored, rtol=1e-5, atol=1e-5)

    aff = thermo.affinities(net, res, reduce='none')
    rows = jnp.arange(res.reactions.shape[0])
    realized = aff[rows, jnp.maximum(res.reactions, 0)]
    per_step = thermo.entropy_production(net, res, per_step=True)
    assert jnp.allclose(realized, per_step, rtol=1e-5, atol=1e-5)

    # Differentiating through trainable volume gives finite gradients.
    def loss_vol(v):
        n = make_net(v)
        return thermo.entropy_production(n, res) + jnp.sum(
            thermo.affinities(n, res, reduce='mean')
        )

    val, grad_v = eqx.filter_value_and_grad(loss_vol)(vol)
    assert jnp.isfinite(val)
    assert jnp.isfinite(grad_v)


@pytest.mark.parametrize(
    'rxns,x0',
    [
        # Trimolecular: _massaction_fast_low_order2=True, _massaction_elementary_order2=False
        (
            [
                stx.Reaction('A + B + C -> D', stx.kinetics.MassAction(1.2)),
                stx.Reaction('D -> A + B + C', stx.kinetics.MassAction(0.8)),
            ],
            jnp.array([4.0, 4.0, 4.0, 3.0]),
        ),
        # Cubic: generic mass_action_propensity path
        (
            [
                stx.Reaction('3 A -> B', stx.kinetics.MassAction(0.5)),
                stx.Reaction('B -> 3 A', stx.kinetics.MassAction(1.0)),
            ],
            jnp.array([6.0, 3.0]),
        ),
    ],
)
def test_higher_order_mass_action_paths_match_stored(rxns, x0):
    net = stx.ReactionNetwork(rxns, volume=2.0)
    assert not net._massaction_elementary_order2
    res = _simulate(net, x0, jax.random.key(43), T=1.0, max_steps=40)

    ep_recomp = thermo.entropy_production(net, res, use_stored_propensities=False)
    ep_stored = thermo.entropy_production(net, res, use_stored_propensities=True)
    assert jnp.allclose(ep_recomp, ep_stored, rtol=1e-5, atol=1e-5)

    aff = thermo.affinities(net, res, reduce='none')
    rows = jnp.arange(res.reactions.shape[0])
    realized = aff[rows, jnp.maximum(res.reactions, 0)]
    per_step = thermo.entropy_production(net, res, per_step=True)
    assert jnp.allclose(realized, per_step, rtol=1e-5, atol=1e-5)


def test_stgs_direct_reaction_weights_custom_jvp():
    def loss(theta):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(theta, jnp.exp)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(1.0)),
            ]
        )
        res = stx.stochsimsolve(
            jax.random.key(44),
            net,
            jnp.array([2.0]),
            T=3.0,
            max_steps=30,
            solver=stx.DifferentiableDirect(reaction_grad='stgs'),
            save_reaction_weights=True,
        )
        return (
            thermo.entropy_production_rate(net, res)
            + thermo.reaction_currents(net, res)[0]
        )

    val, grad = eqx.filter_jit(eqx.filter_value_and_grad(loss))(jnp.log(2.0))
    assert jnp.isfinite(val)
    assert jnp.isfinite(grad)
    assert float(jnp.abs(grad)) > 0.0


def test_total_entropy_production_rejects_nonfinite_times():
    net = _reversible_pair(2.0, 1.0)
    keys = jax.random.split(jax.random.key(45), 4)
    results = eqx.filter_vmap(
        lambda k: _simulate(net, jnp.array([10.0, 10.0]), k, T=2.0, max_steps=40)
    )(keys)
    kwargs = {'n_grid_points': 21, 'min_max_vals': (0.0, 20.0)}
    with pytest.raises(Exception, match='t_final must be finite'):
        thermo.total_entropy_production(net, results, 'A', 0.0, jnp.nan, **kwargs)
    with pytest.raises(Exception, match='t_initial must be finite'):
        thermo.total_entropy_production(net, results, 'A', jnp.nan, 1.0, **kwargs)


def test_mismatched_network_reaction_count_raises_value_error():
    net2 = _reversible_pair(2.0, 1.0)
    net4 = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(2.0)),
            stx.Reaction('B -> A', stx.kinetics.MassAction(1.0)),
            stx.Reaction('0 -> A', stx.kinetics.MassAction(0.5)),
            stx.Reaction('A -> 0', stx.kinetics.MassAction(0.5)),
        ]
    )
    res2 = stx.stochsimsolve(
        jax.random.key(46),
        net2,
        jnp.array([5.0, 5.0]),
        T=1.0,
        max_steps=20,
        save_reaction_weights=True,
    )
    with pytest.raises(ValueError, match='reaction_weights'):
        thermo.entropy_production(net4, res2)
    with pytest.raises(ValueError, match='reaction_weights'):
        thermo.reaction_currents(net4, res2)

    res2_now = _simulate(
        net2, jnp.array([5.0, 5.0]), jax.random.key(46), T=1.0, max_steps=20
    )
    with pytest.raises(ValueError, match='propensities'):
        thermo.entropy_production(net4, res2_now, use_stored_propensities=True)
    with pytest.raises(ValueError, match='propensities'):
        thermo.affinities(net4, res2_now, use_stored_propensities=True)
    with pytest.raises(ValueError, match='propensities'):
        net4.log_prob(res2_now, use_stored_propensities=True)


def test_log_prob_stored_propensities_rejects_controller_trajectory():
    net = _reversible_pair(2.0, 1.0)
    ctrl = stx.controllers.Timer('A', jnp.array([0.5]), jnp.array([50.0]))
    res = _simulate(
        net,
        jnp.array([10.0, 10.0]),
        jax.random.key(47),
        T=1.0,
        max_steps=100,
        controller=ctrl,
    )
    assert jnp.isfinite(jnp.sum(net.log_prob(res, use_stored_propensities=False)))
    with pytest.raises(Exception, match='controller interventions'):
        net.log_prob(res, use_stored_propensities=True)


def test_vmap_jit_jvp_over_logits_scale_with_reaction_weights():
    def f_single(scale):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(jnp.log(2.0), jnp.exp)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(1.0)),
            ]
        )
        solver = stx.DifferentiableDirect(logits_scale=scale, reaction_grad='stgs')
        res = stx.stochsimsolve(
            jax.random.key(48),
            net,
            jnp.array([2.0]),
            T=2.0,
            max_steps=15,
            solver=solver,
            save_reaction_weights=True,
        )
        return thermo.entropy_production(net, res)

    scales = jnp.array([1.0, 2.0])
    vals, tangents = eqx.filter_jit(
        lambda s: jax.jvp(jax.vmap(f_single), (s,), (jnp.ones_like(s),))
    )(scales)
    grads = eqx.filter_jit(jax.vmap(jax.grad(f_single)))(scales)
    assert jnp.all(jnp.isfinite(vals))
    assert jnp.allclose(tangents, grads, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('t_window', [(0.0, 5.0), (2.0, 6.0)])
def test_windowed_epr_and_currents_time_kernel_match_exact_gradients(t_window):
    # Symmetric 3-cycle at NESS: exact EPR = (kp - km) * log(kp / km),
    # exact total winding current J_w = kp - km.
    kp0, km0 = 2.0, 1.0
    n_ens = 1024
    keys = jax.random.split(jax.random.key(50), n_ens)
    x0s = jax.nn.one_hot(jnp.arange(n_ens) % 3, 3)

    def simulate(kp, km):
        net = _driven_cycle(kp, km)
        res = eqx.filter_vmap(
            lambda k, x0: stx.stochsimsolve(
                k,
                net,
                x0,
                T=9.0,  # simulate past t_final so both kernel tails have events
                max_steps=140,
                solver=stx.DifferentiableDirect(),
                save_reaction_weights=True,
            )
        )(keys, x0s)
        return net, res

    def loss_epr(params, bw='adaptive'):
        net, res = simulate(params[0], params[1])
        return jnp.mean(
            eqx.filter_vmap(
                lambda r: thermo.entropy_production_rate(
                    net, r, t_window=t_window, time_kernel_bw=bw
                )
            )(res)
        )

    def loss_jw(params, bw='adaptive'):
        net, res = simulate(params[0], params[1])
        curs = eqx.filter_vmap(
            lambda r: thermo.reaction_currents(
                net, r, normalize_by_time=True, t_window=t_window, time_kernel_bw=bw
            )
        )(res)
        return jnp.mean(curs[:, 0] + curs[:, 2] + curs[:, 4])

    p0 = jnp.array([kp0, km0])
    val_epr, grad_epr = eqx.filter_jit(eqx.filter_value_and_grad(loss_epr))(p0)
    val_epr_no_tk = eqx.filter_jit(lambda p: loss_epr(p, bw=0))(p0)
    val_jw, grad_jw = eqx.filter_jit(eqx.filter_value_and_grad(loss_jw))(p0)
    val_jw_no_tk = eqx.filter_jit(lambda p: loss_jw(p, bw=0))(p0)

    # Forward values must be identical with and without the time kernel.
    assert jnp.allclose(val_epr, val_epr_no_tk, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(val_jw, val_jw_no_tk, rtol=1e-6, atol=1e-6)

    exact_d_epr = jnp.array(
        [math.log(kp0 / km0) + 1.0 - km0 / kp0, -math.log(kp0 / km0) + 1.0 - kp0 / km0]
    )
    exact_d_jw = jnp.array([1.0, -1.0])
    assert jnp.allclose(grad_epr, exact_d_epr, atol=0.12)
    assert jnp.allclose(grad_jw, exact_d_jw, atol=0.12)

    # Check VJP == JVP parity on a small batch for both EPR and Schnakenberg EPR.
    small_keys = keys[:16]
    small_x0s = x0s[:16]

    def small_sch(params):
        net = _driven_cycle(params[0], params[1])
        res = eqx.filter_vmap(
            lambda k, x0: stx.stochsimsolve(
                k,
                net,
                x0,
                T=9.0,
                max_steps=140,
                solver=stx.DifferentiableDirect(),
                save_reaction_weights=True,
            )
        )(small_keys, small_x0s)
        return jnp.mean(
            eqx.filter_vmap(
                lambda r: thermo.schnakenberg_epr(net, r, t_window=t_window)
            )(res)
        )

    v_vjp, g_vjp = eqx.filter_jit(eqx.filter_value_and_grad(small_sch))(p0)
    v_jvp, t_jvp = eqx.filter_jit(
        lambda p: jax.jvp(small_sch, (p,), (jnp.array([1.0, 0.0]),))
    )(p0)
    assert jnp.allclose(v_vjp, v_jvp)
    assert jnp.allclose(g_vjp[0], t_jvp, rtol=1e-5, atol=1e-5)


def test_windowed_time_kernel_edge_cases():
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(jnp.array(2.0))),
            stx.Reaction('B -> A', stx.kinetics.MassAction(jnp.array(1.0))),
        ]
    )
    res = stx.stochsimsolve(
        jax.random.key(51),
        net,
        jnp.array([5.0, 5.0]),
        T=4.0,
        max_steps=60,
        solver=stx.DifferentiableDirect(),
        save_reaction_weights=True,
    )

    with pytest.raises(ValueError, match='per_step=True'):
        thermo.entropy_production(net, res, per_step=True, t_window=(0.0, 2.0))
    with pytest.raises(ValueError, match="non-negative or 'adaptive'"):
        thermo.entropy_production(net, res, time_kernel_bw='bogus')  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative or 'adaptive'"):
        thermo.reaction_currents(net, res, time_kernel_bw='bogus')  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='t_window must be'):
        thermo.entropy_production(net, res, t_window=(0.0,))  # type: ignore[arg-type]
    with pytest.raises(Exception, match='t_final must be finite'):
        thermo.entropy_production(net, res, t_window=(2.0, 1.0))
    with pytest.raises(Exception, match='t_final must be finite'):
        thermo.reaction_currents(net, res, t_window=(0.0, jnp.nan))

    # Zero-width windows (at t0 and interior) yield 0 with exact 0 gradient.
    for w in ((0.0, 0.0), (1.5, 1.5)):
        val_ep, grad_ep = eqx.filter_value_and_grad(
            lambda n, win=w: thermo.entropy_production(n, res, t_window=win)
        )(net)
        val_cur, grad_cur = eqx.filter_value_and_grad(
            lambda n, win=w: jnp.sum(thermo.reaction_currents(n, res, t_window=win))
        )(net)
        assert float(val_ep) == 0.0
        assert float(val_cur) == 0.0
        assert all(float(r.kinetics.k) == 0.0 for r in grad_ep.reactions)
        assert all(float(r.kinetics.k) == 0.0 for r in grad_cur.reactions)

    # time_kernel_bw=0 works without saved propensities.
    res_noprop = stx.stochsimsolve(
        jax.random.key(51),
        net,
        jnp.array([5.0, 5.0]),
        T=4.0,
        max_steps=60,
        save_propensities=False,
    )
    assert jnp.isfinite(
        thermo.entropy_production_rate(
            net, res_noprop, t_window=(0.5, 2.5), time_kernel_bw=0
        )
    )
    assert jnp.all(
        jnp.isfinite(
            thermo.reaction_currents(
                net, res_noprop, t_window=(0.5, 2.5), time_kernel_bw=0
            )
        )
    )

    # Cleaned 0-step absorbing trajectory works with t_window.
    res_abs_clean = stx.stochsimsolve(
        jax.random.key(52),
        net,
        jnp.array([0.0, 0.0]),
        T=4.0,
        max_steps=10,
        solver=stx.DirectMethod(),
    ).clean()
    assert (
        float(thermo.entropy_production_rate(net, res_abs_clean, t_window=(0.0, 2.0)))
        == 0.0
    )
    assert jnp.allclose(
        thermo.reaction_currents(net, res_abs_clean, t_window=(0.0, 2.0)), jnp.zeros(2)
    )


def test_birth_death_exact_state_function_and_total_ep_gradient():
    # Birth-death 0 <-> A from x0=0: Delta s_env(0 -> n) = n*log(lam) - lgamma(n+1),
    # and Delta S_tot(0 -> t) = mu(t) * (1 - log(mu(t) / lam)).
    k_b0, k_d0, t_final = 3.0, 1.0, 1.5
    keys = jax.random.split(jax.random.key(53), 1024)

    def exact_ds_tot_fn(kb):
        lam = kb / k_d0
        mu = lam * (1.0 - jnp.exp(-k_d0 * t_final))
        return mu * (1.0 - jnp.log(mu / lam))

    exact_val, exact_grad = jax.value_and_grad(exact_ds_tot_fn)(jnp.array(k_b0))

    def loss_total(kb):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(kb)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(k_d0)),
            ]
        )
        res = eqx.filter_vmap(
            lambda k: stx.stochsimsolve(
                k,
                net,
                jnp.array([0.0]),
                T=t_final + 1.5,
                max_steps=80,
                solver=stx.DifferentiableDirect(),
                save_reaction_weights=True,
            )
        )(keys)
        return thermo.total_entropy_production(
            net,
            res,
            'A',
            0.0,
            t_final,
            n_grid_points=21,
            min_max_vals=(0.0, 20.0),
            bw_multiplier=1.5,
        )

    # Pathwise exact state-function identity
    net0 = stx.ReactionNetwork(
        [
            stx.Reaction('0 -> A', stx.kinetics.MassAction(k_b0)),
            stx.Reaction('A -> 0', stx.kinetics.MassAction(k_d0)),
        ]
    )
    res0 = eqx.filter_vmap(
        lambda k: stx.stochsimsolve(
            k,
            net0,
            jnp.array([0.0]),
            T=t_final,
            max_steps=80,
            solver=stx.DirectMethod(),
        )
    )(keys)
    ep_paths = eqx.filter_vmap(lambda r: thermo.entropy_production(net0, r))(res0)
    n_final = res0.x[:, -1, 0]
    exact_paths = n_final * math.log(k_b0 / k_d0) - jax.lax.lgamma(n_final + 1.0)
    assert jnp.allclose(ep_paths, exact_paths, atol=1e-5, rtol=1e-5)

    # Total EP value and gradient (with time kernel on both S_sys and <Delta s_env>)
    val, grad = eqx.filter_jit(eqx.filter_value_and_grad(loss_total))(jnp.array(k_b0))
    assert float(val) == pytest.approx(float(exact_val), abs=0.25)
    assert float(grad) == pytest.approx(float(exact_grad), abs=0.2)


def test_ness_tur_and_ift_match_exact_theory():
    # Exact IFT <exp(-Delta s_env)> = 1 at NESS and exact TUR Q for driven 3-cycle.
    kp, km = 1.4, 1.0
    net = _driven_cycle(kp, km)
    n_ens = 2048
    t_obs = 2.0
    keys = jax.random.split(jax.random.key(54), n_ens)
    x0s = jax.nn.one_hot(jnp.arange(n_ens) % 3, 3)
    res = eqx.filter_vmap(
        lambda k, x0: stx.stochsimsolve(
            k, net, x0, T=t_obs, max_steps=80, solver=stx.DirectMethod()
        )
    )(keys, x0s)
    eps = eqx.filter_vmap(lambda r: thermo.entropy_production(net, r))(res)
    curs = eqx.filter_vmap(
        lambda r: thermo.reaction_currents(net, r, normalize_by_time=False)
    )(res)
    j_wind = curs[:, 0] + curs[:, 2] + curs[:, 4]

    ift = float(jnp.mean(jnp.exp(-eps)))
    assert ift == pytest.approx(1.0, abs=0.05)

    exact_q = 2.0 * (kp - km) / ((kp + km) * math.log(kp / km))
    emp_q = float(
        thermo.thermodynamic_efficiency(
            jnp.mean(j_wind), jnp.var(j_wind, ddof=1), jnp.mean(eps)
        )
    )
    assert emp_q == pytest.approx(exact_q, abs=0.08)


def test_windowed_observables_reject_truncated_and_uncovered_runs():
    net = _reversible_pair(2.0, 1.0)
    # 1. Truncated run: exhausts max_steps well before T=5.0.
    res_trunc = stx.stochsimsolve(
        jax.random.key(60),
        net,
        jnp.array([50.0, 50.0]),
        T=5.0,
        max_steps=10,
        solver=stx.DirectMethod(),
    )
    assert bool(res_trunc.time_overflow)
    assert float(res_trunc.t[-1]) < 1.0

    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.entropy_production(net, res_trunc, t_window=(0.0, 5.0))
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.entropy_production_rate(net, res_trunc, t_window=(0.0, 5.0))
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.schnakenberg_epr(net, res_trunc, t_window=(0.0, 5.0))
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.reaction_currents(net, res_trunc, t_window=(0.0, 5.0))
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.reaction_currents(
            net, res_trunc, normalize_by_time=False, t_window=(0.0, 5.0)
        )

    # Overflow AFTER t_final is still valid for the covered window.
    t_covered = float(res_trunc.t[-1]) * 0.5
    assert jnp.isfinite(
        thermo.entropy_production_rate(net, res_trunc, t_window=(0.0, t_covered))
    )
    assert jnp.all(
        jnp.isfinite(
            thermo.reaction_currents(net, res_trunc, t_window=(0.0, t_covered))
        )
    )

    # 2. Under-simulated run: time_overflow is False, but T < t_final while active.
    res_short = stx.stochsimsolve(
        jax.random.key(61),
        net,
        jnp.array([10.0, 10.0]),
        T=1.0,
        max_steps=200,
        solver=stx.DirectMethod(),
    )
    assert not bool(res_short.time_overflow)
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.entropy_production_rate(net, res_short, t_window=(0.0, 2.0))
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.reaction_currents(net, res_short, t_window=(0.0, 2.0))

    # 3. Window starting before t0.
    res_delayed = stx.stochsimsolve(
        jax.random.key(62),
        net,
        jnp.array([10.0, 10.0]),
        t0=1.0,
        T=3.0,
        max_steps=200,
        solver=stx.DirectMethod(),
    )
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.entropy_production_rate(net, res_delayed, t_window=(0.5, 2.5))
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.reaction_currents(net, res_delayed, t_window=(0.5, 2.5))

    # 4. Batched total_entropy_production rejects truncated runs as well.
    keys = jax.random.split(jax.random.key(63), 4)
    batch_trunc = eqx.filter_vmap(
        lambda k: stx.stochsimsolve(
            k,
            net,
            jnp.array([50.0, 50.0]),
            T=5.0,
            max_steps=10,
            solver=stx.DirectMethod(),
        )
    )(keys)
    with pytest.raises(Exception, match='not covered by the simulated trajectory'):
        thermo.total_entropy_production(
            net,
            batch_trunc,
            'A',
            0.0,
            5.0,
            n_grid_points=21,
            min_max_vals=(0.0, 100.0),
        )


def test_time_averaged_affinity_preserves_dwell_time_gradient():
    # Two-jump max_steps-limited run with DirectMethod keeps reaction choices
    # fixed under small rate perturbations, so AD must match finite differences
    # (which include the dwell-time weighting derivative).
    def aff_two_jumps(kf):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(kf)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(1.0)),
            ]
        )
        res = stx.stochsimsolve(
            jax.random.key(70),
            net,
            jnp.array([1.0]),
            T=100.0,
            max_steps=2,
            solver=stx.DirectMethod(),
        )
        return thermo.affinities(net, res, reduce='time_average')[0]

    kf0 = jnp.array(2.0)
    ad_grad = float(jax.grad(aff_two_jumps)(kf0))
    eps = 1e-4
    fd_grad = float((aff_two_jumps(kf0 + eps) - aff_two_jumps(kf0 - eps)) / (2 * eps))
    assert ad_grad == pytest.approx(fd_grad, rel=1e-3, abs=1e-4)

    # Fixed-horizon run (including the censored terminal dwell).
    def aff_fixed_horizon(kf):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('0 -> A', stx.kinetics.MassAction(kf)),
                stx.Reaction('A -> 0', stx.kinetics.MassAction(1.0)),
            ]
        )
        res = stx.stochsimsolve(
            jax.random.key(71),
            net,
            jnp.array([1.0]),
            T=1.5,
            max_steps=40,
            solver=stx.DirectMethod(),
        )
        return thermo.affinities(net, res, reduce='time_average')[0]

    ad_h = float(jax.grad(aff_fixed_horizon)(kf0))
    fd_h = float(
        (aff_fixed_horizon(kf0 + eps) - aff_fixed_horizon(kf0 - eps)) / (2 * eps)
    )
    assert ad_h == pytest.approx(fd_h, rel=1e-3, abs=1e-4)

    # Singular (+inf) channel must not poison the shared dwell-time gradient
    # of a finite channel when differentiating through stochsimsolve.
    def healthy_channel_with_singular_sibling(kc):
        net = stx.ReactionNetwork(
            [
                stx.Reaction('A -> B', stx.kinetics.MassAction(1.0)),
                stx.Reaction('B -> A', stx.kinetics.MassAction(0.0)),
                stx.Reaction('C -> D', stx.kinetics.MassAction(kc)),
                stx.Reaction('D -> C', stx.kinetics.MassAction(1.0)),
            ]
        )
        res = stx.stochsimsolve(
            jax.random.key(72),
            net,
            jnp.array([1.0, 0.0, 5.0, 5.0]),
            T=1.0,
            max_steps=30,
            solver=stx.DifferentiableDirect(),
        )
        return thermo.affinities(net, res, reduce='time_average')[2]

    val, grad_kc = eqx.filter_value_and_grad(healthy_channel_with_singular_sibling)(
        jnp.array(2.0)
    )
    assert jnp.isfinite(val)
    assert jnp.isfinite(grad_kc)
