import jax
import jax.numpy as jnp
import pytest

import stochastix as stx
from stochastix.controllers import Timer
from stochastix.solvers import SimulationStep


# Mock ReactionNetwork for testing
class MockReactionNetwork:
    def __init__(self, species):
        self._species = species

    @property
    def species(self):
        return self._species


def test_timer_init():
    # Test correct initialization (2D and 1D single-species)
    controller = Timer(
        controlled_species=['S0'],
        time_triggers=[1.0],
        species_at_triggers=jnp.array([[10]]),
    )
    assert controller.controlled_species == ('S0',)
    assert jnp.allclose(controller.time_triggers, jnp.array([1.0]))
    assert jnp.allclose(controller.species_at_triggers, jnp.array([[10.0]]))

    controller_1d = Timer(
        controlled_species='S0',
        time_triggers=[2, 1],
        species_at_triggers=[20, 10],
    )
    # Unsorted triggers are sorted automatically
    assert jnp.allclose(controller_1d.time_triggers, jnp.array([1.0, 2.0]))
    assert jnp.allclose(controller_1d.species_at_triggers, jnp.array([[10.0], [20.0]]))

    # Empty triggers are allowed
    controller_empty = Timer('S0', [], [])
    assert controller_empty.time_triggers.shape == (0,)
    assert controller_empty.species_at_triggers.shape == (0, 1)

    # Test incorrect initialization (mismatched lengths)
    with pytest.raises(ValueError):
        Timer(
            controlled_species=['S0'],
            time_triggers=[1.0, 2.0],
            species_at_triggers=jnp.array([[10]]),
        )

    with pytest.raises(ValueError):
        Timer(
            controlled_species=['S0', 'S1'],
            time_triggers=[1.0],
            species_at_triggers=jnp.array([[10]]),
        )


def test_timer_single_trigger_reverts_cancelled_reaction():
    controller = Timer(
        controlled_species=('S0',),
        time_triggers=[1.0],
        species_at_triggers=jnp.array([[10]]),
    )
    network = MockReactionNetwork(species=['S0', 'S1'])

    x_pre = jnp.array([0.0, 5.0])
    x_proposed = jnp.array([0.0, 4.0])  # Cancelled reaction changed S1
    t_init = 0.0
    a = jnp.array([1.0, 1.0])
    key = None
    state = controller.init(network, t_init, x_pre, a, key=key)

    t = jnp.array(0.9)
    reaction_dt = jnp.array(0.2)
    r = jnp.array(0)

    step_result = SimulationStep(x_proposed, reaction_dt, r, a)
    new_step_result, new_state = controller.step(t, x_pre, step_result, state, key)

    # S0 updated to 10; S1 kept at pre-step value 5 (cancelled reaction reverted!)
    assert jnp.array_equal(new_step_result.x_new, jnp.array([10.0, 5.0]))
    assert new_step_result.dt == pytest.approx(1.0 - float(t))
    assert jnp.all(new_step_result.propensities == 0)
    assert new_step_result.reaction_idx == -2

    trigger_idx, next_trigger_time, species_idx = new_state
    assert trigger_idx == 1
    assert next_trigger_time == jnp.inf
    assert jnp.array_equal(species_idx, jnp.array([0]))


def test_timer_multiple_triggers():
    controller = Timer(
        controlled_species=('S0', 'S1'),
        time_triggers=[1.0, 2.0],
        species_at_triggers=jnp.array([[10, 10], [20, 20]]),
    )

    network = MockReactionNetwork(species=['S0', 'S1'])

    x = jnp.array([0.0, 0.0])
    t_init = 0.0
    a = jnp.array([1.0, 1.0])
    key = None
    state = controller.init(network, t_init, x, a, key=key)

    # First trigger
    t = jnp.array(0.9)
    reaction_dt = jnp.array(0.2)
    r = jnp.array(0)
    step_result = SimulationStep(x + 1.0, reaction_dt, r, a)
    new_step_result, new_state = controller.step(t, x, step_result, state, key)

    assert jnp.array_equal(new_step_result.x_new, jnp.array([10.0, 10.0]))
    assert new_step_result.dt == pytest.approx(1.0 - float(t))

    trigger_idx, next_trigger_time, _species_idx = new_state
    assert trigger_idx == 1
    assert next_trigger_time == 2.0

    # Second trigger
    state = new_state
    x = new_step_result.x_new
    t = jnp.array(1.9)
    step_result = SimulationStep(x + 1.0, reaction_dt, r, a)
    new_step_result, new_state = controller.step(t, x, step_result, state, key)
    assert jnp.array_equal(new_step_result.x_new, jnp.array([20.0, 20.0]))
    assert new_step_result.dt == pytest.approx(2.0 - float(t))

    trigger_idx, next_trigger_time, _species_idx = new_state
    assert trigger_idx == 2
    assert next_trigger_time == jnp.inf


def test_timer_no_trigger():
    controller = Timer(
        controlled_species=['S0'],
        time_triggers=[1.0],
        species_at_triggers=jnp.array([[10]]),
    )
    network = MockReactionNetwork(species=['S0', 'S1'])

    x = jnp.array([0.0, 5.0])
    x_proposed = jnp.array([0.0, 4.0])
    t_init = 0.0
    a = jnp.array([1.0, 1.0])
    key = None
    state = controller.init(network, t_init, x, a, key=key)

    t = jnp.array(0.5)
    reaction_dt = jnp.array(0.2)
    r = jnp.array(0)

    step_result = SimulationStep(x_proposed, reaction_dt, r, a)
    new_step_result, new_state = controller.step(t, x, step_result, state, key)

    assert jnp.array_equal(new_step_result.x_new, x_proposed)
    assert new_step_result.dt == reaction_dt
    assert jnp.array_equal(new_step_result.propensities, a)
    assert new_step_result.reaction_idx == r

    trigger_idx, next_trigger_time, _species_idx = new_state
    assert trigger_idx == 0
    assert next_trigger_time == 1.0


def test_timer_in_stochsimsolve_no_ghost_reaction():
    """Verify Timer does not apply a cancelled future reaction to other species."""
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(10.0)),
            stx.Reaction('C -> 0', stx.kinetics.MassAction(0.0)),
        ]
    )
    timer = Timer('C', jnp.array([0.001]), jnp.array([[5.0]]))
    res = stx.stochsimsolve(
        jax.random.PRNGKey(0),
        net,
        {'A': 10.0, 'B': 0.0, 'C': 0.0},
        T=0.01,
        max_steps=10,
        controller=timer,
    )
    # At the timer step (reactions == -2), C becomes 5 while A and B must stay unchanged
    timer_steps = jnp.where(res.reactions == -2)[0]
    assert len(timer_steps) == 1
    k = int(timer_steps[0])
    assert float(res.t[k + 1]) == pytest.approx(0.001)
    assert float(res.x['C'][k + 1]) == pytest.approx(5.0)
    assert float(res.x['A'][k + 1]) == pytest.approx(float(res.x['A'][k]))
    assert float(res.x['B'][k + 1]) == pytest.approx(float(res.x['B'][k]))


def test_timer_fires_from_zero_propensity_in_stochsimsolve_and_faststochsimsolve():
    """Verify Timer triggers when a0 == 0 before the trigger time."""
    net = stx.ReactionNetwork(
        [
            stx.Reaction('S -> S + P', stx.kinetics.MassAction(5.0)),
        ]
    )
    timer = Timer('S', [1.0], [10.0])
    x0 = {'S': 0.0, 'P': 0.0}

    res = stx.stochsimsolve(
        jax.random.PRNGKey(0), net, x0, T=2.0, max_steps=500, controller=timer
    )
    assert float(res.x['S'][-1]) == pytest.approx(10.0)
    assert float(res.x['P'][-1]) > 0.0
    assert float(res.t[-1]) == pytest.approx(2.0)

    res_fast = stx.faststochsimsolve(
        jax.random.PRNGKey(0), net, x0, T=2.0, max_steps=500, controller=timer
    )
    assert float(res_fast.x['S'][-1]) == pytest.approx(10.0)
    assert float(res_fast.x['P'][-1]) > 0.0
    assert float(res_fast.t[-1]) == pytest.approx(2.0)


def test_timer_with_tau_leaping_past_t0_and_jit():
    """Verify Timer works with TauLeaping, integer triggers, t0 > past trigger, and JIT."""
    net = stx.ReactionNetwork(
        [
            stx.Reaction('A -> B', stx.kinetics.MassAction(1.0)),
            stx.Reaction('C -> 0', stx.kinetics.MassAction(0.0)),
        ]
    )

    @jax.jit
    def run(t_trig, c_val):
        timer = Timer('C', jnp.array([0.5, t_trig]), jnp.array([[1.0], [c_val]]))
        return stx.stochsimsolve(
            jax.random.PRNGKey(0),
            net,
            jnp.array([10.0, 0.0, 0.0]),
            t0=1.0,
            T=3.0,
            max_steps=50,
            solver=stx.TauLeaping(),
            controller=timer,
        ).x[-1, 2]

    # Trigger at 0.5 < t0=1.0 is skipped; trigger at 2.0 sets C = 7.0
    out = run(jnp.array(2.0), jnp.array(7.0))
    assert float(out) == pytest.approx(7.0)
