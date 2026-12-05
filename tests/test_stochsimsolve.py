import collections

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from stochastix import (
    TauLeaping,
    faststochsimsolve,
    pytree_to_state,
    state_to_pytree,
    stochsimsolve,
)
from stochastix.kinetics import MassAction
from stochastix.reaction import Reaction, ReactionNetwork


@pytest.fixture
def simple_network():
    reactions = [
        Reaction('0 -> A', MassAction(k=1.0)),
        Reaction('A -> 0', MassAction(k=0.1)),
        Reaction('0 -> B', MassAction(k=1.0)),
        Reaction('B -> 0', MassAction(k=0.1)),
    ]
    return ReactionNetwork(reactions)


def test_array_input_smoke(simple_network):
    key = jax.random.PRNGKey(0)
    x0 = jnp.array([10, 20])
    res = stochsimsolve(key, simple_network, x0, T=0.5)
    assert isinstance(res.x, jnp.ndarray)
    assert res.x.shape[1] == 2
    assert jnp.allclose(res.x[0], jnp.array([10.0, 20.0]))


def test_clean_preserves_exact_solver_terminal_time(simple_network):
    key = jax.random.PRNGKey(15)
    res = stochsimsolve(key, simple_network, jnp.array([10, 20]), T=0.5, max_steps=32)

    cleaned = res.clean()

    assert cleaned.t[-1] == pytest.approx(0.5)
    assert cleaned.reactions[-1] == -1
    assert jnp.sum(cleaned.reactions < 0) == 1
    assert cleaned.x.shape[0] == cleaned.reactions.shape[0] + 1
    assert jnp.all(jnp.diff(cleaned.t) > 0)


def test_clean_removes_tau_leaping_zero_count_padding():
    network = ReactionNetwork([Reaction('0 -> A', MassAction(k=1.0))])
    res = stochsimsolve(
        jax.random.PRNGKey(16),
        network,
        jnp.array([0]),
        T=0.5,
        max_steps=8,
        solver=TauLeaping(),
    )

    cleaned = res.clean()

    assert cleaned.t.shape == (2,)
    assert cleaned.t[-1] == pytest.approx(0.5)
    assert cleaned.reactions.shape == (1, 1)
    assert jnp.all(cleaned.reactions == 0)
    assert cleaned.x.shape[0] == cleaned.reactions.shape[0] + 1


class SpeciesContainer(eqx.Module):
    A: jnp.ndarray
    B: jnp.ndarray

    def __init__(self, A, B):
        self.A = A
        self.B = B


class SpeciesContainerWithExtra(eqx.Module):
    A: jnp.ndarray
    B: jnp.ndarray
    meta: dict

    def __init__(self, A, B, meta):
        self.A = A
        self.B = B
        self.meta = meta


@pytest.mark.parametrize(
    'x0_input',
    [
        {'A': 10, 'B': 20},
        collections.namedtuple('Species', ['A', 'B'])(A=10, B=20),
        SpeciesContainer(A=10, B=20),
        SpeciesContainerWithExtra(A=10, B=20, meta={'info': 123}),
    ],
)
def test_pytree_roundtrip(simple_network, x0_input):
    key = jax.random.PRNGKey(1)
    res = stochsimsolve(key, simple_network, x0_input, T=0.5)

    # Check structure and content
    if isinstance(x0_input, dict):
        assert isinstance(res.x, dict)
        assert set(res.x.keys()) >= {'A', 'B'}
        assert res.x['A'].shape[0] == res.t.shape[0]
        assert res.x['B'].shape[0] == res.t.shape[0]
        assert float(res.x['A'][0]) == 10.0
        assert float(res.x['B'][0]) == 20.0
    else:
        assert hasattr(res.x, 'A') and hasattr(res.x, 'B')
        assert res.x.A.shape[0] == res.t.shape[0]
        assert res.x.B.shape[0] == res.t.shape[0]
        assert float(res.x.A[0]) == 10.0
        assert float(res.x.B[0]) == 20.0
        if hasattr(x0_input, 'meta'):
            assert hasattr(res.x, 'meta')
            assert res.x.meta == x0_input.meta


@pytest.mark.parametrize(
    'invalid_x0, match_str',
    [
        ({'A': 10}, 'Species B'),
        (jnp.array([1, 2, 3]), 'length must match'),
    ],
)
def test_invalid_inputs(simple_network, invalid_x0, match_str):
    key = jax.random.PRNGKey(2)
    with pytest.raises(ValueError, match=match_str):
        stochsimsolve(key, simple_network, invalid_x0, T=0.5)


def test_single_species_scalar():
    key = jax.random.PRNGKey(3)
    net = ReactionNetwork([Reaction('0 -> A', MassAction(k=1.0))])
    res = stochsimsolve(key, net, x0=10, T=0.5)
    print(res.x)
    assert isinstance(res.x, jnp.ndarray)
    assert res.x.shape[1] == 1
    assert float(res.x[0, 0]) == 10.0


def test_helpers_basic(simple_network):
    # Dict
    x0 = {'A': 3, 'B': 7}
    state = pytree_to_state(x0, simple_network.species)
    assert jnp.allclose(state, jnp.array([3.0, 7.0]))

    traj = jnp.stack([state, state + 1], axis=0)
    x_py = state_to_pytree(x0, simple_network.species, traj)
    assert isinstance(x_py, dict)
    assert jnp.allclose(x_py['A'], jnp.array([3.0, 4.0]))
    assert jnp.allclose(x_py['B'], jnp.array([7.0, 8.0]))

    # Namedtuple
    NT = collections.namedtuple('Species', ['A', 'B'])
    x0_nt = NT(A=5, B=9)
    st = pytree_to_state(x0_nt, simple_network.species)
    assert jnp.allclose(st, jnp.array([5.0, 9.0]))

    traj_nt = jnp.stack([st, st + 2], axis=0)
    x_nt = state_to_pytree(x0_nt, simple_network.species, traj_nt)
    assert hasattr(x_nt, 'A') and hasattr(x_nt, 'B')
    assert jnp.allclose(x_nt.A, jnp.array([5.0, 7.0]))
    assert jnp.allclose(x_nt.B, jnp.array([9.0, 11.0]))


def test_jit_with_pytree(simple_network):
    key = jax.random.PRNGKey(4)
    x0 = {'A': 2, 'B': 4}
    # The stochsimsolve function is already decorated with @eqx.filter_jit.
    # We test that it runs correctly by simply calling it.
    res = stochsimsolve(key, simple_network, x0, T=0.4)
    assert isinstance(res.x, dict)
    assert res.x['A'].shape[0] == res.t.shape[0]


def test_vmap_array_input(simple_network):
    key = jax.random.PRNGKey(5)
    keys = jax.random.split(key, 3)
    x0 = jnp.array([5.0, 6.0])

    fn = lambda k: stochsimsolve(k, simple_network, x0, T=0.3)
    vmapped = eqx.filter_vmap(fn, in_axes=0)
    batched = vmapped(keys)

    assert isinstance(batched.x, jnp.ndarray)
    assert batched.x.shape[0] == 3
    assert batched.x.shape[2] == 2


def test_vmap_pytree_input(simple_network):
    key = jax.random.PRNGKey(6)
    keys = jax.random.split(key, 2)
    x0 = {'A': 1, 'B': 2}

    fn = lambda k: stochsimsolve(k, simple_network, x0, T=0.2)
    vmapped = eqx.filter_vmap(fn, in_axes=0)
    batched = vmapped(keys)

    assert isinstance(batched.x, dict)
    assert batched.x['A'].shape[0] == 2
    assert batched.x['A'].shape[1] == batched.t.shape[1]


def test_save_trajectory_false(simple_network):
    """Test that save_trajectory=False returns only initial and final states."""
    key = jax.random.PRNGKey(7)
    x0 = jnp.array([10, 20])
    res = stochsimsolve(key, simple_network, x0, T=0.5, save_trajectory=False)

    assert isinstance(res.x, jnp.ndarray)
    assert res.x.shape == (2, 2)  # (initial, final) x (A, B)
    assert res.t.shape == (2,)
    assert jnp.allclose(res.x[0], jnp.array([10.0, 20.0]))  # Initial state
    assert res.t[0] == 0.0  # Initial time
    assert res.t[1] > res.t[0]  # Final time > initial time


def test_save_trajectory_false_pytree(simple_network):
    """Test save_trajectory=False with pytree input."""
    key = jax.random.PRNGKey(8)
    x0 = {'A': 10, 'B': 20}
    res = stochsimsolve(key, simple_network, x0, T=0.5, save_trajectory=False)

    assert isinstance(res.x, dict)
    assert res.x['A'].shape == (2,)
    assert res.x['B'].shape == (2,)
    assert res.t.shape == (2,)
    assert float(res.x['A'][0]) == 10.0
    assert float(res.x['B'][0]) == 20.0


def test_save_propensities_false(simple_network):
    """Test that save_propensities=False sets propensities to None."""
    key = jax.random.PRNGKey(9)
    x0 = jnp.array([10, 20])
    res = stochsimsolve(key, simple_network, x0, T=0.5, save_propensities=False)

    assert res.propensities is None
    assert res.x.shape[0] > 2  # Full trajectory still saved
    assert res.t.shape[0] > 2


def test_save_trajectory_and_propensities_false(simple_network):
    """Test both save_trajectory=False and save_propensities=False."""
    key = jax.random.PRNGKey(10)
    x0 = jnp.array([10, 20])
    res = stochsimsolve(
        key,
        simple_network,
        x0,
        T=0.5,
        save_trajectory=False,
        save_propensities=False,
    )

    assert res.x.shape == (2, 2)  # Only initial and final
    assert res.t.shape == (2,)
    assert res.propensities is None
    assert res.reactions is None  # Reactions also None in while_loop mode


def test_save_trajectory_consistency(simple_network):
    """Test that save_trajectory=True and False produce identical final states with same key."""
    key = jax.random.PRNGKey(11)
    x0 = jnp.array([10, 20])

    # Run with full trajectory
    res_full = stochsimsolve(key, simple_network, x0, T=0.5, save_trajectory=True)

    # Run with only initial/final (same key)
    res_final = stochsimsolve(key, simple_network, x0, T=0.5, save_trajectory=False)

    # Final states should be identical
    assert jnp.allclose(res_full.x[-1], res_final.x[-1])
    assert jnp.allclose(res_full.t[-1], res_final.t[-1])

    # Initial states should be identical
    assert jnp.allclose(res_full.x[0], res_final.x[0])
    assert jnp.allclose(res_full.t[0], res_final.t[0])

    # time_overflow should be the same
    assert res_full.time_overflow == res_final.time_overflow


def test_save_trajectory_consistency_pytree(simple_network):
    """Test consistency with pytree inputs."""
    key = jax.random.PRNGKey(12)
    x0 = {'A': 5, 'B': 15}

    # Run with full trajectory
    res_full = stochsimsolve(key, simple_network, x0, T=0.5, save_trajectory=True)

    # Run with only initial/final (same key)
    res_final = stochsimsolve(key, simple_network, x0, T=0.5, save_trajectory=False)

    # Final states should be identical
    if isinstance(res_full.x, dict):
        assert jnp.allclose(res_full.x['A'][-1], res_final.x['A'][-1])
        assert jnp.allclose(res_full.x['B'][-1], res_final.x['B'][-1])
    else:
        assert jnp.allclose(res_full.x[-1], res_final.x[-1])

    assert jnp.allclose(res_full.t[-1], res_final.t[-1])
    assert res_full.time_overflow == res_final.time_overflow


def test_differentiation_with_save_trajectory_false(simple_network):
    """Test that gradients work with save_trajectory=False using differentiable solver."""
    from stochastix.solvers import DifferentiableDirect

    solver = DifferentiableDirect(logits_scale=1.0, exact_fwd=True)

    def simulate_and_loss(k_birth, k_death):
        r_birth = Reaction('0 -> A', MassAction(k=k_birth))
        r_death = Reaction('A -> 0', MassAction(k=k_death))
        network = ReactionNetwork([r_birth, r_death])
        x0 = jnp.array([0.0])
        T = 10.0
        key = jax.random.PRNGKey(42)

        @jax.jit
        def run_sim():
            # Now save_trajectory=False supports differentiation (uses scan)
            results = stochsimsolve(
                key,
                network,
                x0,
                T=T,
                solver=solver,
                max_steps=int(1e4),
                save_trajectory=False,
            )
            return results.x[-1, 0]  # Final state

        final_count = run_sim()
        target_count = 20.0
        return (final_count - target_count) ** 2

    k_birth_initial = 10.0
    k_death_initial = 1.0

    # Test that gradients can be computed
    grad_k_birth = jax.grad(simulate_and_loss, argnums=0)(
        k_birth_initial, k_death_initial
    )
    grad_k_death = jax.grad(simulate_and_loss, argnums=1)(
        k_birth_initial, k_death_initial
    )

    # Gradients should be finite
    assert jnp.isfinite(grad_k_birth)
    assert jnp.isfinite(grad_k_death)
    # Expected signs: increasing birth increases final count (negative grad for loss)
    # increasing death decreases final count (positive grad for loss)
    assert grad_k_birth < 0
    assert grad_k_death > 0


def test_faststochsimsolve(simple_network):
    """Test that faststochsimsolve works correctly."""
    key = jax.random.PRNGKey(13)
    x0 = jnp.array([10, 20])
    res = faststochsimsolve(key, simple_network, x0, T=0.5)

    assert isinstance(res.x, jnp.ndarray)
    assert res.x.shape == (2, 2)  # (initial, final) x (A, B)
    assert res.t.shape == (2,)
    assert jnp.allclose(res.x[0], jnp.array([10.0, 20.0]))  # Initial state
    assert res.t[0] == 0.0  # Initial time
    assert res.t[1] > res.t[0]  # Final time > initial time
    assert res.reactions is None  # Reactions not tracked in while_loop mode


def test_faststochsimsolve_consistency(simple_network):
    """Test that faststochsimsolve produces same results as stochsimsolve with same key."""
    key = jax.random.PRNGKey(14)
    x0 = jnp.array([10, 20])

    # Run with faststochsimsolve (while_loop, stops early)
    res_fast = faststochsimsolve(key, simple_network, x0, T=0.5)

    # Run with stochsimsolve save_trajectory=False (scan, same key)
    res_scan = stochsimsolve(key, simple_network, x0, T=0.5, save_trajectory=False)

    # Final states should be identical (same random sequence)
    assert jnp.allclose(res_fast.x[-1], res_scan.x[-1])
    assert jnp.allclose(res_fast.t[-1], res_scan.t[-1])
    assert jnp.allclose(res_fast.x[0], res_scan.x[0])
    assert jnp.allclose(res_fast.t[0], res_scan.t[0])


def test_faststochsimsolve_no_differentiation(simple_network):
    """Test that faststochsimsolve does not support differentiation."""
    from stochastix.solvers import DifferentiableDirect

    solver = DifferentiableDirect(logits_scale=1.0, exact_fwd=True)

    def simulate_and_loss(k_birth, k_death):
        r_birth = Reaction('0 -> A', MassAction(k=k_birth))
        r_death = Reaction('A -> 0', MassAction(k=k_death))
        network = ReactionNetwork([r_birth, r_death])
        x0 = jnp.array([0.0])
        T = 10.0
        key = jax.random.PRNGKey(42)

        @jax.jit
        def run_sim():
            results = faststochsimsolve(
                key,
                network,
                x0,
                T=T,
                solver=solver,
                max_steps=int(1e4),
            )
            return results.x[-1, 0]  # Final state

        final_count = run_sim()
        target_count = 20.0
        return (final_count - target_count) ** 2

    k_birth_initial = 10.0
    k_death_initial = 1.0

    # Test that gradients cannot be computed (should raise error)
    with pytest.raises(ValueError, match='Reverse-mode differentiation'):
        jax.grad(simulate_and_loss, argnums=0)(k_birth_initial, k_death_initial)


def test_time_overflow_consistent_at_absorbing_final_step():
    """Verify save_propensities=True/False agree when last step reaches absorbing state."""
    net = ReactionNetwork([Reaction('A -> 0', MassAction(k=100.0))])
    key = jax.random.PRNGKey(0)
    r_true = stochsimsolve(
        key, net, jnp.array([1.0]), T=10.0, max_steps=1, save_propensities=True
    )
    r_false = stochsimsolve(
        key, net, jnp.array([1.0]), T=10.0, max_steps=1, save_propensities=False
    )
    assert bool(r_true.time_overflow) is False
    assert bool(r_false.time_overflow) is False


def test_differentiable_solvers_no_nans_on_absorbing_states():
    """Verify all differentiable solver modes pass debug_nans under vmap + grad."""
    from stochastix.solvers import DifferentiableDirect, DifferentiableFirstReaction

    for solver in (
        DifferentiableDirect(reaction_grad='stgs'),
        DifferentiableDirect(reaction_grad='reinmax'),
        DifferentiableFirstReaction(reaction_grad='stgs'),
        DifferentiableFirstReaction(reaction_grad='reinmax'),
    ):
        net_zero = ReactionNetwork(
            [
                Reaction('A -> 0', MassAction(k=1.0)),
                Reaction('A -> A + B', MassAction(k=1.0)),
            ]
        )
        step, _ = solver.step(
            net_zero,
            jnp.array(0.0),
            jnp.array([0.0, 0.0]),
            jnp.array([0.0, 0.0]),
            None,
            key=jax.random.PRNGKey(0),
        )
        assert jnp.all(jnp.isfinite(step.x_new))
        assert not jnp.isnan(step.dt)

        with jax.debug_nans(True):

            def loss(log_k, solver=solver):
                net = ReactionNetwork(
                    [
                        Reaction('A -> 0', MassAction(log_k[0], transform=jnp.exp)),
                        Reaction('A -> A + B', MassAction(log_k[1], transform=jnp.exp)),
                    ]
                )
                keys = jax.random.split(jax.random.PRNGKey(0), 4)
                res = eqx.filter_vmap(
                    lambda k: stochsimsolve(
                        k,
                        net,
                        jnp.array([1.0, 0.0]),
                        T=10.0,
                        max_steps=10,
                        solver=solver,
                    )
                )(keys)
                return res.x.sum() + res.t.sum()

            g = eqx.filter_grad(loss)(jnp.array([0.0, 0.0]))
            assert jnp.all(jnp.isfinite(g))


def test_differentiable_direct_custom_jvp_skips_softmax_forward():
    """Verify exact-forward DifferentiableDirect skips softmax on forward-only calls."""
    from stochastix.solvers import DifferentiableDirect

    net = ReactionNetwork(
        [
            Reaction('0 -> A', MassAction(k=jnp.array(1.0))),
            Reaction('A -> 0', MassAction(k=jnp.array(0.5))),
        ]
    )
    solver = DifferentiableDirect(exact_fwd=True, reaction_grad='stgs')
    x = jnp.array([5.0])
    a = net.propensity_fn(x, 0.0)
    jaxpr = str(
        jax.make_jaxpr(
            lambda a_in: (
                solver.step(
                    net, jnp.array(0.0), x, a_in, None, key=jax.random.PRNGKey(0)
                )[0].x_new
            )
        )(a)
    )
    # Forward-only primal trace should not evaluate exp/softmax for reaction weights
    assert 'exp' not in jaxpr


def test_tau_leaping_respects_tau_min():
    """Verify TauLeaping enforces tau >= tau_min even when 10/a_sum < tau_min."""
    net = ReactionNetwork([Reaction('0 -> A', MassAction(k=1e6))])
    solver = TauLeaping(epsilon=0.03, tau_min=1e-2)
    a = net.propensity_fn(jnp.array([10.0]), 0.0)
    tau = solver._compute_tau(net, jnp.array([10.0]), a)
    assert bool(tau >= jnp.asarray(1e-2, dtype=tau.dtype))


def test_state_utils_numpy_and_pytree_scalar_add():
    """Verify pytree_to_state handles np.ndarray/batch-1 and add_to_state handles scalars."""
    import numpy as np

    from stochastix import add_to_state

    arr = pytree_to_state(np.array([1.0, 2.0]), ('A', 'B'))
    assert jnp.allclose(arr, jnp.array([1.0, 2.0]))

    # Batch size 1 trajectories should not have batch dimension squeezed away
    batched_dict = {'A': jnp.ones((1, 5)), 'B': jnp.zeros((1, 5))}
    flat = pytree_to_state(batched_dict, ('A', 'B'))
    assert flat.shape == (1, 5, 2)

    state = {'A': jnp.array(1.0), 'B': jnp.array(2.0)}
    updated = add_to_state(state, 3.0, species=('A', 'B'))
    assert jnp.isclose(updated['A'], 4.0) and jnp.isclose(updated['B'], 5.0)

    updated_arr = add_to_state(state, jnp.array(3.0), species=('A', 'B'))
    assert jnp.isclose(updated_arr['A'], 4.0) and jnp.isclose(updated_arr['B'], 5.0)


def test_systems_mean_field_and_missing_T():
    """Verify MeanFieldModel dynamic T/saveat_steps and missing T validation."""
    from stochastix import DirectMethod, MeanFieldModel, StochasticModel

    net = ReactionNetwork([Reaction('A -> B', MassAction(k=1.0))])
    assert not issubclass(MeanFieldModel, StochasticModel)

    with pytest.raises(ValueError, match='Final simulation time'):
        StochasticModel(net, DirectMethod(), T=None)(
            jax.random.PRNGKey(0), jnp.array([10.0, 0.0])
        )

    mf = MeanFieldModel(net, T=None, saveat_steps=5)
    with pytest.raises(ValueError, match='Final simulation time'):
        mf(None, jnp.array([10.0, 0.0]))

    sol = mf(None, jnp.array([10.0, 0.0]), T=2.0)
    assert sol.t.shape == (5,)
    assert jnp.isclose(sol.t[-1], 2.0)
    assert jnp.isclose(sol.x[-1, 0], 10.0 * jnp.exp(-2.0), rtol=1e-2)

    # Overriding T at call time must rescale saveat grid
    mf_fixed = MeanFieldModel(net, T=1.0, saveat_steps=5)
    sol2 = mf_fixed(None, jnp.array([10.0, 0.0]), T=4.0)
    assert jnp.isclose(sol2.t[-1], 4.0)


def test_time_overflow_robust_to_fp_precision():
    """Verify FP rounding within a few ULPs of T does not falsely flag time_overflow."""
    from stochastix.solvers import (
        AbstractStochasticSolver,
        DirectMethod,
        SimulationStep,
    )

    class _FixedStepSolver(AbstractStochasticSolver):
        dt_val: float

        def __init__(self, dt_val: float):
            super().__init__(is_exact_solver=True, is_pathwise_differentiable=False)
            self.dt_val = dt_val

        def propensities(self, network, x, t):
            return network.propensity_fn(x, t)

        def _delta_x(self, stoichiometry_matrix, reaction_idx):
            return jnp.asarray(stoichiometry_matrix)[:, reaction_idx]

        def step(self, network, t, x, a, state, *, key):
            r = jnp.array(0, dtype=jnp.int32)
            x_new = x + self._delta_x(network.stoichiometry_matrix, r)
            return (
                SimulationStep(
                    x_new=x_new,
                    dt=jnp.asarray(self.dt_val, dtype=t.dtype),
                    reaction_idx=r,
                    propensities=a,
                ),
                None,
            )

    net = ReactionNetwork([Reaction('0 -> A', MassAction(k=1.0))])
    x0 = jnp.array([0.0])
    key = jax.random.PRNGKey(0)

    # 10 steps of 0.1 in float32 lands ~1-2 ULPs short of 1.0 (or just below 1.0)
    T = 1.0
    eps = float(jnp.finfo(jnp.result_type(float)).eps)
    near_T_step = (T - 2.0 * eps) / 10.0
    solver_near = _FixedStepSolver(near_T_step)

    for fn in (stochsimsolve, faststochsimsolve):
        res_near = fn(key, net, x0, T=T, max_steps=10, solver=solver_near)
        assert bool(res_near.time_overflow) is False

    # Stopping genuinely early (t_final = 0.5 < 1.0) must still flag time_overflow=True
    solver_early = _FixedStepSolver(0.05)
    for fn in (stochsimsolve, faststochsimsolve):
        res_early = fn(key, net, x0, T=T, max_steps=10, solver=solver_early)
        assert bool(res_early.time_overflow) is True

    # Large t0 with small (T - t0) must not suppress genuine time_overflow
    for fn in (stochsimsolve, faststochsimsolve):
        res_large_t0 = fn(
            key,
            net,
            x0,
            t0=1e6,
            T=1e6 + 1.0,
            max_steps=1,
            solver=_FixedStepSolver(0.01),
        )
        assert bool(res_large_t0.time_overflow) is True

    # Infinite horizon T=inf must not produce NaN under debug_nans
    net_abs = ReactionNetwork([Reaction('A -> 0', MassAction(k=1.0))])
    with jax.debug_nans(True):
        for fn in (stochsimsolve, faststochsimsolve):
            res_inf_overflow = fn(
                key, net, x0, T=jnp.inf, max_steps=5, solver=DirectMethod()
            )
            assert bool(res_inf_overflow.time_overflow) is True

            res_inf_abs = fn(
                key,
                net_abs,
                jnp.array([1.0]),
                T=jnp.inf,
                max_steps=5,
                solver=DirectMethod(),
            )
            assert bool(res_inf_abs.time_overflow) is False


def test_review_edge_cases_scalar_state_stgs_scale_grad_and_tau_leaping():
    """Verify scalar multi-species rejection, STGS logits_scale grad, and unjitted TauLeaping."""
    from stochastix.solvers import DifferentiableDirect, DifferentiableFirstReaction

    with pytest.raises(ValueError, match='exactly 1 species'):
        pytree_to_state(jnp.array(1.0), ('A', 'B'))

    # STGS gradient w.r.t. logits_scale must stay finite when one reaction has a_i == 0
    net = ReactionNetwork(
        [
            Reaction('0 -> A', MassAction(k=1.0)),
            Reaction('A -> 0', MassAction(k=1.0)),
        ]
    )
    x = jnp.array([0.0])
    a = net.propensity_fn(x, 0.0)  # [1.0, 0.0]
    key = jax.random.PRNGKey(0)

    for solver_cls, exact_fwd in (
        (DifferentiableDirect, True),
        (DifferentiableDirect, False),
        (DifferentiableFirstReaction, True),
    ):

        def step_sum(scale, cls=solver_cls, ef=exact_fwd):
            solver = cls(logits_scale=scale, exact_fwd=ef, reaction_grad='stgs')
            step_res, _ = solver.step(net, jnp.array(0.0), x, a, None, key=key)
            return jnp.sum(step_res.x_new)

        g_scale = jax.grad(step_sum)(jnp.array(1.0))
        assert jnp.isfinite(g_scale)

    # Unjitted TauLeaping.step with zero propensities must not trigger NaN under debug_nans
    net_zero = ReactionNetwork([Reaction('A -> 0', MassAction(k=1.0))])
    with jax.debug_nans(True):
        step_res, _ = TauLeaping().step(
            net_zero,
            jnp.array(0.0),
            jnp.array([0.0]),
            jnp.array([0.0]),
            None,
            key=key,
        )
        assert jnp.isinf(step_res.dt)
        assert jnp.all(jnp.isfinite(step_res.x_new))
