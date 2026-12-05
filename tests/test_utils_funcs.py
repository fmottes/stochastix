import jax.numpy as jnp
import numpy as np

from stochastix.utils import algebraic_sigmoid, rate_constant_conc_to_count


def test_algebraic_sigmoid_properties():
    # f(0) = 0.5
    assert np.isclose(float(algebraic_sigmoid(jnp.array(0.0))), 0.5)

    # Symmetry: f(-x) = 1 - f(x)
    x = jnp.array(3.0)
    f_pos = float(algebraic_sigmoid(x))
    f_neg = float(algebraic_sigmoid(-x))
    assert np.isclose(f_neg, 1.0 - f_pos)

    # Formula check at x=1
    x1 = 1.0
    expected = 0.5 + (x1 / (2.0 * np.sqrt(1.0 + x1**2)))
    assert np.isclose(float(algebraic_sigmoid(jnp.array(x1))), expected)


def test_rate_constant_conc_to_count_molar_units():
    NA = 6.02214076e23

    # First order (m=1): c = k
    k = 0.3  # 1/s
    V = 1e-15  # L
    c = rate_constant_conc_to_count(k, reaction_order=1, volume=V, use_molar_units=True)
    assert np.isclose(float(c), k)

    # Second order (m=2): c = k / (NA * V)
    k = 1e6  # M^-1 s^-1
    V = 1e-15  # L
    c_manual = k / (NA * V)
    c = rate_constant_conc_to_count(k, reaction_order=2, volume=V, use_molar_units=True)
    assert np.isclose(float(c), c_manual, rtol=1e-5)

    # Zeroth order (m=0): c = k * (NA * V)
    k = 1e-9  # M s^-1
    V = 1e-15  # L
    c_manual = k * NA * V
    c = rate_constant_conc_to_count(k, reaction_order=0, volume=V, use_molar_units=True)
    assert np.isclose(float(c), c_manual, rtol=1e-5)


def test_rate_constant_conc_to_count_number_density():
    # Number-density units (use_molar_units=False): replace NA*V with V
    V = 2.0  # arbitrary volume units

    # First order (m=1): c = k
    k = 5.0
    c = rate_constant_conc_to_count(
        k, reaction_order=1, volume=V, use_molar_units=False
    )
    assert np.isclose(float(c), k)

    # Second order (m=2): c = k / V
    k = 10.0
    c = rate_constant_conc_to_count(
        k, reaction_order=2, volume=V, use_molar_units=False
    )
    assert np.isclose(float(c), k / V)

    # Zeroth order (m=0): c = k * V
    k = 0.25
    c = rate_constant_conc_to_count(
        k, reaction_order=0, volume=V, use_molar_units=False
    )
    assert np.isclose(float(c), k * V)


def test_rate_constant_conc_to_count_log10_mode():
    NA = 6.02214076e23
    k = 1e6
    V = 1e-15
    c_manual = k / (NA * V)
    log10_c = rate_constant_conc_to_count(
        k, 2, V, use_molar_units=True, return_log=True
    )
    assert np.isclose(float(log10_c), np.log10(c_manual), rtol=1e-5)

    # k == 0 → -inf in log mode
    log10_c_zero = rate_constant_conc_to_count(
        0.0, 1, V, use_molar_units=True, return_log=True
    )
    assert np.isneginf(float(log10_c_zero))


def test_rate_constant_conc_to_count_invalid_volume():
    try:
        rate_constant_conc_to_count(1.0, 1, 0.0, use_molar_units=True)
    except ValueError as e:
        assert 'volume must be positive' in str(e)
    else:
        assert False, 'Expected ValueError for non-positive volume'


def test_rate_constant_conc_to_count_noninteger_order():
    # Sanity check: return_log should be consistent with value via 10**log10
    k = 3.7
    V = 1.23
    m = 1.5
    log10_c = rate_constant_conc_to_count(
        k, m, V, use_molar_units=False, return_log=True
    )
    c = rate_constant_conc_to_count(k, m, V, use_molar_units=False, return_log=False)
    assert np.isclose(float(c), 10 ** float(log10_c))


def test_algebraic_sigmoid_extreme_values_and_grads():
    import jax

    xs = jnp.array([-1e20, -1e6, -1.0, 0.0, 1.0, 1e6, 1e20], dtype=jnp.float32)
    with jax.debug_nans(True):
        ys = algebraic_sigmoid(xs)
        gs = jax.vmap(jax.grad(algebraic_sigmoid))(xs)

    assert jnp.all(jnp.isfinite(ys))
    assert jnp.all(jnp.isfinite(gs))
    assert float(ys[0]) == 0.0
    assert float(ys[-1]) == 1.0
    # Negative tail preserves precision instead of cancelling to 0 at x=-1e6
    assert np.isclose(float(ys[1]), 1.0 / (4.0 * 1e12), rtol=1e-4)
    assert np.isclose(float(gs[3]), 0.5)


def test_rate_constant_conc_to_count_under_jit():
    import equinox as eqx

    @eqx.filter_jit
    def convert(k, vol, na):
        return rate_constant_conc_to_count(
            k, reaction_order=2.0, volume=vol, avogadro_number=na
        )

    c = convert(jnp.array(1e6), jnp.array(1e-15), jnp.array(6.02214076e23))
    assert np.isclose(float(c), 1e6 / (6.02214076e23 * 1e-15), rtol=1e-5)


def test_import_stochastix_does_not_emit_experimental_warning():
    import subprocess
    import sys

    # Plain import of stochastix should emit no FutureWarning
    proc = subprocess.run(
        [sys.executable, '-W', 'error::FutureWarning', '-c', 'import stochastix'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Accessing stochastix.utils.optimization emits FutureWarning
    proc_opt = subprocess.run(
        [
            sys.executable,
            '-W',
            'error::FutureWarning',
            '-c',
            'import stochastix; _ = stochastix.utils.optimization',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_opt.returncode != 0
    assert 'FutureWarning' in proc_opt.stderr


def test_discounted_returns_1d_and_2d():
    from stochastix.utils.optimization import discounted_returns

    r1 = jnp.array([1.0, 2.0, 3.0])
    got1 = discounted_returns(r1, GAMMA=0.5)
    expected1 = jnp.array([1.0 + 0.5 * (2.0 + 0.5 * 3.0), 2.0 + 0.5 * 3.0, 3.0])
    np.testing.assert_allclose(got1, expected1, rtol=1e-6)

    r2 = jnp.stack([r1, 2.0 * r1], axis=1)
    got2 = discounted_returns(r2, GAMMA=0.5)
    assert got2.shape == (3, 2)
    np.testing.assert_allclose(got2[:, 0], expected1, rtol=1e-6)
    np.testing.assert_allclose(got2[:, 1], 2.0 * expected1, rtol=1e-6)


def test_dataloader_validation_and_batches():
    import jax
    import pytest

    from stochastix.utils.optimization import dataloader

    key = jax.random.key(0)
    x = jnp.arange(10)

    with pytest.raises(ValueError, match='non-empty'):
        next(dataloader(key, [], batch_size=2))
    with pytest.raises(ValueError, match='positive'):
        next(dataloader(key, [x], batch_size=0))
    with pytest.raises(ValueError, match='cannot exceed'):
        next(dataloader(key, [x], batch_size=11))

    batch = next(dataloader(key, [x], batch_size=4))
    assert batch[0].shape == (4,)


def test_gradspsa_and_gradfd_on_equinox_model_and_non_key_args():
    import jax

    import stochastix as stx
    from stochastix.utils.optimization import grad

    net = stx.ReactionNetwork(
        [stx.Reaction('0 -> A', stx.kinetics.MassAction(jnp.array(1.0)))]
    )

    # First positional arg is a state array (not a PRNG key); kwargs forwarded
    def objective(model, x, *, scale=1.0):
        return scale * model.propensity_fn(x)[0]

    g_spsa = grad.gradspsa(objective, epsilon=1e-3, num_samples=8)(
        net, jnp.array([0.0]), key=jax.random.key(0), scale=2.5
    )
    assert np.isclose(float(g_spsa.reactions[0].kinetics.k), 2.5, rtol=1e-3)

    g_fd = grad.gradfd(objective, epsilon=1e-3)(net, jnp.array([0.0]), scale=2.5)
    assert np.isclose(float(g_fd.reactions[0].kinetics.k), 2.5, rtol=1e-3)

    # Empty floating leaf in gradfd
    g_empty = grad.gradfd(lambda d: jnp.sum(d['a'] ** 2), epsilon=1e-3)(
        {'a': jnp.array([3.0]), 'empty': jnp.array([], dtype=jnp.float32)}
    )
    assert np.isclose(float(g_empty['a'][0]), 6.0, rtol=1e-3)
    assert g_empty['empty'].shape == (0,)

    # Batched typed PRNG key array as first positional arg must not be treated as a single key
    batched_keys = jax.random.split(jax.random.key(0), 4)

    def objective_with_keys(params, keys):
        return jnp.sum(params) * keys.shape[0]

    g_keys = grad.gradspsa(objective_with_keys, epsilon=1e-3, num_samples=4)(
        jnp.array([2.0]), batched_keys, key=jax.random.key(1)
    )
    assert np.isclose(float(g_keys[0]), 4.0, rtol=1e-3)


def test_reinforce_loss_rejects_mismatched_advantage_shapes():
    import pytest

    import stochastix as stx
    from stochastix.utils.optimization import reinforce_loss

    net = stx.ReactionNetwork(
        [stx.Reaction('0 -> A', stx.kinetics.MassAction(jnp.array(1.0)))]
    )
    res = stx.SimulationResults(
        x=jnp.array([[0.0], [1.0], [1.0]]),
        t=jnp.array([0.0, 0.5, 2.0]),
        reactions=jnp.array([0, -1]),
        species=('A',),
    )
    with pytest.raises(ValueError, match='advantages must be scalar or match'):
        reinforce_loss()(net, res, jnp.ones((2, 1)))


def test_rewards_pytree_timer_and_metric_validation():
    import pytest

    import stochastix as stx
    from stochastix.utils.optimization import (
        neg_final_state_distance,
        rewards_from_state_metric,
        steady_state_distance,
    )

    # Trajectory with a Timer event (-2) at step 1 and terminal no-reaction (-1) at step 3
    res = stx.SimulationResults(
        x={'A': jnp.array([0.0, 1.0, 5.0, 8.0, 8.0])},
        t=jnp.array([0.0, 0.5, 1.0, 1.5, 2.0]),
        reactions=jnp.array([0, -2, 0, -1]),
        species=('A',),
    )
    ssd = steady_state_distance(from_t=1.0, species='A')(res, 5.0)
    np.testing.assert_allclose(ssd, jnp.array([0.0, 0.0, 0.0, 3.0, 3.0]))

    rew = neg_final_state_distance(species='A', distance='L1')(res, 5.0)
    # Must select terminal index 3 (state=8.0, dist=3.0), NOT timer index 1 (state=1.0)
    np.testing.assert_allclose(rew, jnp.array([0.0, 0.0, 0.0, -3.0]))

    with pytest.raises(ValueError, match="metric_type must be 'cost' or 'reward'"):
        rewards_from_state_metric(lambda r: r.t, metric_type='invalid')


def test_linear_scalar_validation_with_non_array():
    import jax
    import pytest

    from stochastix.utils.nn import Linear

    layer = Linear('scalar', 'scalar', key=jax.random.key(0))
    with pytest.raises(ValueError, match=r'Expected input shape \(\)'):
        layer([1.0, 2.0])
