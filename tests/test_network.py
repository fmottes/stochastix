import jax
import jax.numpy as jnp

from stochastix.kinetics import MassAction
from stochastix.kinetics._massaction import mass_action_ode_rate, mass_action_propensity
from stochastix.reaction import Reaction, ReactionNetwork


def test_network_species_discovery():
    """Test that the ReactionNetwork correctly discovers all species."""
    r1 = Reaction('A -> B', MassAction(k=0.1))
    r2 = Reaction('B -> C', MassAction(k=0.2))
    r3 = Reaction('C -> D', MassAction(k=0.3))
    network = ReactionNetwork([r1, r2, r3])
    # Species should be sorted alphabetically
    assert network.species == ('A', 'B', 'C', 'D')


def test_network_stoichiometry_simple():
    """Test the stoichiometry matrix for a simple linear chain of reactions."""
    r1 = Reaction('A -> B', MassAction(k=0.1))
    r2 = Reaction('B -> C', MassAction(k=0.2))
    network = ReactionNetwork([r1, r2])
    # Species: A, B, C
    # Reactions: r1, r2
    # Expected S:
    #    r1  r2
    # A: -1   0
    # B:  1  -1
    # C:  0   1
    expected_S = jnp.array([[-1, 0], [1, -1], [0, 1]])
    assert jnp.array_equal(jnp.asarray(network.stoichiometry_matrix), expected_S)


def test_network_stoichiometry_complex():
    """Test the stoichiometry matrix for more complex reactions."""
    r1 = Reaction('2A + B -> C', MassAction(k=0.1))
    r2 = Reaction('C -> A + D', MassAction(k=0.2))
    network = ReactionNetwork([r1, r2])
    # Species: A, B, C, D
    # Reactions: r1, r2
    # Expected S:
    #    r1  r2
    # A: -2   1
    # B: -1   0
    # C:  1  -1
    # D:  0   1
    expected_S = jnp.array([[-2, 1], [-1, 0], [1, -1], [0, 1]])
    assert jnp.array_equal(jnp.asarray(network.stoichiometry_matrix), expected_S)


def test_network_stoichiometry_synthesis_degradation():
    """Test stoichiometry for synthesis (0 -> X) and degradation (X -> 0)."""
    r1 = Reaction('0 -> A', MassAction(k=10.0))
    r2 = Reaction('A -> 0', MassAction(k=0.1))
    r3 = Reaction('A -> B', MassAction(k=0.5))
    network = ReactionNetwork([r1, r2, r3])
    # Species: A, B
    # Reactions: r1, r2, r3
    # Expected S:
    #    r1  r2  r3
    # A:  1  -1  -1
    # B:  0   0   1
    expected_S = jnp.array([[1, -1, -1], [0, 0, 1]])
    assert jnp.array_equal(jnp.asarray(network.stoichiometry_matrix), expected_S)


def test_network_indexing_and_attributes():
    """Test indexing, slicing, and attribute access of reactions in the network."""
    r_birth = Reaction('0 -> A', MassAction(k=1.0), name='birth')
    r_death = Reaction('A -> 0', MassAction(k=0.1), name='death')
    r_dimer = Reaction('2A -> D', MassAction(k=0.01), name='dimerization')
    network = ReactionNetwork([r_birth, r_death, r_dimer])

    # Test __len__
    assert len(network) == 3

    # Test __getitem__ with integer
    assert network[0].name == r_birth.name
    assert network[1].name == r_death.name
    assert network[-1].name == r_dimer.name

    # Test __getattr__ for named reactions
    assert network.birth.name == r_birth.name
    assert network.death.name == r_death.name
    assert network.dimerization.name == r_dimer.name

    # Test __iter__
    reactions_list = list(iter(network))
    assert len(reactions_list) == 3
    assert reactions_list[0].name == r_birth.name
    assert reactions_list[1].name == r_death.name
    assert reactions_list[2].name == r_dimer.name

    # Test __getitem__ with slice
    sub_network = network[0:2]
    assert len(sub_network) == 2
    assert sub_network[0].name == r_birth.name
    assert sub_network[1].name == r_death.name
    assert sub_network.species == (
        'A',
    )  # Only species A is involved in birth and death reactions

    # Test __getitem__ with a list of names
    sub_network_named = network[['birth', 'dimerization']]
    assert len(sub_network_named) == 2
    assert sub_network_named[0].name == r_birth.name
    assert sub_network_named[1].name == r_dimer.name


def test_network_addition():
    """Test adding reactions to the network using the + operator."""
    r1 = Reaction('A -> B', MassAction(k=0.1), name='r1')
    r2 = Reaction('B -> C', MassAction(k=0.2), name='r2')
    network1 = ReactionNetwork([r1])

    # Test adding a single reaction
    network2 = network1 + r2
    assert len(network2) == 2
    assert network2[1].name == 'r2'

    # Test adding a list of reactions
    r3 = Reaction('C -> D', MassAction(k=0.3), name='r3')
    network3 = network2 + [r3]
    assert len(network3) == 3
    assert network3[2].name == 'r3'

    # Test adding another network
    r4 = Reaction('D -> A', MassAction(k=0.4), name='r4')
    network4 = ReactionNetwork([r4])
    network5 = network3 + network4
    assert len(network5) == 4
    assert network5[3].name == 'r4'
    assert network5.species == ('A', 'B', 'C', 'D')


def test_network_propensity_and_ode():
    """Test the propensity function and the ODE vector field of the network."""
    k_birth = 10.0
    k_death = 1.0
    r_birth = Reaction('0 -> A', MassAction(k=k_birth))
    r_death = Reaction('A -> 0', MassAction(k=k_death))
    network = ReactionNetwork([r_birth, r_death])

    x = jnp.array([5])  # 5 molecules of A

    # Test propensity_fn
    propensities = network.propensity_fn(x)
    expected_propensities = jnp.array([k_birth, k_death * x[0]])
    assert jnp.allclose(propensities, expected_propensities)

    # Test vector_field (ode_rhs)
    ode_rhs_fn = network.vector_field
    rates = ode_rhs_fn(t=0.0, x=x, args=None)
    expected_rates = jnp.array([k_birth - k_death * x[0]])
    assert jnp.allclose(rates, expected_rates)


def test_network_string_representations():
    """Test the __str__ and to_latex methods of the network."""
    r1 = Reaction('2A + B -> C', MassAction(k=0.1), name='r1')
    r2 = Reaction('C -> 0', MassAction(k=0.2), name='r2')
    network = ReactionNetwork([r1, r2])

    # Test __str__
    string_repr = str(network)
    assert 'R0 (r1):' in string_repr
    assert '2 A + B -> C' in string_repr
    assert 'MassAction' in string_repr
    assert 'R1 (r2):' in string_repr
    assert 'C -> 0' in string_repr

    # Test to_latex
    latex_repr = network.to_latex()
    assert '2\\,A + B' in latex_repr
    assert '\\rightarrow' in latex_repr
    assert 'C' in latex_repr
    assert '\\emptyset' in latex_repr


def test_network_mass_action_low_order2_fast_path_enabled_and_parity():
    """Test low-order mass-action fast path flag and numerical parity."""
    network = ReactionNetwork(
        [
            Reaction('0 -> A', MassAction(k=1.0)),
            Reaction('A -> 0', MassAction(k=0.1)),
            Reaction('2A -> B', MassAction(k=0.05)),
            Reaction('A + B -> C', MassAction(k=0.2)),
        ]
    )
    assert network._massaction_fast_low_order2

    x = jnp.array([5.0, 3.0, 2.0])
    reactant_matrix = jnp.asarray(network.reactant_matrix)
    stoichiometry_matrix = jnp.asarray(network.stoichiometry_matrix)
    rate_constants = jnp.array(
        [r.kinetics.transform(r.kinetics.k) for r in network.reactions]
    )

    expected_propensities = jax.vmap(
        mass_action_propensity, in_axes=(0, None, 1, None)
    )(rate_constants, x, reactant_matrix, network.volume)
    actual_propensities = network.propensity_fn(x, t=0.0)
    assert jnp.allclose(
        actual_propensities, expected_propensities, rtol=1e-5, atol=1e-8
    )

    mask = jnp.array([True, False, True, False])
    expected_masked = jnp.where(mask, expected_propensities, 0.0)
    actual_masked = network.propensity_fn(x, t=0.0, reaction_mask=mask)
    assert jnp.allclose(actual_masked, expected_masked, rtol=1e-5, atol=1e-8)

    tiny = jnp.finfo(jnp.result_type(float)).tiny
    expected_rates = jax.vmap(mass_action_ode_rate, in_axes=(0, None, 1, None))(
        rate_constants, x + tiny, reactant_matrix, network.volume
    )
    expected_dxdt = stoichiometry_matrix @ expected_rates
    actual_dxdt = network.vector_field(t=0.0, x=x, args=None)
    assert jnp.allclose(actual_dxdt, expected_dxdt, rtol=1e-5, atol=1e-8)


def test_network_mass_action_low_order2_fast_path_disabled_for_higher_order():
    """Test low-order fast path is disabled when any reactant coeff exceeds 2."""
    network = ReactionNetwork([Reaction('3A -> B', MassAction(k=0.1))])
    assert not network._massaction_fast_low_order2


def test_network_mass_action_low_order2_fast_path_disabled_for_non_integer():
    """Test low-order fast path is disabled when any reactant coeff is non-integer."""
    network = ReactionNetwork([Reaction('1.5A -> B', MassAction(k=0.1))])
    assert not network._massaction_fast_low_order2


def test_network_mass_action_fast_paths_have_no_lgamma_and_match_generic():
    """Verify neither elementary nor dense low-order-2 paths trace lgamma."""
    # Higher total order (2A + B -> C) triggers dense low-order-2; others trigger elementary O(R).
    for rxns, x in [
        (
            [
                Reaction('0 -> A', MassAction(k=jnp.array(1.0))),
                Reaction('A -> 0', MassAction(k=jnp.array(0.2))),
                Reaction('2A -> B', MassAction(k=jnp.array(0.05))),
                Reaction('A + B -> C', MassAction(k=jnp.array(0.3))),
            ],
            jnp.array([5.0, 3.0, 2.0]),
        ),
        (
            [
                Reaction('2A + B -> C', MassAction(k=jnp.array(0.1))),
                Reaction('C -> 2A + B', MassAction(k=jnp.array(0.2))),
            ],
            jnp.array([4.0, 3.0, 2.0]),
        ),
    ]:
        net = ReactionNetwork(rxns, volume=2.5)
        jaxpr_prop = str(jax.make_jaxpr(net.propensity_fn)(x, 0.0))
        jaxpr_ode = str(jax.make_jaxpr(net.vector_field)(0.0, x))
        assert 'lgamma' not in jaxpr_prop
        assert 'lgamma' not in jaxpr_ode

        reactant_matrix = jnp.asarray(net.reactant_matrix)
        stoichiometry_matrix = jnp.asarray(net.stoichiometry_matrix)
        ks = jnp.array([r.kinetics.transform(r.kinetics.k) for r in net.reactions])
        expected_a = jax.vmap(mass_action_propensity, in_axes=(0, None, 1, None))(
            ks, x, reactant_matrix, net.volume
        )
        assert jnp.allclose(net.propensity_fn(x, 0.0), expected_a, rtol=1e-6)

        tiny = jnp.finfo(jnp.result_type(float)).tiny
        expected_rates = jax.vmap(mass_action_ode_rate, in_axes=(0, None, 1, None))(
            ks, x + tiny, reactant_matrix, net.volume
        )
        assert jnp.allclose(
            net.vector_field(0.0, x), stoichiometry_matrix @ expected_rates, rtol=1e-6
        )


def test_network_static_matrices_keep_pytree_leaves_minimal():
    """Verify structural matrices are static and do not bloat PyTree leaves."""
    rxns = [
        Reaction(f'S{i} -> S{(i + 1) % 20}', MassAction(k=jnp.array(0.1)))
        for i in range(20)
    ]
    net = ReactionNetwork(rxns)
    leaves = jax.tree_util.tree_leaves(net)
    # 20 rate constants + 1 volume (not 3 * 20 * 20 = 1200 matrix floats)
    assert len(leaves) == 21


def test_kinetics_default_identity_transform_hits_jit_cache():
    """Verify re-instantiating kinetics with transform=None does not bust JIT cache."""
    import equinox as eqx

    compiles = 0

    @eqx.filter_jit
    def eval_prop(net, x):
        nonlocal compiles
        compiles += 1
        return net.propensity_fn(x, 0.0)

    x = jnp.array([5.0, 0.0])
    for v in (1.0, 2.0, 3.0):
        net = ReactionNetwork([Reaction('A -> B', MassAction(k=jnp.array(v)))])
        out = eval_prop(net, x)
        assert jnp.allclose(out, jnp.array([5.0 * v]))
    assert compiles == 1


def test_vector_field_preserves_pytree_structure():
    """Verify ReactionNetwork.vector_field returns matching PyTree structure."""
    net = ReactionNetwork([Reaction('A -> B', MassAction(k=1.0))])
    out = net.vector_field(0.0, {'A': jnp.array(10.0), 'B': jnp.array(2.0)})
    assert isinstance(out, dict)
    assert set(out.keys()) == {'A', 'B'}
    assert jnp.allclose(out['A'], -10.0)
    assert jnp.allclose(out['B'], 10.0)


def test_noise_coupling_and_diffusion_coeff_gradients_finite_at_zero_propensity():
    """Verify CLE noise coupling and Fokker-Planck diffusion have finite grads at a == 0."""
    import equinox as eqx

    net = ReactionNetwork(
        [Reaction('A -> B', MassAction(k=jnp.array(0.0), transform=jnp.exp))]
    )
    x_zero = jnp.array([0.0, 0.0])
    g_nc = eqx.filter_grad(lambda n: n.noise_coupling(0.0, x_zero).sum())(net)
    g_dc = eqx.filter_grad(lambda n: n.diffusion_coeff_matrix(0.0, x_zero).sum())(net)
    assert jnp.isfinite(g_nc.reactions[0].kinetics.k)
    assert jnp.isfinite(g_dc.reactions[0].kinetics.k)


def test_mass_action_ode_zero_grad_and_binom_negative_unrelated_species():
    """Verify MassAction ODE has no NaN grad at 0**0 and _binom ignores unrelated negatives."""
    val, grad = jax.value_and_grad(
        lambda x: MassAction(1.0).ode_rate_fn(x, jnp.array([0.0, 1.0]))
    )(jnp.array([0.0, 5.0]))
    assert jnp.isclose(val, 5.0)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.allclose(grad, jnp.array([0.0, 1.0]))

    # Negative count in an unrelated species (reactant coeff == 0) must not zero propensity
    p = MassAction(2.0).propensity_fn(jnp.array([-1.0, 3.0]), jnp.array([0.0, 1.0]))
    assert jnp.isclose(p, 6.0)


def test_constant_int_k_with_reaction_mask_and_empty_network():
    """Verify Constant(int) works with reaction_mask and empty network works cleanly."""
    from stochastix.kinetics import Constant

    net = ReactionNetwork([Reaction('0 -> A', Constant(2))])
    out = net.propensity_fn(jnp.array([0.0]), 0.0, reaction_mask=jnp.array([True]))
    assert jnp.allclose(out, jnp.array([2.0]))

    empty = ReactionNetwork([])
    assert empty.propensity_fn(jnp.zeros((0,)), 0.0).shape == (0,)
    assert empty.vector_field(0.0, jnp.zeros((0,))).shape == (0,)


def test_reaction_parser_rejects_malformed_terms_and_formats_fractional_stoich():
    """Verify parser rejects trailing junk/multiple arrows and formatting keeps fractions."""
    import pytest

    for bad in (
        'A-B -> C',
        '2A foo -> B!',
        'A -> B -> C',
        'A <- B -> C',
        '.A -> B',
        '0 A -> B',
        '0.0 A -> B',
        'A + -> B',
        '+ A -> B',
        'A -> B + ',
    ):
        with pytest.raises(ValueError):
            Reaction(bad, MassAction(1.0))

    net = ReactionNetwork([Reaction('0.5 A -> 1.5 B', MassAction(1.0))])
    assert '0.5 A -> 1.5 B' in str(net)
    assert '0.5\\,A \\rightarrow 1.5\\,B' in net.to_latex()
