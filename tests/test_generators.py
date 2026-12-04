import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stochastix import generators
from stochastix.reaction import ReactionNetwork

# A list of all generator functions and their expected properties
# (generator_function, expected_species_count, expected_reaction_count)
GENERATOR_TEST_CASES = [
    (generators.lotka_volterra_model, 2, 3),
    (generators.sirs_model, 3, 3),
    (generators.single_gene_expression_model, 2, 4),
    (generators.michaelis_menten_explicit_model, 4, 3),
    (generators.schlogl_model, 1, 4),
    (generators.hopfield_kinetic_proofreading_model, 5, 5),
    (generators.toggle_switch_model, 2, 4),
    (generators.repressilator_model, 3, 6),
    (generators.ffl_c1_model, 3, 4),
]


@pytest.mark.parametrize('generator_func, n_species, n_reactions', GENERATOR_TEST_CASES)
def test_model_generator(generator_func, n_species, n_reactions):
    """Tests that a model generator correctly creates a ReactionNetwork."""
    network = generator_func()
    assert isinstance(network, ReactionNetwork)
    assert len(network.species) == n_species
    assert len(network.reactions) == n_reactions


def test_generators_accept_scalar_jax_arrays_numpy_and_jit():
    """Verify toggle_switch, repressilator, and ffl_c1 handle 0-D JAX arrays, np.ndarray, and JIT."""
    ts = generators.toggle_switch_model(
        alpha=jnp.array(100.0), K=np.array([40.0, 60.0])
    )
    assert len(ts) == 4

    rep = generators.repressilator_model(
        alpha=jnp.array(80.0), beta=np.array([1.0, 2.0, 3.0])
    )
    assert len(rep) == 6

    @jax.jit
    def eval_ffl(k_x):
        net = generators.ffl_c1_model(k_x=k_x, beta_x=0.1)
        return net.propensity_fn(jnp.array([10.0, 5.0, 1.0]), 0.0)

    out = eval_ffl(jnp.array(2.0))
    assert out.shape == (6,)
    assert jnp.all(jnp.isfinite(out))
