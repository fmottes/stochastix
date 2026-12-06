<div align="center">

# stochastix

*Differentiable, hardware-accelerated stochastic kinetic models in JAX.*

[Installation](#installation) • [Quick Example](#quick-example) • [Documentation](#documentation) • [Citation](#citation)

</div>

`stochastix` is a [JAX](https://github.com/jax-ml/jax) and [Equinox](https://github.com/patrick-kidger/equinox) library for simulating and differentiating through stochastic chemical reaction networks (Gillespie SSA and variants). Models are composable Equinox PyTrees that work seamlessly with `jit`, `vmap`, `grad`, [Diffrax](https://github.com/patrick-kidger/diffrax), and Optax on CPU, GPU, and TPU.

## Features

- **Hardware-accelerated & composable:** JIT compilation, batched vectorization, and GPU/TPU acceleration via JAX and Equinox.
- **Exact, approximate & differentiable SSA:** Gillespie and tau-leaping solvers with pathwise gradients for end-to-end optimization.
- **Unified CME / CLE / ODE models:** simulate the same network as a jump process, Chemical Langevin SDE, or mean-field ODE.
- **Flexible kinetics & interventions:** built-in biochemical kinetics, learnable neural-network propensities, and runtime interventions.
- **Likelihoods & differentiable analysis:** exact trajectory log-likelihoods, REINFORCE helpers, histograms, correlations, mutual information, and stochastic thermodynamics.

## Installation

```bash
pip install stochastix        # or: uv add stochastix
```

- **Notebooks:** `pip install "stochastix[notebooks]"` (adds `ipykernel`, `optax`, `tqdm`).
- **From source:** `pip install git+https://github.com/fmottes/stochastix.git`
- **GPU / TPU:** install the matching accelerator build of JAX first — see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Quick Example

```python
import jax
import jax.numpy as jnp

import stochastix as stx
from stochastix.kinetics import MassAction

network = stx.ReactionNetwork(
    [
        stx.Reaction('0 -> X', MassAction(k=0.01)),
        stx.Reaction('X -> Y', MassAction(k=0.002)),
    ]
)

x0 = jnp.array([0, 0])  # initial counts [X, Y]
key = jax.random.PRNGKey(0)

results = stx.stochsimsolve(key, network, x0, T=100.0)
```

## Documentation

- [Documentation & API Reference](https://fmottes.github.io/stochastix/)
- [Basic Usage](https://fmottes.github.io/stochastix/basic-usage/) & [User Guide](https://fmottes.github.io/stochastix/user-guide/key-concepts/)
- [Example Notebooks](https://github.com/fmottes/stochastix/tree/main/example-notebooks)

## Citation

If you use `stochastix` in your research, please cite:

> **Gradient-based optimization of exact stochastic kinetic models**<br>
> Francesco Mottes, Qian-Ze Zhu, Michael P. Brenner<br>
> [arXiv:2601.14183](https://arxiv.org/abs/2601.14183) (2026)

You can also use GitHub's **Cite this repository** button for BibTeX and other formats.
