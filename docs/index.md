---
hide:
  - toc
---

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

## Diving deeper

- [Basic Usage](basic-usage.md): quick examples of core library functionalities.
- [User Guide](user-guide/key-concepts.md): detailed explanations of library features.
- [API Reference](api/index.md): full module and function reference.
- [Example notebooks](https://github.com/fmottes/stochastix/tree/main/example-notebooks): Jupyter notebooks with worked examples.

## Citation

If you use `stochastix` in your research, please cite:

> **Gradient-based optimization of exact stochastic kinetic models**<br>
> Francesco Mottes, Qian-Ze Zhu, Michael P. Brenner<br>
> [arXiv:2601.14183](https://arxiv.org/abs/2601.14183) (2026)

```bibtex
@article{mottes2026gradient,
  title={Gradient-based optimization of exact stochastic kinetic models},
  author={Mottes, Francesco and Zhu, Qian-Ze and Brenner, Michael P.},
  journal={arXiv preprint arXiv:2601.14183},
  year={2026}
}
```

You can also use the ["Cite this repository"](https://github.com/fmottes/stochastix) button on GitHub to get the citation in various formats.
