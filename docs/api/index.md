---
title: API Reference
hide:
  - toc
---


This is the API reference for `stochastix`. For usage examples and guides see [Home](../index.md).

## Core

**Models**

*   [`stochastix.Reaction`][reaction] : A reaction.
*   [`stochastix.kinetics`][kinetics] : Kinetics of a reaction.
*   [`stochastix.ReactionNetwork`][network] : A network of reactions.
*   [`stochastix.generators`][generators] : Generators of ReactionNetwork models for some common kinetic models.


**Simulation**

*   [`stochastix.stochsimsolve`][stochsimsolve] : Main simulation entry point. Solve a stochastic initial value problem with a given solver.
*   [`stochastix.faststochsimsolve`][faststochsimsolve] : Fast simulation entry point. Solve a stochastic initial value problem with a given solver, but stop early if the simulation finishes before reaching `max_steps`.
*   [`stochastix.SimulationResults`][simulation-results] : Results of a stochastic simulation with utilities (interpolation and cleaning results).
*   [`stochastix.solvers`][solvers] : Solvers for stochastic simulations.
*   [`stochastix.controllers`][controllers] : Controllers for stochastic simulations.

**Systems**

*   [`StochasticModel` & `MeanFieldModel`][systems] : Convenience wrappers. Bundle a ReactionNetwork with a forward solver.


**Analysis**

*   [`stochastix.analysis`][analysis] : Analysis utilities (e.g. correlation functions, KDE, entropy, and mutual information).
*   [`stochastix.analysis.thermo`][thermo] : Differentiable stochastic thermodynamics observables (entropy production, currents, affinities, and TUR bounds).

## Utilities

*   [`stochastix.utils.optimization`][optimization] : Optimization utilities.
*   [`stochastix.utils.visualization`][visualization] : Visualization utilities.
*   [`stochastix.utils.nn`][neural-networks] : Neural network utilities for [neural kinetics](kinetics.md#neural-kinetic-laws).
*   [`stochastix.utils`][misc] : Miscellaneous utilities (`algebraic_sigmoid`, `rate_constant_conc_to_count`).



[stochsimsolve]: stochsimsolve.md
[faststochsimsolve]: faststochsimsolve.md
[simulation-results]: simulation-results.md
[systems]: systems.md
[reaction]: reaction.md
[kinetics]: kinetics.md
[network]: network.md
[generators]: generators.md
[solvers]: solvers.md
[controllers]: controllers.md
[analysis]: analysis.md
[thermo]: thermo.md
[visualization]: utils/visualization.md
[neural-networks]: utils/neural-networks.md
[optimization]: utils/optimization.md
[misc]: utils/misc.md
