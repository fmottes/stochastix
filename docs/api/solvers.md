# Solvers

## Classic Solvers

---
::: stochastix.DirectMethod
    options:
      members: false
      inherited_members: false

---
::: stochastix.FirstReactionMethod
    options:
      members: false
      inherited_members: false

---

---

## Pathwise Differentiable Solvers

Both differentiable exact solvers use ReinMax reaction gradients by default:

```python
solver = stochastix.DifferentiableDirect(logits_scale=1.0)
# Or keep First Reaction's candidate-time sampling:
solver = stochastix.DifferentiableFirstReaction(logits_scale=1.0)
```

ReinMax requires `exact_fwd=True` (the default) and a finite `logits_scale >= 1`.
The temperature changes the surrogate reaction-choice gradient; sampled reactions
and waiting times remain exact. In ReinMax mode, both solvers differentiate the
waiting time through total propensity: `d(dt) = -dt * d(log(sum(a)))`. First
Reaction keeps its sampled minimum forward, but uses this clock gradient instead
of its soft-argmin waiting-time gradient.

Pass `reaction_grad='stgs'` to use Direct's Straight-Through Gumbel-Softmax
relaxation or First Reaction's soft-argmin relaxation of candidate firing times
(including `exact_fwd=False` relaxed forward passes). For First Reaction,
`logits_scale` is a dimensionless temperature in ReinMax mode and a time scale
in STGS mode. Both modes use biased gradients.

---
::: stochastix.DifferentiableDirect
    options:
      members: false
      inherited_members: false

---
::: stochastix.DifferentiableFirstReaction
    options:
      members: false
      inherited_members: false

---
::: stochastix.DGA
    options:
      members: false
      inherited_members: false

---

---

## Approximate Solvers

---
::: stochastix.TauLeaping
    options:
      members: false
      inherited_members: false

---

---

## Abstract Base Class

---
::: stochastix.solvers.AbstractStochasticSolver
