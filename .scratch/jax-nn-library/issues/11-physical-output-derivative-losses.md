# 11: Train with physical-output derivative losses

**What to build:** Use named physical-output derivatives in a custom residual loss and train an analytic coordinate-based model through the existing trainer.

**Blocked by:** 06: Use custom losses and training steps.

**Status:** ready-for-agent

- [ ] Provide documented first/second input derivative helpers with named input/output selection and explicit pointwise versus batch semantics.
- [ ] An analytic coordinate-based example checks derivatives through nontrivial input/output scaling and differentiable reconstruction where mathematically defined.
- [ ] Parameter gradients through a residual containing second input derivatives agree with an analytic or numerical reference and can drive a public training run.
- [ ] Derivative targets have explicit inference/state/randomness behaviour; examples use smooth activations and do not conceal stochastic mutation.
- [ ] Tests cover public derivative and custom-loss interfaces in supported precision modes with declared tolerances.
- [ ] Explain that discrete POD output alone does not define spatial derivatives and that a spatial PINN needs a differentiable coordinate representation; no PDE-specific framework is introduced.
