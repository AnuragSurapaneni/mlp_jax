# 11: Train with physical-output derivative losses

**What to build:** Use named physical-output derivatives in a custom residual loss and train an analytic coordinate-based model through the existing trainer.

**Blocked by:** 06: Use custom losses and training steps.

**Status:** resolved

- [x] Provide documented first/second input derivative helpers with named input/output selection and explicit pointwise versus batch semantics.
- [x] An analytic coordinate-based example checks derivatives through nontrivial input/output scaling and differentiable reconstruction where mathematically defined.
- [x] Parameter gradients through a residual containing second input derivatives agree with an analytic or numerical reference and can drive a public training run.
- [x] Derivative targets have explicit inference/state/randomness behaviour; examples use smooth activations and do not conceal stochastic mutation.
- [x] Tests cover public derivative and custom-loss interfaces in supported precision modes with declared tolerances.
- [x] Explain that discrete POD output alone does not define spatial derivatives and that a spatial PINN needs a differentiable coordinate representation; no PDE-specific framework is introduced.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
