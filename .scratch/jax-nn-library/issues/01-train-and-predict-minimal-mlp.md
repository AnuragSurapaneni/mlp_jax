# 01: Train and predict with a minimal MLP

**What to build:** Install the library and train a small MLP from arrays through the public trainer, then predict without managing JAX internals. Advanced users can initialise and apply the same model with explicit parameters, state, and randomness.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] Document and verify a compatible Flax NNX, Optax, and Orbax dependency set; distinguish tested versions from current documentation and run a supported-version smoke check before claiming support.
- [x] A fresh environment installs the package and runs a documented nonlinear-regression example using linear layers, a smooth activation, Adam, and a mean-squared-error objective.
- [x] The public fit/predict workflow beats a training-mean baseline on a fixed synthetic held-out dataset under a stated seed, training budget, and numerical tolerance.
- [x] Explicit initialisation/application exposes parameters, non-parameter state, and randomness separately and agrees with trainer inference for the same values.
- [x] Float32 and float64 execution are tested in separate processes, with effective parameter/output dtypes checked and early precision setup documented.
- [x] Invalid input/output shapes produce actionable errors; the core imports without CFD or chemistry dependencies.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
