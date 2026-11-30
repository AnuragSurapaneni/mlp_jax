# 06: Use custom losses and training steps

**What to build:** Replace the objective or a complete update step while retaining standard batching, validation, metrics, callbacks, and explicit state ownership.

**Blocked by:** 05: Train from batches with validation and callbacks.

**Status:** resolved

- [x] A custom loss consumes predictions, targets, and declared auxiliary batch data and trains a model through the standard trainer.
- [x] A complete custom step consumes explicit training state and a batch, returns updated state and named scalar metrics, and runs with JAX compilation.
- [x] A runnable example demonstrates a changed update rule through the custom-step interface while preserving validation, metric aggregation, and callbacks.
- [x] The contract specifies parameter, model-state, optimiser-state, random-key, and progress ownership so updates and key splitting occur exactly once.
- [x] Tests exercise custom loss and step behaviour at the public trainer boundary, including malformed returned state or metrics.
- [x] Document how custom components register reconstructable configuration for later checkpoint support; arbitrary Python callables are not promised portable reconstruction.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
