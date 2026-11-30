# 08: Resume training at epoch boundaries

**What to build:** Save a training checkpoint and continue at an epoch boundary with model, optimiser, random state, progress, and data ordering restored, including grouped optimisation and a registered custom step.

**Blocked by:** 03: Train with dropout and layer normalisation; 04: Fine-tune selected parameters; 06: Use custom losses and training steps; 07: Export and reload a standalone network.

**Status:** resolved

- [x] Checkpoints preserve architecture/configuration, parameters, non-parameter state, optimiser groups/state, random streams, progress, effective dtype, dependency versions, and preprocessing provenance when present.
- [x] Uninterrupted and save/load/resumed runs agree within stated tolerances under the same runtime and dataset assumptions, using dropout, grouped optimisation, and a registered custom training step.
- [x] Tests consume random keys and verify subsequent stochastic updates, rather than merely checking equality of an unused stored key.
- [x] Epoch/shuffle ordering resumes consistently; non-parameter state restoration is exercised using a documented stateful custom layer.
- [x] Unregistered custom components, incompatible configuration, and unavailable external data references fail clearly.
- [x] Document epoch-boundary guarantees and explicitly exclude mid-epoch recovery for non-resumable iterators; callback-driven stopping/checkpointing is demonstrated.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
