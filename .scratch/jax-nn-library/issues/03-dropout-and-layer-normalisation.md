# 03: Train with dropout and layer normalisation

**What to build:** Train composed models using dropout and layer normalisation while the ordinary trainer handles mode switching and randomness and the advanced interface exposes their effects.

**Blocked by:** 02: Compose and train custom architectures.

**Status:** resolved

- [x] A public example trains a model containing both dropout and layer normalisation with documented configuration and dtype behaviour.
- [x] Training consumes explicit random state with reproducible progression for a fixed seed; different dropout draws are observable under different keys.
- [x] Prediction disables dropout, preserves inference state, and repeats identically for fixed inputs and parameters under the documented runtime assumptions.
- [x] Advanced application exposes any non-parameter state updates without hidden mutation, and layer-normalisation outputs agree with a numerical reference.
- [x] Public tests cover mode transitions and randomness rather than asserting backend object structure.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
