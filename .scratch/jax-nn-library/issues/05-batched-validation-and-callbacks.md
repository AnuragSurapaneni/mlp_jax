# 05: Train from batches with validation and callbacks

**What to build:** Train from restartable batch iterators while tracking validation, sample-weighted metrics, callbacks, and reproducible epoch/shuffle behaviour.

**Blocked by:** 01: Train and predict with a minimal MLP.

**Status:** resolved

- [x] Arrays and documented restartable iterators both train through the public trainer; batches carry inputs, optional targets, and auxiliary numerical data.
- [x] The batch contract defines epoch restart, ordering/shuffle ownership, fixed structure, and handling of a smaller final batch.
- [x] A dataset with an uneven final batch yields sample-weighted epoch metrics matching a direct reference calculation.
- [x] Validation uses inference behaviour, excludes parameter updates, and reports separately from training.
- [x] Callbacks observe documented progress and metrics and can request a clean stop; an example exercises these behaviours.
- [x] Re-running the documented seed and epoch configuration reproduces batch order within stated runtime assumptions; unsupported one-shot iterators produce a clear error.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
