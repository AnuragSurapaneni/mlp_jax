# 04: Fine-tune selected parameters

**What to build:** Inspect and replace named parameters, then fine-tune selected parts of a model with freezing and distinct optimiser settings.

**Blocked by:** 01: Train and predict with a minimal MLP.

**Status:** resolved

- [x] Stable named parameter paths allow inspection and selection; replacement validates shape and dtype and reports unknown paths clearly.
- [x] A public fine-tuning example freezes one component and trains another, showing that frozen values remain unchanged even with weight decay enabled.
- [x] Separate optimiser groups produce their documented distinct updates on a small numerically checkable model.
- [x] Overlapping selectors and unmatched parameters fail clearly unless an explicit default group handles unmatched leaves.
- [x] Changing parameter groups during a run has an explicit supported migration or optimiser-state reinitialisation policy, with silent state reuse rejected.
- [x] Tests verify observable parameter updates and invalid-selection behaviour through public interfaces.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
