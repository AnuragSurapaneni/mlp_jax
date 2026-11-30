# 04: Fine-tune selected parameters

**What to build:** Inspect and replace named parameters, then fine-tune selected parts of a model with freezing and distinct optimiser settings.

**Blocked by:** 01: Train and predict with a minimal MLP.

**Status:** ready-for-agent

- [ ] Stable named parameter paths allow inspection and selection; replacement validates shape and dtype and reports unknown paths clearly.
- [ ] A public fine-tuning example freezes one component and trains another, showing that frozen values remain unchanged even with weight decay enabled.
- [ ] Separate optimiser groups produce their documented distinct updates on a small numerically checkable model.
- [ ] Overlapping selectors and unmatched parameters fail clearly unless an explicit default group handles unmatched leaves.
- [ ] Changing parameter groups during a run has an explicit supported migration or optimiser-state reinitialisation policy, with silent state reuse rejected.
- [ ] Tests verify observable parameter updates and invalid-selection behaviour through public interfaces.
