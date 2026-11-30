# 05: Train from batches with validation and callbacks

**What to build:** Train from restartable batch iterators while tracking validation, sample-weighted metrics, callbacks, and reproducible epoch/shuffle behaviour.

**Blocked by:** 01: Train and predict with a minimal MLP.

**Status:** ready-for-agent

- [ ] Arrays and documented restartable iterators both train through the public trainer; batches carry inputs, optional targets, and auxiliary numerical data.
- [ ] The batch contract defines epoch restart, ordering/shuffle ownership, fixed structure, and handling of a smaller final batch.
- [ ] A dataset with an uneven final batch yields sample-weighted epoch metrics matching a direct reference calculation.
- [ ] Validation uses inference behaviour, excludes parameter updates, and reports separately from training.
- [ ] Callbacks observe documented progress and metrics and can request a clean stop; an example exercises these behaviours.
- [ ] Re-running the documented seed and epoch configuration reproduces batch order within stated runtime assumptions; unsupported one-shot iterators produce a clear error.
