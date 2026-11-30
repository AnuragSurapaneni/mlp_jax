# 08: Resume training at epoch boundaries

**What to build:** Save a training checkpoint and continue at an epoch boundary with model, optimiser, random state, progress, and data ordering restored, including grouped optimisation and a registered custom step.

**Blocked by:** 03: Train with dropout and layer normalisation; 04: Fine-tune selected parameters; 06: Use custom losses and training steps; 07: Export and reload a standalone network.

**Status:** ready-for-agent

- [ ] Checkpoints preserve architecture/configuration, parameters, non-parameter state, optimiser groups/state, random streams, progress, effective dtype, dependency versions, and preprocessing provenance when present.
- [ ] Uninterrupted and save/load/resumed runs agree within stated tolerances under the same runtime and dataset assumptions, using dropout, grouped optimisation, and a registered custom training step.
- [ ] Tests consume random keys and verify subsequent stochastic updates, rather than merely checking equality of an unused stored key.
- [ ] Epoch/shuffle ordering resumes consistently; non-parameter state restoration is exercised using a documented stateful custom layer.
- [ ] Unregistered custom components, incompatible configuration, and unavailable external data references fail clearly.
- [ ] Document epoch-boundary guarantees and explicitly exclude mid-epoch recovery for non-resumable iterators; callback-driven stopping/checkpointing is demonstrated.
