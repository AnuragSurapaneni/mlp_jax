# 06: Use custom losses and training steps

**What to build:** Replace the objective or a complete update step while retaining standard batching, validation, metrics, callbacks, and explicit state ownership.

**Blocked by:** 05: Train from batches with validation and callbacks.

**Status:** ready-for-agent

- [ ] A custom loss consumes predictions, targets, and declared auxiliary batch data and trains a model through the standard trainer.
- [ ] A complete custom step consumes explicit training state and a batch, returns updated state and named scalar metrics, and runs with JAX compilation.
- [ ] A runnable example demonstrates a changed update rule through the custom-step interface while preserving validation, metric aggregation, and callbacks.
- [ ] The contract specifies parameter, model-state, optimiser-state, random-key, and progress ownership so updates and key splitting occur exactly once.
- [ ] Tests exercise custom loss and step behaviour at the public trainer boundary, including malformed returned state or metrics.
- [ ] Document how custom components register reconstructable configuration for later checkpoint support; arbitrary Python callables are not promised portable reconstruction.
