# 03: Train with dropout and layer normalisation

**What to build:** Train composed models using dropout and layer normalisation while the ordinary trainer handles mode switching and randomness and the advanced interface exposes their effects.

**Blocked by:** 02: Compose and train custom architectures.

**Status:** ready-for-agent

- [ ] A public example trains a model containing both dropout and layer normalisation with documented configuration and dtype behaviour.
- [ ] Training consumes explicit random state with reproducible progression for a fixed seed; different dropout draws are observable under different keys.
- [ ] Prediction disables dropout, preserves inference state, and repeats identically for fixed inputs and parameters under the documented runtime assumptions.
- [ ] Advanced application exposes any non-parameter state updates without hidden mutation, and layer-normalisation outputs agree with a numerical reference.
- [ ] Public tests cover mode transitions and randomness rather than asserting backend object structure.
