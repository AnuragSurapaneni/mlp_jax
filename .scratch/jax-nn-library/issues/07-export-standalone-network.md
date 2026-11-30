# 07: Export and reload a standalone network

**What to build:** Export a bare trained network without optimiser state or training data, then load it in a fresh Python process and obtain equivalent raw model outputs.

**Blocked by:** 03: Train with dropout and layer normalisation.

**Status:** resolved

- [x] Versioned metadata and numerical storage retain architecture configuration, parameters, required inference state, effective dtype, and dependency versions.
- [x] A fresh-process example loads a composed network with dropout and layer normalisation and reproduces inference within a declared tolerance.
- [x] A registered custom architecture/layer can be reconstructed; missing registrations, incompatible schema versions, and invalid stored shapes produce actionable errors.
- [x] Exports exclude optimiser state and training data and require no executable-object deserialisation.
- [x] Documentation distinguishes bare-network outputs from a future physical inference pipeline and states Python/package/JAX runtime requirements.
- [x] Public round-trip tests validate predictions and error behaviour without coupling to Orbax internal layout.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
