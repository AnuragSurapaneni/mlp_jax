# 07: Export and reload a standalone network

**What to build:** Export a bare trained network without optimiser state or training data, then load it in a fresh Python process and obtain equivalent raw model outputs.

**Blocked by:** 03: Train with dropout and layer normalisation.

**Status:** ready-for-agent

- [ ] Versioned metadata and numerical storage retain architecture configuration, parameters, required inference state, effective dtype, and dependency versions.
- [ ] A fresh-process example loads a composed network with dropout and layer normalisation and reproduces inference within a declared tolerance.
- [ ] A registered custom architecture/layer can be reconstructed; missing registrations, incompatible schema versions, and invalid stored shapes produce actionable errors.
- [ ] Exports exclude optimiser state and training data and require no executable-object deserialisation.
- [ ] Documentation distinguishes bare-network outputs from a future physical inference pipeline and states Python/package/JAX runtime requirements.
- [ ] Public round-trip tests validate predictions and error behaviour without coupling to Orbax internal layout.
