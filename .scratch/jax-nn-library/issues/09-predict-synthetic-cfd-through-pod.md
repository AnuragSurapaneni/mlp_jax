# 09: Predict synthetic CFD fields through POD

**What to build:** Run a reproducible operating-conditions-to-steady-field workflow using training-only scaling, POD coefficients, and reconstruction on a fixed reference mesh.

**Blocked by:** 05: Train from batches with validation and callbacks.

**Status:** ready-for-agent

- [ ] A self-contained, clearly synthetic dataset groups snapshots by operating condition and splits simulations into training, validation, and held-out test cases.
- [ ] Fit input scaling, POD mean/basis, and coefficient scaling exclusively from training cases; a test shows held-out changes do not affect fitted assets.
- [ ] A public example trains an MLP on coefficients and returns reconstructed physical fields with explicit mesh identity, field layout, units, projection convention, and weighting.
- [ ] Report coefficient error, reconstructed-field error, POD truncation error, and a training-mean baseline on held-out cases under stated norms and weights.
- [ ] Check scaling inversion, projection/reconstruction consistency, field ordering, and shape validation through public interfaces.
- [ ] Keep CFD loading and mesh conversion in optional adapters; document the real-data adapter contract and state that synthetic success proves integration only.
