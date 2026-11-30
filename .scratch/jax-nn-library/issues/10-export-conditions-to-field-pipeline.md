# 10: Export the complete conditions-to-field pipeline

**What to build:** Load one inference bundle that accepts physical operating conditions and returns named reconstructed fields without manual preprocessing or POD reconstruction.

**Blocked by:** 07: Export and reload a standalone network; 09: Predict synthetic CFD fields through POD.

**Status:** resolved

- [x] The bundle contains the network, inference state, fitted input/target scaling, POD mean/basis, mesh and field schema, effective dtype, and version metadata.
- [x] Fresh-process loading reproduces complete pipeline predictions from the synthetic CFD/POD example within a stated tolerance.
- [x] Outputs expose named quantities with units and stable field ordering, and input/schema/mesh incompatibilities produce clear errors.
- [x] No training data or optimiser state is required or included; registered custom transform reconstruction follows the versioned factory contract.
- [x] Round-trip tests exercise physical input to physical output, including nontrivial inverse scaling and mean/basis reconstruction.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
