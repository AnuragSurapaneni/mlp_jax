# 10: Export the complete conditions-to-field pipeline

**What to build:** Load one inference bundle that accepts physical operating conditions and returns named reconstructed fields without manual preprocessing or POD reconstruction.

**Blocked by:** 07: Export and reload a standalone network; 09: Predict synthetic CFD fields through POD.

**Status:** ready-for-agent

- [ ] The bundle contains the network, inference state, fitted input/target scaling, POD mean/basis, mesh and field schema, effective dtype, and version metadata.
- [ ] Fresh-process loading reproduces complete pipeline predictions from the synthetic CFD/POD example within a stated tolerance.
- [ ] Outputs expose named quantities with units and stable field ordering, and input/schema/mesh incompatibilities produce clear errors.
- [ ] No training data or optimiser state is required or included; registered custom transform reconstruction follows the versioned factory contract.
- [ ] Round-trip tests exercise physical input to physical output, including nontrivial inverse scaling and mean/basis reconstruction.
