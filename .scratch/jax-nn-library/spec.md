# JAX neural-network library for CFD reduced-order modelling

Status: ready-for-agent

## Problem Statement

Researchers training neural networks on CFD data need straightforward model construction, training, and deployment without repeatedly managing JAX parameters, random keys, transformations, and serialisation. They also need advanced control when developing custom layers, optimisation procedures, and physics losses. A convenient interface must preserve that control and correctly carry scientific preprocessing into inference.

## Solution

Provide a general JAX neural-network library with familiar model composition and a high-level trainer, backed by an explicit advanced interface. Complete the MLP workflow first, using steady, fixed-mesh CFD reduced through POD as the first application. Export a callable inference bundle that converts operating conditions into named physical fields, including thermochemical outputs when their schema and closure are declared. Keep the core independent of CFD formats and chemistry packages, with extension contracts for CNNs, GNNs, and PINN training.

## User Stories

1. As a researcher, I want to construct an MLP from input size, hidden sizes, activation, and output size, so that I can start an experiment quickly.
2. As a researcher, I want familiar layer composition, so that I can adapt architectures without learning backend internals.
3. As a researcher, I want standard initialisers and smooth activations, so that I can build numerical and derivative-based models.
4. As a researcher, I want dropout and layer normalisation, so that I can control regularisation and hidden representations.
5. As a researcher, I want to train directly from arrays, so that small datasets require little setup.
6. As a researcher, I want a batch-iterator interface, so that datasets need not fit in memory.
7. As a researcher, I want validation, metrics, and callbacks, so that I can monitor and control experiments.
8. As a researcher, I want inference mode handled automatically, so that predictions do not apply training-only randomness or update state.
9. As a researcher, I want explicit seed and precision settings, so that I can reproduce experiments within documented numerical limits.
10. As an advanced user, I want separate parameters, model state, and random state, so that I can control functional computation.
11. As an advanced user, I want to inspect named parameters, so that I can understand and modify a model.
12. As an advanced user, I want validated parameter replacement and custom initialisation, so that I can initialise scientific architectures deliberately.
13. As an advanced user, I want to freeze selected parameters, so that fine-tuning preserves them even when weight decay is enabled.
14. As an advanced user, I want optimiser groups, so that different model components can use different update rules.
15. As an advanced user, I want a documented custom-layer protocol, so that I can extend the library without changing the trainer.
16. As an advanced user, I want custom losses, so that I can express data and physics objectives.
17. As an advanced user, I want a replaceable training step, so that I can change optimisation while retaining orchestration.
18. As an advanced user, I want access to JAX arrays and transformations, so that abstraction does not block research.
19. As a physics modeller, I want first and second input derivatives, so that I can construct differentiable residuals.
20. As a physics modeller, I want gradients through derivative-based losses, so that those residuals can train model parameters.
21. As a CFD researcher, I want operating conditions mapped to POD coefficients, so that I can predict reduced representations of steady fields.
22. As a CFD researcher, I want fitted scaling and POD reconstruction managed together, so that inference returns physical fields correctly.
23. As a CFD researcher, I want training-only preprocessing fits, so that held-out simulations do not leak into model construction.
24. As a CFD researcher, I want simulation-level dataset splits, so that evaluation measures generalisation to held-out cases.
25. As a CFD researcher, I want coefficient, field, and POD truncation errors, so that I can separate learning error from representation error.
26. As a thermochemistry researcher, I want named quantities, units, and species ordering, so that model outputs are interpretable.
27. As a thermochemistry researcher, I want supplied, predicted, and derived quantities distinguished, so that retrieving a state uses an explicit closure.
28. As a physics modeller, I want configurable output constraints and violation metrics, so that I know what is enforced and what is merely measured.
29. As a researcher, I want resumable checkpoints, so that training can continue with its parameters, optimiser, model, and random state intact.
30. As an application user, I want a model-only inference export without training machinery, so that I can retrieve its declared physical outputs.
31. As an application user, I want inference bundles to include scaling, POD assets, and schemas, so that deployment does not require manual reconstruction.
32. As an application user, I want clear errors for incompatible artifacts and missing custom-layer registrations, so that load failures are actionable.
33. As a contributor, I want synthetic examples that run without private data, so that I can validate the complete workflow.
34. As a researcher, I want real-data acceptance criteria kept separate from synthetic demonstrations, so that integration success is not mistaken for scientific accuracy.
35. As a future CNN user, I want structured-grid data contracts, so that channel ordering and boundaries are explicit.
36. As a future GNN user, I want explicit graph inputs and adapter-owned mesh conversion, so that graph modelling remains independent of solver formats.
37. As a future PINN user, I want physics training through the existing model and loss interfaces, so that I do not need a separate layer family.

## Implementation Decisions

- Separate general layers, model composition, training orchestration, parameter controls, fitted transforms, derivatives, persistence, and optional CFD application support. No implementation exists yet; these are new responsibilities.
- Use Flax NNX with direct Optax integration and an isolated Orbax persistence adapter as the recommended foundation. Confirm current supported dependency versions before committing the implementation; the existing probe verifies only an older host-compatible stack.
- Keep the routine workflow focused on model construction, trainer configuration, fitting, and prediction. Provide explicit initialisation/application and training-state interfaces underneath it. Final method signatures and package naming remain provisional.
- Initial layers comprise linear layers, standard activations including smooth tanh, sequential composition, MLPs, dropout, and layer normalisation. Standard and custom layers share the public protocol.
- Separate architecture configuration, trainable parameters, non-parameter state, optimiser state, randomness, and progress. Define random-key splitting and state-update ownership explicitly. Prediction disables training-only behaviour.
- Provide stable named parameter selection, shape/dtype-checked replacement, initialisation controls, freezing, and optimiser groups. Frozen parameters must receive no updates. Reject ambiguous group rules; changing groups requires explicit optimiser-state handling.
- Accept in-memory arrays and restartable batch iterators with inputs, optional targets, and auxiliary numerical data. Specify batch structure, epoch behaviour, and sample-weighted metric aggregation.
- Custom losses and complete custom steps remain compatible with validation, logging, callbacks, and persistence. A step consumes and returns explicit training state and metrics.
- Support single-device float32 and float64 with explicit early precision configuration. Document seed guarantees and numerical tolerances without promising cross-platform bitwise equality.
- First application: fixed-length operating conditions predict POD coefficients for steady fields on a fixed reference mesh. Fit scaling and POD on training simulations only. Record mean, basis, mesh identity, field layout, units, projection convention, and weighting.
- Thermochemical outputs use a named, versioned schema declaring supplied, predicted, and derived quantities, species ordering, and closure requirements. Chemistry dependencies stay optional. A generic synthetic scalar-field example does not establish thermochemical validity.
- Physics constraints are application-configured transforms, losses, or metrics. Distinguish enforced from measured constraints and assess nonlinear transforms applied after POD reconstruction.
- Derivative helpers expose physical-output derivatives through differentiable preprocessing and reconstruction. Define pointwise/batch semantics and support parameter gradients through second input derivatives. Discrete POD fields do not alone supply spatial derivatives; those require a differentiable coordinate representation.
- Training checkpoints include model/configuration, parameters, model and optimiser state, randomness, progress, versions, and preprocessing provenance. Initially guarantee epoch-boundary continuation under documented runtime/data-order assumptions; mid-epoch recovery requires a resumable iterator.
- Provide both bare-network export and a complete inference bundle. The latter includes required scaling, POD assets, schemas, and property assets and returns physical outputs directly. Omit optimiser state and training data. Python, this package, and compatible JAX dependencies remain runtime requirements.
- Use versioned metadata, numerical storage, and registered architecture factories. Custom layers require their registered implementation; arbitrary executable-object deserialisation is outside the interchange contract.
- Stage delivery as explicit core, complete MLP training, persistence, synthetic POD integration, derivative/physical contracts, and real CFD validation. Extend CNN/GNN and application-specific PINN workflows afterward.

## Testing Decisions

- The user confirmed the primary seam: public train → predict → export/load. Prefer end-to-end observable results over backend object structure or private helper assertions.
- Test model composition, trainer, preprocessing/reconstruction, and persistence together on small deterministic datasets. Verify learning against a training-mean baseline and fresh-process export/load agreement within declared tolerances.
- Use focused public-API numerical tests where end-to-end training cannot isolate correctness: analytic gradients and second derivatives, parameter replacement validation, freezing under weight decay, optimiser groups, and state transitions.
- Verify custom layers and custom steps through the same public workflows as built-ins. Test dropout train/evaluation behaviour and stateful/stochastic checkpoint continuation, including random-stream and epoch data-order recovery.
- Test float32 and float64 in separate processes. Define tolerances explicitly and run supported-version checks before documenting a compatibility range.
- Test preprocessing leakage protection, scaling inversion, POD projection/reconstruction, field ordering, units/species metadata, output constraints, and incompatible-artifact errors through public interfaces.
- Prior art consists only of the executable backend probe: custom affine/tanh computation, JIT training, frozen bias, finite second derivative, and deterministic checkpoint restoration. There is no existing library test suite. The probe does not establish stochastic continuation, full inference export, scientific accuracy, or current-release compatibility.
- Synthetic acceptance reports held-out coefficient error, reconstructed-field error, POD truncation error, and a baseline with explicit norms. Real CFD acceptance requires dataset provenance, simulation-level splits, physical schema, closure, error/runtime targets, and constraint metrics agreed before scientific claims.

## Out of Scope

Initial delivery excludes full CNN/GNN implementations, a PDE-specific PINN framework, transient prediction, changing geometries, distributed training, automated mixed precision, PyTorch/TensorFlow drop-in compatibility, arbitrary Python-object serialisation, and non-Python deployment. Fuel formulation optimisation and combustion-reactor-network applications require separately scoped datasets and validation. Real-data accuracy thresholds remain a later dataset-specific decision rather than invented acceptance numbers.

## Further Notes

This specification synthesises the completed design interview and confirmed testing boundaries. It does not itself authorise library implementation. The detailed design, staged plan, and cited backend evaluation remain supporting material.

The backend comparison passed for three candidates on an older macOS-compatible dependency stack. Current-version compatibility, stateful/stochastic continuation, and application export remain implementation gates.

Published to the configured local Markdown tracker with `Status: ready-for-agent`. This local tracker does not require Git metadata or an external remote. The published specification is the authoritative issue body; the earlier design documents remain supporting material.
