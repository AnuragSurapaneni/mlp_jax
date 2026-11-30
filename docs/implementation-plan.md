# Implementation plan

Status: proposed sequence for review. The approved current task produces this plan and backend evaluation; it does not implement the library.

## 0. Foundation decision

Read [backend evaluation](backend-evaluation.md) and run its comparison in an isolated environment. Record tested dependency versions and retain the executable comparison. Select the backend against explicit parameter/state access, custom layers, differentiation, optimiser grouping, and persistence. Document limitations and approve the public contracts in [the specification](implementation-spec.md).

Exit: backend recommendation is supported by cited documentation and clearly identified executable checks; unresolved checks are recorded rather than implied to pass.

## 1. Package and explicit core

Create `pyproject.toml`, `src/mlp_jax/`, `tests/`, and a setup README. Select supported Python/JAX versions from the actual compatibility check; declare runtime/test extras. Establish pytest and lightweight formatting/linting. Implement the public layer protocol, model initialisation/application, named parameter access, and explicit state/randomness.

Exit: a custom layer composes with standard layers; parameter replacement validates shapes/dtypes; training and inference state behaviour is tested. No application dependency is required to import the core.

## 2. Complete MLP training

Implement initial layer catalogue, model composition, array/batch input, optimiser adapters, parameter groups/freezing, metrics, validation, callbacks, and custom loss/step interfaces. Offer a simple trainer backed by explicit functional state. Validate dtype and seed handling.

Exit: a small nonlinear regression learns above the training-mean baseline; gradients and frozen/grouped updates pass numerical tests; dropout inference is deterministic under fixed inputs/state. Custom-step and custom-layer examples run through public interfaces.

## 3. Persistence before scientific packaging

Implement versioned architecture registration, training checkpoints, and network-only inference exports. Restore model/optimiser/random state and epoch-boundary data order. Add precise errors for unknown layers and incompatible schemas.

Exit: uninterrupted versus checkpoint-resumed training agrees within declared tolerance on a deterministic workload; a fresh process loads an inference artifact and reproduces predictions. No training dataset is bundled.

## 4. Synthetic CFD/POD integration

Generate a small reproducible, explicitly synthetic steady-field dataset grouped by operating condition. Fit POD and scaling only on training cases. Add fixed-mesh schemas, reconstruction, metrics, and a full inference bundle. Publish condition-to-field prediction and export/load examples.

Exit: examples run without private data; report coefficient error, reconstructed-field error, truncation error, and baseline on held-out cases. Check field ordering, units metadata, preprocessing inversion, and fresh-process inference. Describe synthetic results as software integration evidence.

## 5. Differentiation and physical contracts

Add advanced physical-output derivative helpers and an analytic coordinate-based example verifying first/second derivatives and parameter gradients through residual losses. Demonstrate explicit output constraints. Add a thermochemical output schema and closure contract without hard-wiring a chemistry package into the core.

Exit: derivative tests pass through scaling and reconstruction where mathematically defined; constraints are labelled enforced or measured. The documentation explains why discrete POD fields alone do not provide spatial derivatives.

## 6. Real CFD validation

Select an available real dataset with permission to use it. Agree the state variables, closure, mesh, condition coverage, simulation-level split, error norms, species/constraint metrics, and runtime targets. Build its adapter and compare the trained model with the baseline and POD truncation floor.

Exit: a reproducible report states provenance, split, configuration, errors, costs, and limits. Accuracy thresholds must be agreed for this dataset before claiming scientific acceptance.

## 7. Extend by complete applications

Add CNN support against a structured-grid task, then GNN support against a mesh/graph task. Each requires data-layout/batching contracts and a full example with meaningful tests. Add a PDE-specific PINN example through the existing loss/derivative interface. Schedule fuel and combustion-reactor-network applications only after their inputs, targets, constraints, and validation datasets are defined.

## Review checkpoints and deferred work

Review the foundation/API before phase 1, exported artifact contract before phase 3, and scientific validation protocol before phase 6. Keep architecture/configuration schemas small and versioned. Revisit decisions using concrete failing requirements rather than attempting transparent backend interchangeability.

Defer distributed training, automatic mixed precision, arbitrary Python-object serialisation, cross-framework compatibility, C++/non-Python deployment, changing geometries, and transient rollout to separately scoped work.

## Delivered Navier–Stokes extension

The structured-grid CNN, explicit mesh GNN, and coordinate PINN templates are
implemented. See [the extension guide](navier-stokes.md) for case-agnostic 2D/3D
steady/unsteady residuals, training contracts, examples, and validation limits.
Real CFD datasets and accuracy benchmarks remain separate work.
