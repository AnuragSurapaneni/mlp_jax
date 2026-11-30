# Implementation validation

## Delivered scope

All twelve approved initial-release tickets are resolved. The public package supports MLP construction/composition, custom layers, dropout/layer normalisation, named parameter replacement and optimiser groups/freezing, array/restartable-batch training, validation/callbacks, custom losses/steps, versioned exports, and epoch-boundary checkpoint continuation.

Optional application modules provide training-only scaling and weighted POD, complete conditions-to-field exports, registered custom fitted transforms, named physical-output derivatives, and a synthetic thermochemical state pipeline with explicit ideal-gas/constant-cp closure and constraints. Full CNN/GNN and PDE-specific PINN implementations remain future work.

## Executed checks

- Full pytest suite: **23 passed**, in 77.52 seconds on the local CPU. Tests exercise public workflows, explicit parameter/state access, analytic numerical references, both precisions in isolated processes, and fresh-process artifact loading.
- Mypy: success across eight source modules.
- Ruff lint and formatting checks: pass for source, tests, and examples.
- Wheel and source distribution: built successfully from an isolated build environment.
- Fresh environment installed the wheel and pinned runtime dependencies. Training, inference export/load, and checkpoint restore/continuation passed outside the checkout; the imported module came from that environment’s site-packages. Synthetic regression MSE was approximately 0.001036.
- Six runnable examples passed: nonlinear regression, custom training with validation/callbacks, regularised MLP, synthetic POD, physical derivatives, and thermochemical retrieval.

The generic regression example achieved held-out MSE 0.00139 against baseline 0.59476. The synthetic POD example achieved relative weighted field error 0.00862, coefficient error 0.03012, POD truncation error approximately 1e-7, and baseline field error 0.28617. These are reproducible integration demonstrations, not real-CFD scientific accuracy claims.

## Review

Two independent review axes compared the implementation with the approved pre-implementation baseline. Standards review identified missing explicit test tolerances and three maintenance concerns; these were corrected. Specification review identified stale compiled optimiser behaviour following callback reconfiguration, missing custom-transform persistence, incomplete derivative precision coverage, and missing example coverage; regression tests and implementation/example changes resolved them. Follow-up reviews reported no remaining findings/blockers.

## Environment and limits

Local verification used Python 3.13.12, JAX/jaxlib 0.4.38, Flax 0.10.4, Optax 0.2.5, and Orbax 0.11.5 on x86_64 macOS CPU. These are deliberately pinned compatibility versions, not current-release support. The suite emitted 51 Flax State deprecation warnings; they are a known adapter-maintenance requirement, not suppressed failures.

A CPU CI workflow is provided for Python 3.11 and 3.13 on Linux, but remote CI has not run because no external repository is configured. GPU execution, cross-platform bitwise equivalence, mid-epoch recovery, current-backend migration, and real-data validation remain unverified or deferred as documented. Checkpoint continuation assumes the same runtime, dataset, batching, and reproducible external-factory behaviour.

## VTK and ONNX deployment

Validated on x86_64 macOS CPU with Python 3.11.10, the pinned JAX/Flax runtime,
VTK 9.7.2, ONNX 1.23.2, and Python ONNX Runtime 1.23.2. Native compilation used
Clang 19.1.7, VTK 9.7.2, ONNX Runtime C++ 1.22.2 and nlohmann_json 3.12.0 in a
temporary conda-forge prefix.

- Existing suite: `python -m pytest -q --ignore=tests/test_vtk_onnx.py`:
  **68 passed**, 148.15 seconds.
- Deployment suite: `MLP_JAX_CPP_BINARY=/tmp/mlp-jax-cpp-build/vtk_infer
  python -m pytest tests/test_vtk_onnx.py -q`: **20 passed**, 29.78 seconds.
  These run the compiled C++ executable, with no native tests skipped.
- Mypy: success across 14 source modules. Ruff: source, tests and examples pass;
  modified/new Python modules also pass the formatting check.
- Isolated `python -m build`: wheel and sdist built successfully. Wheel inspection
  confirms both new modules and both optional dependency extras are packaged.
- `python examples/vtk_pod_onnx.py /tmp/mlp-jax-vtk-demo`: complete synthetic
  VTK training/export example passed. Sparse held-out relative L2 was approximately
  `1.08e-7`; conditioning was approximately `1.30`.
- Compiled `vtk_infer PACKAGE --check` passed for both example packages, with
  maximum absolute differences of `0` (parameter POD) and `4.77e-7` (sparse POD).

Deployment tests cover float32/float64 and all four built-in MLP activations,
dynamic batches, physical reconstruction, explicit parameter tables, observation-only
input, point/cell fields and selected vector components, PVTU piece assembly,
PVD sequences, 2D/3D geometric sampling, rank-deficient sensors, mesh rejection
(including polyhedron face topology), unsupported export components and overwrite.
Flax State deprecation warnings remain visible.

These are synthetic integration checks, not validation against a user's CFD data.
Deployment currently requires a fixed ordered mesh, fixed sensor IDs, supported
built-in MLP/POD operations, and CPU ONNX Runtime. Geometry sampling selects
existing entries; it does not interpolate. Non-POD architectures can use the shared
VTK adapters but do not yet have ONNX lowering. See [usage and limits](vtk-onnx.md).
