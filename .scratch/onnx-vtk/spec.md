# VTK data and POD ONNX deployment

Status: resolved

Confirmed scope: shared optional VTK adapters while preserving array APIs; VTU/PVTU
snapshots and PVD sequences; explicit field components and point/cell association;
fixed geometry, topology and ordering; explicit simulation-parameter tables;
ID, finite-line/tolerance and axis-aligned-box sampling of existing mesh entries.

Two self-contained ONNX packages: parameter-driven MLP/POD physical prediction,
and fixed-sensor least-squares POD reconstruction. Include affine transforms,
POD reconstruction, original precision, manifest, mesh and ordered sensor IDs.
Support observation-only inference. Reject unsupported transforms/layers and
rank-deficient sensors; report conditioning and held-out error per field.

C++ CPU consumer uses ONNX Runtime, CMake and VTK. Outputs VTU/PVD with explicit
overwrite. Require compiled dtype-aware parity checks against original inference.
Training-only preprocessing and reproducible contiguous held-out time splits.

Milestones: (1) VTK ingestion/sampling, (2) POD exports, (3) C++ workflow and
end-to-end validation, with documentation and runnable examples.

## Answer

Implemented all three milestones. See [the effort map](map.md),
[usage documentation](../../docs/vtk-onnx.md), and
[executed validation](../../docs/validation.md#vtk-and-onnx-deployment).
