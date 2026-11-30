# VTK and ONNX effort map

Status: resolved

| Milestone | Status | Result |
| --- | --- | --- |
| Shared VTK ingestion and sampling | resolved | [Adapter](../../src/mlp_jax/vtk_data.py): fixed-mesh VTU/PVTU/PVD, field selection, parameters, coordinates/graphs, ID/line/box sampling and VTU/PVD output |
| Physical POD ONNX exports | resolved | [Exporter](../../src/mlp_jax/onnx_export.py), [SparsePOD](../../src/mlp_jax/cfd.py): preserved precision, affine scaling, reconstruction, manifest and held-out parity/quality |
| Native consumer and validation | resolved | [C++ consumer](../../examples/cpp/main.cpp), [example](../../examples/vtk_pod_onnx.py), [20 deployment checks](../../tests/test_vtk_onnx.py) including compiled execution |

See [the confirmed scope](spec.md) and [validation results](../../docs/validation.md#vtk-and-onnx-deployment).
