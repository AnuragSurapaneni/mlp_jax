# VTK training data and ONNX deployment

Install optional Python dependencies with `python -m pip install -e '.[dev,vtk,onnx]'`.
The core package does not import VTK, ONNX, or ONNX Runtime during ordinary training.
Exports use standard ONNX opset 18, IR 8; lowering covers the exact built-in
MLP/Sequential, Linear, Tanh, ReLU, Sigmoid, SiLU and inference Dropout types.
Custom layers, custom transforms, LayerNorm, convolution and graph ONNX exports
are rejected rather than approximated. Existing Python/JAX persistence is unchanged.

## Shared data adapters

```python
from mlp_jax.vtk_data import VTKField, load_vtk, time_split

data = load_vtk("cases.pvd", [VTKField("pressure", "point", unit="Pa")])
train, validation, test = time_split(len(data.values))
schema = data.schema()
```

VTU and assembled PVTU snapshots, PVD time collections, and explicit sequences of
VTU/PVTU paths are accepted. A PVD must reference one VTU/PVTU per time; multipart
collections should reference a PVTU assembling the pieces. PVD entries are sorted
by finite, unique time. Explicit sequences retain their given order. Snapshot IDs
are resolved absolute paths. Polyhedron face topology is included in mesh checks.
PVTU piece assembly must produce the same ordered mesh in every
snapshot; the adapter does not merge duplicate piece-boundary points.

Geometry, cell types, connectivity and ordering must match exactly. A SHA256 mesh
identity records the ordered geometry/topology. Field values never enter that hash.
Named fields must share one explicit point/cell association; use VTK's conversion
filters explicitly before loading mixed associations. Optional `components=(0,2)`
selects ordered vector components. Missing fields, changing component counts and
nonfinite values fail. Units are supplied metadata; they are not inferred or converted.

All training APIs can consume the adapter's outputs using their usual interfaces:

| Model workflow | Adapter output |
| --- | --- |
| POD | `data.values`: `(snapshots, mesh entries, channels)` and `data.schema()` |
| Pointwise MLP | `data.values.reshape(-1, channels)` and explicitly selected targets |
| Coordinate field/PINN | `data.coordinates` plus a snapshot's values and explicit constraints |
| MeshGNN | `data.point_graph(snapshot=i)`; bidirectional cell-neighbour point graph |
| Conv2D/UNet2D | Explicitly map a compatible structured mesh to the model's image layout |

There is no implicit interpolation from arbitrary unstructured grids into images.
Graph construction uses all pairs of points within each cell and returns coordinate
differences as edge features. Cell-associated graphs need a caller-supplied graph
construction policy. Models never read files internally.

`data.parameters(table, names)` accepts an explicit dictionary mapping every
`data.snapshot_ids` entry to named simulation parameters. No filename parsing occurs.
`time_split` provides contiguous chronological train/validation/test segments with
at least two training snapshots. Persist the IDs and indices, as the example does.
Fit POD and scalers only on training data; use validation data for model selection
and separate test data for final exported parity/physical quality measurements.

## Geometric sampling and sparse reconstruction

```python
from mlp_jax.cfd import POD, SparsePOD

ids, observed = data.sample(line=([0, 0, 0], [1, 0, 0]), tolerance=0.01)
# Alternatives: data.sample(ids=[12, 30, 51]); data.sample(box=(lower, upper))
pod = POD(rank=2).fit(data.values[train])
sparse = SparsePOD(pod, ids, data.schema())
prediction = sparse.predict_array(observed[test])
manifest = sparse.export_onnx("sparse-export", data, validation_fields=data.values[test])
```

Lines select entries within the tolerance of a finite segment (including endpoints);
boxes select inclusive bounds. Coordinates can be 2D or 3D; VTK returns 3D positions,
so specify all three coordinates even for a planar mesh. Sampling selects existing
points or VTK cell centres, with no interpolation. Explicit IDs preserve caller order;
geometric selections preserve mesh order. Sensors observe all selected field channels.

Sparse reconstruction solves `(observations - sampled_mean) = coefficients @
sampled_basis.T` using a fixed pseudoinverse. It recovers the **same observed field(s)**
over the original mesh, not another unobserved variable. Construction freezes the
fitted POD arrays; do not mutate/refit its schema afterwards. A dtype-aware singular
value threshold rejects rank-deficient sensors. Condition number is reported;
large values indicate sensitivity to measurement noise. No accuracy threshold is
silently imposed: assess reported held-out RMSE and relative L2 per channel against
your physical requirements. No noise regularisation is applied in this release.

## Parameter-driven prediction

```python
from mlp_jax import MLP, Trainer
from mlp_jax.cfd import PODSurrogate

x = data.parameters(parameter_table, ["inlet_velocity"])
surrogate = PODSurrogate(Trainer(MLP(1, [16], 2)), schema, ["inlet_velocity"], rank=2)
surrogate.fit(x[train], data.values[train], epochs=200,
              validation_data=(x[validation], data.values[validation]))
surrogate.export_onnx("parameter-export", data,
                      validation_inputs=x[test], validation_fields=data.values[test])
```

The export contains fitted input scaling, network inference, inverse coefficient
scaling and physical POD reconstruction. Sparse and parameter exports are separate
contracts. Both preserve float32 or float64; enable `jax_enable_x64` before float64
training. Export requires nonempty held-out fixtures, runs Python ONNX Runtime parity
before publishing atomically to a new directory, and includes:

- `model.onnx`: dynamic batch input `inputs`, physical output `fields` in C order.
- `manifest.json`: kind, dtype/shapes, field names/units, components/association,
  ordered sensors or parameter names, mesh identity, physical metrics and tolerances.
- `mesh.vtu`: geometry/topology only, without original field values.
- `parity.json`: representative inputs and expected original-pipeline predictions.

Parity tolerances are `rtol=2e-5, atol=2e-6` for float32 and `rtol=1e-10,
atol=1e-11` for float64. These test implementation agreement; physical reconstruction
accuracy is reported separately. Parity fixtures contain physical data, so select
appropriate representative cases before sharing an export.

## Build and run the standalone C++ consumer

Install VTK development libraries, ONNX Runtime C++ and nlohmann_json. For example,
in an isolated conda-forge prefix, install `vtk-base vtk-io-ffmpeg onnxruntime-cpp
nlohmann_json` (the FFmpeg companion may be needed by VTK's imported CMake targets).

```bash
cmake -S examples/cpp -B /tmp/mlp-cpp-build \
  -DCMAKE_PREFIX_PATH=/path/to/native-prefix \
  -DONNXRUNTIME_ROOT=/path/to/native-prefix
cmake --build /tmp/mlp-cpp-build -j2
python examples/vtk_pod_onnx.py /tmp/vtk-demo
/tmp/mlp-cpp-build/vtk_infer /tmp/vtk-demo/parameter_pod --check
/tmp/mlp-cpp-build/vtk_infer /tmp/vtk-demo/sparse_pod --check
/tmp/mlp-cpp-build/vtk_infer /tmp/vtk-demo/sparse_pod \
  --inputs /tmp/vtk-demo/observations.json --output /tmp/reconstructed
```

`--inputs` JSON is `{"inputs": [...], "times": [...]}`; times are optional and default
to batch indices. Parameter shape is `(batch, parameters)` in manifest order;
observation shape is `(batch, sensors, channels)`. Observation-only inference
requires no full-field source file. The executable requires no Python/JAX runtime.

For extracting observations from complete files, use `--vtk cases.pvd` instead of
`--inputs`. For parameter-driven inference on those meshes, also provide
`--parameters parameters.json` with exact resolved snapshot-path keys and named
parameter values. Every input mesh is checked against the packaged geometry,
topology and ordering before inference. Unknown sensor locations are not accepted.

Outputs are grouped scalar/vector arrays on the original mesh, as VTU files plus
`predictions.pvd`. Selected vector components retain their manifest ordering in the
output array. Original unrelated fields are not copied. Existing outputs require
`--overwrite`. Both Python `write_fields` and the native tool preserve association.
When reloading an output, select its densely packed components (or use
`components=None`), rather than the original source's component indices.
The current command batches a sequence in memory; split very large sequences into
manageable collections.

Run native integration tests after building:

```bash
MLP_JAX_CPP_BINARY=/tmp/mlp-cpp-build/vtk_infer python -m pytest tests/test_vtk_onnx.py
```

The tests exercise both dtypes and four MLP activations, C++ parity, PVD inference,
observation-only inference, explicit parameter tables, mesh rejection and overwrite.
Without the environment variable, Python export tests still run; native-only tests
skip explicitly. The optional test module skips when VTK/ONNX extras are absent.

Implementation references: [ONNX model helpers](https://onnx.ai/onnx/api/helper.html),
[ONNX Runtime C++ sample](https://github.com/microsoft/onnxruntime/blob/main/samples/cxx/main.cc),
and [VTK XML format documentation](https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html).
