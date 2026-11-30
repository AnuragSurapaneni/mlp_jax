"""Optional public VTK/POD deployment workflows, including native consumer checks."""

import json
import os
import subprocess

import numpy as np
import pytest

vtk = pytest.importorskip("vtk")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from mlp_jax import MLP, Trainer, Layer  # noqa: E402
from mlp_jax.cfd import POD, PODSurrogate, SparsePOD, StandardScaler  # noqa: E402
from mlp_jax.vtk_data import (  # noqa: E402
    VTKField,
    load_vtk,
    mesh_identity,
    read_mesh,
    select_ids,
    time_split,
    write_fields,
    write_mesh,
)


@pytest.fixture
def series(tmp_path):
    from vtk.util.numpy_support import numpy_to_vtk

    mesh = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    for y in (0.0, 1.0):
        for x in (0.0, 1.0, 2.0):
            points.InsertNextPoint(x, y, 0)
    mesh.SetPoints(points)
    for indices in ((0, 1, 4, 3), (1, 2, 5, 4)):
        cell = vtk.vtkQuad()
        for j, index in enumerate(indices):
            cell.GetPointIds().SetId(j, index)
        mesh.InsertNextCell(cell.GetCellType(), cell.GetPointIds())
    paths = []
    for i, x in enumerate(np.linspace(-1, 1, 10)):
        values = np.column_stack([2 + x * np.arange(1, 7), 3 + x**2 * np.arange(6, 0, -1)])
        array = numpy_to_vtk(values, deep=True)
        array.SetName("velocity")
        mesh.GetPointData().AddArray(array)
        cell_array = numpy_to_vtk(np.array([x, 2 * x]), deep=True)
        cell_array.SetName("pressure")
        mesh.GetCellData().AddArray(cell_array)
        path = tmp_path / f"case_{i}.vtu"
        write_mesh(path, mesh)
        paths.append(path)
    pvd = tmp_path / "cases.pvd"
    pvd.write_text(
        '<VTKFile type="Collection"><Collection>'
        + "".join(
            f'<DataSet timestep="{i}" part="0" file="{p.name}"/>' for i, p in enumerate(paths)
        )
        + "</Collection></VTKFile>"
    )
    return pvd, paths


def test_vtk_series_fields_sampling_graph_and_roundtrip(series, tmp_path):
    pvd, paths = series
    data = load_vtk(pvd, [VTKField("velocity", unit="m/s")])
    assert data.values.shape == (10, 6, 2)
    assert data.channel_names == ["velocity[0]", "velocity[1]"]
    np.testing.assert_array_equal(select_ids(data.coordinates, ids=[4, 0]), [4, 0])
    ids, observations = data.sample(line=([0, 0, 0], [2, 0, 0]), tolerance=0)
    np.testing.assert_array_equal(ids, [0, 1, 2])
    assert observations.shape == (10, 3, 2)
    np.testing.assert_array_equal(
        select_ids(data.coordinates, box=([1, 0, 0], [2, 1, 0])), [1, 2, 4, 5]
    )
    from mlp_jax.graphs import validate_graph

    validate_graph(data.point_graph())
    train, val, test = time_split(len(data.values))
    assert train[-1] < val[0] < test[0]
    table = {key: {"condition": float(i)} for i, key in enumerate(data.snapshot_ids)}
    np.testing.assert_array_equal(data.parameters(table, ["condition"])[:, 0], np.arange(10))
    with pytest.raises(ValueError, match="table"):
        data.parameters({}, ["condition"])
    write_fields(tmp_path / "out", data, data.values, times=data.times)
    restored = load_vtk(tmp_path / "out/predictions.pvd", data.fields)
    np.testing.assert_array_equal(restored.values, data.values)
    assert restored.mesh_id == data.mesh_id
    with pytest.raises(FileExistsError):
        write_fields(tmp_path / "out", data, data.values)
    write_fields(tmp_path / "out", data, data.values, overwrite=True)
    subset = load_vtk(paths, [VTKField("velocity", components=(1,))])
    assert subset.channel_names == ["velocity[1]"]
    np.testing.assert_array_equal(subset.values[..., 0], data.values[..., 1])
    cells = load_vtk(pvd, [VTKField("pressure", association="cell")])
    assert cells.coordinates.shape == (2, 3)
    assert cells.values.shape == (10, 2, 1)
    with pytest.raises(ValueError, match="association"):
        load_vtk(pvd, [VTKField("velocity"), VTKField("pressure", "cell")])


def test_parallel_vtu_reader_assembles_pieces(series, tmp_path):
    from vtk.util.numpy_support import numpy_to_vtk

    mesh = read_mesh(series[1][0])
    pieces = []
    for i in range(2):
        piece = vtk.vtkUnstructuredGrid()
        points = vtk.vtkPoints()
        points.InsertNextPoint(i, 0, 0)
        piece.SetPoints(points)
        cell = vtk.vtkVertex()
        cell.GetPointIds().SetId(0, 0)
        piece.InsertNextCell(cell.GetCellType(), cell.GetPointIds())
        value = numpy_to_vtk(np.array([i + 2.0]))
        value.SetName("s")
        piece.GetPointData().AddArray(value)
        path = tmp_path / f"piece{i}.vtu"
        write_mesh(path, piece)
        pieces.append(path)
    pvtu = tmp_path / "parallel.pvtu"
    pvtu.write_text(
        '<VTKFile type="PUnstructuredGrid"><PUnstructuredGrid GhostLevel="0">'
        '<PPointData><PDataArray type="Float64" Name="s"/></PPointData>'
        '<PPoints><PDataArray type="Float32" NumberOfComponents="3"/></PPoints>'
        + "".join(f'<Piece Source="{p.name}"/>' for p in pieces)
        + "</PUnstructuredGrid></VTKFile>"
    )
    dataset = load_vtk(pvtu, [VTKField("s")])
    np.testing.assert_array_equal(dataset.values.reshape(-1), [2, 3])
    mesh.GetPoints().SetPoint(0, -1, 0, 0)
    changed = tmp_path / "changed.vtu"
    write_mesh(changed, mesh)
    with pytest.raises(ValueError, match="Mesh"):
        load_vtk([series[1][0], changed], [VTKField("velocity")])


@pytest.mark.parametrize(
    "selection",
    [
        dict(ids=[-1]),
        dict(ids=[0, 0]),
        dict(ids=[0.5]),
        dict(line=([0, 0], [0, 0]), tolerance=0),
        dict(box=([2, 2], [3, 3])),
    ],
)
def test_invalid_sampling(selection):
    with pytest.raises(ValueError):
        select_ids(np.array([[0.0, 0.0], [1.0, 0.0]]), **selection)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("activation", ["tanh", "relu", "sigmoid", "silu"])
def test_parameter_and_sparse_export_physical_parity(series, tmp_path, dtype, activation):
    import jax

    # Context restores the process setting after each precision case.
    with jax.experimental.enable_x64(dtype == "float64"):
        data = load_vtk(series[0], [VTKField("velocity")], dtype=dtype)
        x = np.linspace(-1, 1, len(data.values), dtype=dtype)[:, None]
        train, val, test = time_split(len(x))
        surrogate = PODSurrogate(
            Trainer(MLP(1, [4], 2, activation), dtype=dtype), data.schema(), ["condition"], 2
        )
        surrogate.fit(
            x[train], data.values[train], epochs=2, validation_data=(x[val], data.values[val])
        )
        path = tmp_path / "parameter"
        manifest = surrogate.export_onnx(
            path, data, validation_inputs=x[test], validation_fields=data.values[test]
        )
        assert manifest["dtype"] == dtype
        assert manifest["kind"] == "parameter_pod"
        assert (path / "mesh.vtu").exists()
        session = ort.InferenceSession(str(path / "model.onnx"))
        for indices in (test[:1], test):
            np.testing.assert_allclose(
                session.run(None, {"inputs": x[indices]})[0],
                surrogate.predict_array(x[indices]),
                **manifest["tolerances"],
            )
        sparse = SparsePOD(surrogate.pod, [0, 2, 5], data.schema())
        np.testing.assert_allclose(
            sparse.predict_array(sparse.observations(data.values[test])),
            data.values[test],
            atol=2e-5,
            rtol=2e-5,
        )
        assert sparse.evaluate(data.values[test])["condition_number"] >= 1
        sparse_path = tmp_path / "sparse"
        sparse.export_onnx(sparse_path, data, validation_fields=data.values[test])
        session = ort.InferenceSession(str(sparse_path / "model.onnx"))
        observed = sparse.observations(data.values[test[:1]])
        np.testing.assert_allclose(
            session.run(None, {"inputs": observed})[0],
            sparse.predict_array(observed),
            **manifest["tolerances"],
        )
        with pytest.raises(FileExistsError):
            sparse.export_onnx(sparse_path, data, validation_fields=data.values[test])
        binary = os.environ.get("MLP_JAX_CPP_BINARY")
        if binary:
            for package in (path, sparse_path):
                subprocess.run([binary, str(package), "--check"], check=True)
            output = tmp_path / "native"
            subprocess.run(
                [binary, str(sparse_path), "--vtk", str(series[0]), "--output", str(output)],
                check=True,
            )
            prediction = load_vtk(output / "predictions.pvd", data.fields, dtype=dtype)
            np.testing.assert_allclose(
                prediction.values,
                sparse.predict_array(sparse.observations(data.values)),
                **manifest["tolerances"],
            )
            observations_file = tmp_path / "observations.json"
            observations_file.write_text(json.dumps({"inputs": observed.tolist()}))
            subprocess.run(
                [
                    binary,
                    str(sparse_path),
                    "--inputs",
                    str(observations_file),
                    "--output",
                    str(tmp_path / "native_observations"),
                ],
                check=True,
            )
            parameters_file = tmp_path / "parameters.json"
            parameters_file.write_text(
                json.dumps(
                    {
                        key: {"condition": float(value)}
                        for key, value in zip(data.snapshot_ids, x[:, 0])
                    }
                )
            )
            subprocess.run(
                [
                    binary,
                    str(path),
                    "--vtk",
                    str(series[0]),
                    "--parameters",
                    str(parameters_file),
                    "--output",
                    str(tmp_path / "native_parameters"),
                ],
                check=True,
            )


def test_sparse_rank_failure_and_export_rejections(series, tmp_path):
    data = load_vtk(series[0], [VTKField("velocity", components=(0,))])
    pod = POD(2).fit(data.values[:6])
    with pytest.raises(ValueError, match="Rank-deficient"):
        SparsePOD(pod, [0], data.schema())
    x = np.arange(6, dtype=np.float32)[:, None]
    model = PODSurrogate(Trainer(MLP(1, [2], 1)), data.schema(), ["x"], 1)
    model.fit(x, data.values[:6], epochs=1)

    class Unsupported(StandardScaler):
        pass

    model.input_scaler = Unsupported().fit(x)
    with pytest.raises(ValueError, match="Unsupported ONNX transform"):
        model.export_onnx(
            tmp_path / "bad", data, validation_inputs=x, validation_fields=data.values[:6]
        )
    assert not (tmp_path / "bad").exists()
    model.input_scaler = StandardScaler().fit(x)

    class CustomLayer(Layer):
        pass

    original = model.trainer.model
    model.trainer.model = CustomLayer()
    with pytest.raises(ValueError, match="Unsupported ONNX layer"):
        model.export_onnx(
            tmp_path / "bad", data, validation_inputs=x, validation_fields=data.values[:6]
        )
    model.trainer.model = original
    model.schema.mesh_id = "wrong"
    with pytest.raises(ValueError, match="mesh"):
        model.export_onnx(
            tmp_path / "bad", data, validation_inputs=x, validation_fields=data.values[:6]
        )
    assert mesh_identity(read_mesh(series[1][0])) == data.mesh_id


def test_native_rejects_overwrite_and_wrong_mesh(series, tmp_path):
    binary = os.environ.get("MLP_JAX_CPP_BINARY")
    if not binary:
        pytest.skip("Set MLP_JAX_CPP_BINARY to run compiled consumer checks")
    data = load_vtk(series[0], [VTKField("velocity")])
    sparse = SparsePOD(POD(2).fit(data.values[:6]), [0, 2, 5], data.schema())
    package = tmp_path / "sparse"
    sparse.export_onnx(package, data, validation_fields=data.values[8:])
    args = [binary, str(package), "--vtk", str(series[1][0]), "--output", str(tmp_path / "out")]
    subprocess.run(args, check=True)
    assert subprocess.run(args, capture_output=True).returncode != 0
    subprocess.run([*args, "--overwrite"], check=True)
    mesh = read_mesh(series[1][0])
    mesh.GetPoints().SetPoint(0, 100, 0, 0)
    changed = tmp_path / "changed.vtu"
    write_mesh(changed, mesh)
    result = subprocess.run(
        [binary, str(package), "--vtk", str(changed), "--output", str(tmp_path / "wrong")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "mesh" in result.stderr.lower()


def test_native_cell_fields_and_selected_vector_components(series, tmp_path):
    binary = os.environ.get("MLP_JAX_CPP_BINARY")
    if not binary:
        pytest.skip("Set MLP_JAX_CPP_BINARY to run compiled consumer checks")
    for field in (VTKField("pressure", "cell"), VTKField("velocity", components=(1,))):
        data = load_vtk(series[0], [field])
        sparse = SparsePOD(POD(1).fit(data.values[:6]), [0], data.schema())
        package = tmp_path / field.name
        sparse.export_onnx(package, data, validation_fields=data.values[8:])
        output = tmp_path / (field.name + "_out")
        subprocess.run(
            [binary, str(package), "--vtk", str(series[0]), "--output", str(output)], check=True
        )
        # Output arrays densely pack the selected original components.
        result = load_vtk(output / "predictions.pvd", [VTKField(field.name, field.association)])
        np.testing.assert_allclose(
            result.values,
            sparse.predict_array(sparse.observations(data.values)),
            rtol=2e-5,
            atol=2e-6,
        )


def test_sampling_volume_and_sensor_underdetermination():
    from mlp_jax.cfd import FieldSchema

    coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1.0], [2.0, 2.0, 2.0]])
    np.testing.assert_array_equal(select_ids(coordinates, box=([0, 0, 0], [1, 1, 1])), [0, 1, 2])
    np.testing.assert_array_equal(
        select_ids(coordinates, line=([0, 0, 0], [0, 0, 1]), tolerance=0), [0, 2]
    )
    # Two sensors can still see only one of two independent modes.
    from types import SimpleNamespace

    pod = SimpleNamespace(
        sample_shape=(3, 1),
        rank=2,
        basis=np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], np.float32),
        mean=np.zeros(3, np.float32),
    )
    with pytest.raises(ValueError, match="Rank-deficient"):
        SparsePOD(pod, [0, 1], FieldSchema(["p"], ["Pa"], "mesh"))


def test_polyhedron_faces_are_part_of_mesh_contract(tmp_path):
    from vtk.util.numpy_support import numpy_to_vtk

    def cube(reverse=False):
        mesh = vtk.vtkUnstructuredGrid()
        points = vtk.vtkPoints()
        for p in (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        ):
            points.InsertNextPoint(*p)
        mesh.SetPoints(points)
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        stream = vtk.vtkIdList()
        stream.InsertNextId(len(faces))
        for face in faces[::-1] if reverse else faces:
            stream.InsertNextId(len(face))
            for index in face:
                stream.InsertNextId(index)
        mesh.InsertNextCell(vtk.VTK_POLYHEDRON, stream)
        array = numpy_to_vtk(np.arange(8, dtype=np.float32))
        array.SetName("p")
        mesh.GetPointData().AddArray(array)
        return mesh

    original, changed = cube(), cube(reverse=True)
    assert mesh_identity(original) != mesh_identity(changed)
    source = tmp_path / "poly.vtu"
    changed_source = tmp_path / "poly_changed.vtu"
    write_mesh(source, original)
    write_mesh(changed_source, changed)
    data = load_vtk(source, [VTKField("p")])
    assert data.mesh_id == mesh_identity(original)
    pod = POD(1).fit(np.stack([data.values[0], data.values[0] * 2]))
    sparse = SparsePOD(pod, [1], data.schema())
    package = tmp_path / "poly_export"
    sparse.export_onnx(package, data, validation_fields=data.values)
    binary = os.environ.get("MLP_JAX_CPP_BINARY")
    if binary:
        subprocess.run(
            [binary, str(package), "--vtk", str(source), "--output", str(tmp_path / "out")],
            check=True,
        )
        result = subprocess.run(
            [
                binary,
                str(package),
                "--vtk",
                str(changed_source),
                "--output",
                str(tmp_path / "changed_out"),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0 and "mesh" in result.stderr.lower()
