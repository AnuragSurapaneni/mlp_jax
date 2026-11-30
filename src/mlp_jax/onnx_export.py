"""Explicit ONNX lowering for built-in MLP/POD inference; no JAX converter needed."""

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .cfd import StandardScaler, field_errors
from .models import MLP, Sequential, Linear, Tanh, ReLU, Sigmoid, SiLU, Dropout
from .vtk_data import write_mesh


def _dependencies():
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("Install mlp-jax[onnx,vtk] for ONNX deployment exports") from exc
    return onnx, ort


class _Graph:
    def __init__(self, dtype):
        self.onnx, _ = _dependencies()
        self.dtype = np.dtype(dtype)
        self.nodes = []
        self.constants = []
        self.counter = 0

    def name(self):
        self.counter += 1
        return f"v{self.counter}"

    def constant(self, value, dtype=None):
        name = self.name()
        array = np.asarray(value, dtype=self.dtype if dtype is None else dtype)
        if not np.isfinite(array).all():
            raise ValueError("Export constants must be finite")
        self.constants.append(self.onnx.numpy_helper.from_array(array, name))
        return name

    def op(self, operation, *inputs, **attributes):
        name = self.name()
        self.nodes.append(self.onnx.helper.make_node(operation, list(inputs), [name], **attributes))
        return name

    def affine(self, value, weight, bias):
        return self.op("Add", self.op("MatMul", value, self.constant(weight)), self.constant(bias))

    def layer(self, layer, params, value):
        # Exact types prevent overridden forward methods silently changing semantics.
        if type(layer) in (MLP, Sequential):
            for i, child in enumerate(layer.layers):
                value = self.layer(child, params[str(i)], value)
            return value
        if type(layer) is Linear:
            return self.affine(value, params["kernel"], params["bias"])
        operations = {Tanh: "Tanh", ReLU: "Relu", Sigmoid: "Sigmoid"}
        if type(layer) in operations:
            return self.op(operations[type(layer)], value)
        if type(layer) is SiLU:
            # Avoid ORT's float-only QuickGelu fusion of x * Sigmoid(x).
            return self.op(
                "Div",
                value,
                self.op("Add", self.constant(1), self.op("Exp", self.op("Neg", value))),
            )
        if type(layer) is Dropout:
            return value
        raise ValueError(f"Unsupported ONNX layer: {type(layer).__name__}")

    def model(self, value, input_shape, sample_shape):
        helper = self.onnx.helper
        value = self.op("Reshape", value, self.constant([0, *sample_shape], np.int64))
        self.nodes.append(helper.make_node("Identity", [value], ["fields"]))
        tensor_type = helper.np_dtype_to_tensor_dtype(self.dtype)
        graph = helper.make_graph(
            self.nodes,
            "mlp_jax_physical_inference",
            [helper.make_tensor_value_info("inputs", tensor_type, ["batch", *input_shape])],
            [helper.make_tensor_value_info("fields", tensor_type, ["batch", *sample_shape])],
            self.constants,
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=8,
            producer_name="mlp-jax",
        )
        self.onnx.checker.check_model(model, full_check=True)
        return model


def _publish(path, dataset, model, inputs, expected, details, metrics):
    onnx, ort = _dependencies()
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    inputs, expected = np.asarray(inputs), np.asarray(expected)
    if (
        inputs.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or not len(inputs)
        or not np.isfinite(inputs).all()
        or expected.shape != (len(inputs), *dataset.values.shape[1:])
    ):
        raise ValueError("Export requires nonempty held-out inputs and matching mesh outputs")
    tolerances = (
        {"rtol": 2e-5, "atol": 2e-6}
        if inputs.dtype == np.float32
        else {"rtol": 1e-10, "atol": 1e-11}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        onnx.save(model, temporary / "model.onnx")
        session = ort.InferenceSession(
            str(temporary / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        actual = session.run(["fields"], {"inputs": inputs})[0]
        np.testing.assert_allclose(
            actual, expected, rtol=tolerances["rtol"], atol=tolerances["atol"]
        )
        from .vtk_data import _vtk

        vtk, _, _ = _vtk()
        mesh = vtk.vtkUnstructuredGrid()
        mesh.DeepCopy(dataset.mesh)
        mesh.GetPointData().Initialize()
        mesh.GetCellData().Initialize()
        write_mesh(temporary / "mesh.vtu", mesh)
        manifest = {
            "version": 1,
            "dtype": inputs.dtype.name,
            "input_name": "inputs",
            "output_name": "fields",
            "input_shape": list(inputs.shape[1:]),
            "sample_shape": list(expected.shape[1:]),
            "ordering": "C",
            "mesh_id": dataset.mesh_id,
            "association": dataset.association,
            "fields": [asdict(f) for f in dataset.fields],
            "component_counts": list(dataset.component_counts),
            "channel_names": dataset.channel_names,
            "tolerances": tolerances,
            "metrics": metrics,
            **details,
        }
        parity = {"inputs": inputs.tolist(), "expected": expected.tolist()}
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        (temporary / "parity.json").write_text(json.dumps(parity, allow_nan=False))
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


def export_pod(surrogate, path, dataset, *, validation_inputs, validation_fields):
    """Export a fitted built-in PODSurrogate; parity inputs must be held out."""
    if surrogate.trainer.state is None:
        raise ValueError("Fit the surrogate before exporting")
    if (
        dataset.mesh_id != surrogate.schema.mesh_id
        or dataset.channel_names != surrogate.schema.names
        or dataset.schema().units != surrogate.schema.units
        or tuple(dataset.values.shape[1:]) != tuple(surrogate.pod.sample_shape)
    ):
        raise ValueError("Dataset mesh and channel schema must match the fitted POD surrogate")
    for transform in (surrogate.input_scaler, surrogate.target_scaler):
        if type(transform) is not StandardScaler:
            raise ValueError(f"Unsupported ONNX transform: {type(transform).__name__}")
    inputs = np.asarray(surrogate.inputs(validation_inputs))
    g = _Graph(inputs.dtype)
    value = g.op(
        "Div",
        g.op("Sub", "inputs", g.constant(surrogate.input_scaler.mean)),
        g.constant(surrogate.input_scaler.scale),
    )
    value = g.layer(surrogate.trainer.model, surrogate.trainer.state.params, value)
    value = g.op(
        "Add",
        g.op("Mul", value, g.constant(surrogate.target_scaler.scale)),
        g.constant(surrogate.target_scaler.mean),
    )
    value = g.affine(value, surrogate.pod.basis.T, surrogate.pod.mean)
    expected = np.asarray(surrogate.predict_array(validation_inputs))
    metrics = field_errors(expected, validation_fields)
    return _publish(
        path,
        dataset,
        g.model(value, inputs.shape[1:], surrogate.pod.sample_shape),
        inputs,
        expected,
        {
            "kind": "parameter_pod",
            "input_names": surrogate.input_names,
            "input_units": surrogate.input_units,
        },
        {"per_channel": metrics},
    )


def export_sparse_pod(reconstructor, path, dataset, *, validation_fields):
    """Export fixed-sensor observation-only physical reconstruction."""
    if (
        tuple(dataset.values.shape[1:]) != reconstructor.sample_shape
        or dataset.mesh_id != reconstructor.schema.mesh_id
        or dataset.channel_names != reconstructor.schema.names
        or dataset.schema().units != reconstructor.schema.units
    ):
        raise ValueError("Dataset mesh and channel schema must match the fitted POD")
    inputs = reconstructor.observations(validation_fields)
    g = _Graph(inputs.dtype)
    value = g.op("Reshape", "inputs", g.constant([0, len(reconstructor.flat_ids)], np.int64))
    value = g.op("Sub", value, g.constant(reconstructor.mean[reconstructor.flat_ids]))
    value = g.op("MatMul", value, g.constant(reconstructor.inverse.T))
    value = g.affine(value, reconstructor.basis.T, reconstructor.mean)
    expected = reconstructor.predict_array(inputs)
    return _publish(
        path,
        dataset,
        g.model(value, inputs.shape[1:], reconstructor.sample_shape),
        inputs,
        expected,
        {"kind": "sparse_pod", "sensor_ids": reconstructor.sensor_ids.tolist()},
        reconstructor.evaluate(validation_fields),
    )
