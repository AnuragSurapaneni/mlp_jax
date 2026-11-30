"""Train/export a synthetic VTK series, or consume an existing VTU/PVTU/PVD.

python examples/vtk_pod_onnx.py /tmp/vtk-demo
python examples/vtk_pod_onnx.py /tmp/my-export --source cases.pvd --field pressure \
    --association cell --rank 4
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mlp_jax import Adam, MLP, Trainer
from mlp_jax.cfd import POD, PODSurrogate, SparsePOD
from mlp_jax.vtk_data import (
    VTKDataset,
    VTKField,
    load_vtk,
    select_ids,
    time_split,
    write_fields,
)


def synthetic(directory, dtype):
    import vtk

    mesh = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    for y in range(4):
        for x in range(4):
            points.InsertNextPoint(x / 3, y / 3, 0)
    mesh.SetPoints(points)
    for y in range(3):
        for x in range(3):
            quad = vtk.vtkQuad()
            for j, index in enumerate((4 * y + x, 4 * y + x + 1, 4 * y + x + 5, 4 * y + x + 4)):
                quad.GetPointIds().SetId(j, index)
            mesh.InsertNextCell(quad.GetCellType(), quad.GetPointIds())
    condition = np.linspace(-1, 1, 30, dtype=dtype)
    grid = np.linspace(0, 1, 16, dtype=dtype)
    values = (
        2
        + condition[:, None] * (1 + grid)[None, :]
        + condition[:, None] ** 2 * np.cos(grid * np.pi)[None, :]
    )[..., None]
    template = VTKDataset(
        values, mesh, (VTKField("pressure", unit="Pa"),), (1,), tuple(), np.arange(len(condition))
    )
    write_fields(directory / "snapshots", template, values)
    dataset = load_vtk(directory / "snapshots/predictions.pvd", template.fields, dtype=dtype)
    table = {
        key: {"condition": float(value)} for key, value in zip(dataset.snapshot_ids, condition)
    }
    (directory / "parameters.json").write_text(json.dumps(table, indent=2))
    return dataset, table, ["condition"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--field", default="pressure")
    parser.add_argument("--association", choices=("point", "cell"), default="point")
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--input-names", nargs="+", default=["condition"])
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()
    if args.dtype == "float64":
        import jax

        jax.config.update("jax_enable_x64", True)
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    args.output.mkdir(parents=True)
    if args.source:
        data = load_vtk(args.source, [VTKField(args.field, args.association)], dtype=args.dtype)
        table = json.loads(args.parameters.read_text()) if args.parameters else None
        names = args.input_names
    else:
        data, table, names = synthetic(args.output, args.dtype)
    train, validation, test = time_split(len(data.values))
    pod = POD(args.rank).fit(data.values[train])
    if table is not None:
        parameters = data.parameters(table, names, args.dtype)
        surrogate = PODSurrogate(
            Trainer(MLP(len(names), [16, 16], args.rank), dtype=args.dtype, optimizer=Adam(0.01)),
            data.schema(),
            names,
            args.rank,
        )
        surrogate.fit(
            parameters[train],
            data.values[train],
            epochs=args.epochs,
            validation_data=(parameters[validation], data.values[validation]),
        )
        surrogate.export_onnx(
            args.output / "parameter_pod",
            data,
            validation_inputs=parameters[test],
            validation_fields=data.values[test],
        )
        write_fields(
            args.output / "parameter_predictions",
            data,
            surrogate.predict_array(parameters[test]),
            times=data.times[test],
        )
        pod = surrogate.pod
    # A box spanning the mesh demonstrates geometry sampling. For real sparse
    # sensors choose a smaller box, a finite line, or an explicit ID list instead.
    coords = data.coordinates
    ids = select_ids(coords, box=(coords.min(0), coords.max(0)))
    ids = ids[:: max(1, len(ids) // max(args.rank * 2, 1))]
    sparse = SparsePOD(pod, ids, data.schema())
    manifest = sparse.export_onnx(
        args.output / "sparse_pod", data, validation_fields=data.values[test]
    )
    observations = sparse.observations(data.values[test])
    (args.output / "observations.json").write_text(
        json.dumps({"inputs": observations.tolist(), "times": data.times[test].tolist()})
    )
    write_fields(
        args.output / "sparse_predictions",
        data,
        sparse.predict_array(observations),
        times=data.times[test],
    )
    (args.output / "split.json").write_text(
        json.dumps(
            {
                "snapshot_ids": data.snapshot_ids,
                "train": train.tolist(),
                "validation": validation.tolist(),
                "test": test.tolist(),
            },
            indent=2,
        )
    )
    print(json.dumps(manifest["metrics"], indent=2))


if __name__ == "__main__":
    main()
