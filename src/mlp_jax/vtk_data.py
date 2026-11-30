"""Optional VTK adapters. Models continue to consume arrays or explicit graphs."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np


def _vtk():
    try:
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
    except ImportError as exc:
        raise ImportError("Install mlp-jax[vtk] to read or write VTK data") from exc
    return vtk, vtk_to_numpy, numpy_to_vtk


@dataclass(frozen=True)
class VTKField:
    name: str
    association: str = "point"
    components: tuple[int, ...] | None = None
    unit: str = "unspecified"

    def __post_init__(self):
        if not self.name or self.association not in ("point", "cell"):
            raise ValueError("Select a named point or cell field")
        if self.components is not None and (
            not self.components
            or any(not isinstance(i, int) or i < 0 for i in self.components)
            or len(set(self.components)) != len(self.components)
        ):
            raise ValueError("Components must be unique nonnegative integer indices")


def read_mesh(path):
    vtk, _, _ = _vtk()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    readers = {".vtu": vtk.vtkXMLUnstructuredGridReader, ".pvtu": vtk.vtkXMLPUnstructuredGridReader}
    if path.suffix.lower() not in readers:
        raise ValueError("Expected a VTU or PVTU unstructured mesh")
    reader = readers[path.suffix.lower()]()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = vtk.vtkUnstructuredGrid()
    mesh.DeepCopy(reader.GetOutput())
    if reader.GetErrorCode() or mesh.GetNumberOfPoints() == 0:
        raise ValueError(f"Failed to read nonempty mesh: {path}")
    return mesh


def mesh_arrays(mesh):
    vtk, to_numpy, _ = _vtk()
    faces = []
    # Polyhedron connectivity alone does not describe its face topology.
    for i in range(mesh.GetNumberOfCells()):
        if mesh.GetCellType(i) != vtk.VTK_POLYHEDRON:
            faces.append(0)
            continue
        cell = mesh.GetCell(i)
        faces.append(cell.GetNumberOfFaces())
        for j in range(cell.GetNumberOfFaces()):
            face = cell.GetFace(j)
            faces.append(face.GetNumberOfPoints())
            faces.extend(face.GetPointId(k) for k in range(face.GetNumberOfPoints()))
    return (
        np.asarray(to_numpy(mesh.GetPoints().GetData()), dtype="<f8"),
        np.asarray(to_numpy(mesh.GetCells().GetOffsetsArray()), dtype="<i8"),
        np.asarray(to_numpy(mesh.GetCells().GetConnectivityArray()), dtype="<i8"),
        np.asarray([mesh.GetCellType(i) for i in range(mesh.GetNumberOfCells())], dtype="<i8"),
        np.asarray(faces, dtype="<i8"),
    )


def mesh_identity(mesh):
    digest = sha256()
    for value in mesh_arrays(mesh):
        digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def locations(mesh, association):
    vtk, to_numpy, _ = _vtk()
    if association == "point":
        result = to_numpy(mesh.GetPoints().GetData())
    elif association == "cell":
        centres = vtk.vtkCellCenters()
        centres.SetInputData(mesh)
        centres.Update()
        result = to_numpy(centres.GetOutput().GetPoints().GetData())
    else:
        raise ValueError("Association must be point or cell")
    return np.array(result, copy=True)


def select_ids(coordinates, *, ids=None, line=None, tolerance=None, box=None):
    """Select existing entries; line=(start,end), box=(lower,upper), inclusive."""
    coordinates = np.asarray(coordinates)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] not in (2, 3)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Expected finite 2D or 3D coordinates")
    if sum(x is not None for x in (ids, line, box)) != 1:
        raise ValueError("Choose exactly one of ids, line, or box")
    if ids is not None:
        selected = np.asarray(ids)
        if (
            selected.ndim != 1
            or not np.issubdtype(selected.dtype, np.integer)
            or len(np.unique(selected)) != len(selected)
            or (selected < 0).any()
            or (selected >= len(coordinates)).any()
        ):
            raise ValueError("IDs must be unique integer indices within the mesh")
    else:
        bounds = np.asarray(line if line is not None else box, dtype=float)
        if bounds.shape != (2, coordinates.shape[1]) or not np.isfinite(bounds).all():
            raise ValueError("Selection bounds must match coordinate dimensions")
        lower, upper = bounds
        if line is not None:
            direction = upper - lower
            length2 = direction @ direction
            if length2 == 0 or tolerance is None or not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("A nonzero line and finite nonnegative tolerance are required")
            t = np.clip((coordinates - lower) @ direction / length2, 0, 1)
            distance = np.linalg.norm(coordinates - (lower + t[:, None] * direction), axis=1)
            mask = distance <= tolerance
        else:
            if (lower > upper).any():
                raise ValueError("Box lower bounds must not exceed upper bounds")
            mask = ((coordinates >= lower) & (coordinates <= upper)).all(axis=1)
        selected = np.flatnonzero(mask)
    if not len(selected):
        raise ValueError("Selection contains no mesh entries")
    return selected.astype(np.int64)


def snapshot_entries(source):
    """Return (explicit path identifier, time); multipart PVD should reference PVTU."""
    if not isinstance(source, (str, Path)):
        entries = [(str(Path(p).resolve()), float(i)) for i, p in enumerate(source)]
    else:
        path = Path(source).resolve()
        if path.suffix.lower() != ".pvd":
            entries = [(str(path), 0.0)]
        else:
            root = ET.parse(path).getroot()
            if root.tag != "VTKFile" or root.get("type") != "Collection":
                raise ValueError("Expected a VTK PVD Collection")
            entries = []
            for item in root.findall("./Collection/DataSet"):
                if item.attrib.get("part", "0") != "0" or item.attrib.get("group", ""):
                    raise ValueError("Use one PVTU per timestep for multipart PVD data")
                entries.append(
                    (
                        str((path.parent / item.attrib["file"]).resolve()),
                        float(item.attrib["timestep"]),
                    )
                )
    if (
        not entries
        or len({p for p, _ in entries}) != len(entries)
        or len({t for _, t in entries}) != len(entries)
        or not np.isfinite([t for _, t in entries]).all()
    ):
        raise ValueError("Snapshots require unique paths and finite unique timesteps")
    return sorted(entries, key=lambda entry: entry[1])


@dataclass
class VTKDataset:
    """values=(snapshots, entries, channels), directly usable by POD/array models.

    Mixed point/cell fields require an explicit VTK conversion before loading.
    component_counts preserve vector grouping after explicit component selection.
    """

    values: np.ndarray
    mesh: Any
    fields: tuple[VTKField, ...]
    component_counts: tuple[int, ...]
    snapshot_ids: tuple[str, ...]
    times: np.ndarray

    @property
    def association(self):
        return self.fields[0].association

    @property
    def mesh_id(self):
        return mesh_identity(self.mesh)

    @property
    def coordinates(self):
        return locations(self.mesh, self.association)

    @property
    def channel_names(self):
        names = []
        for field, count in zip(self.fields, self.component_counts):
            components = field.components or tuple(range(count))
            names.extend(
                [field.name]
                if count == 1 and field.components is None
                else [f"{field.name}[{i}]" for i in components]
            )
        return names

    def schema(self):
        from .cfd import FieldSchema

        units = [
            field.unit
            for field, count in zip(self.fields, self.component_counts)
            for _ in range(count)
        ]
        return FieldSchema(self.channel_names, units, self.mesh_id)

    def parameters(self, table, names, dtype="float32"):
        """table maps exact snapshot_ids to dictionaries of named physical inputs."""
        if not names or len(set(names)) != len(names) or set(table) != set(self.snapshot_ids):
            raise ValueError("Parameter table must explicitly match snapshot IDs and unique names")
        result = np.asarray(
            [[table[key][name] for name in names] for key in self.snapshot_ids], dtype=dtype
        )
        if not np.isfinite(result).all():
            raise ValueError("Simulation parameters must be finite")
        return result

    def sample(self, **selection):
        indices = select_ids(self.coordinates, **selection)
        return indices, self.values[:, indices, :]

    def point_graph(self, snapshot=0):
        """Explicit point graph, with bidirectional cell-neighbour edges."""
        from .graphs import Graph

        if self.association != "point":
            raise ValueError("point_graph requires point-associated fields")
        pairs: set[tuple[int, int]] = set()
        mesh = self.mesh
        for i in range(mesh.GetNumberOfCells()):
            cell = mesh.GetCell(i)
            ids = [cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
            pairs.update((a, b) for a in ids for b in ids if a != b)
        edges = np.asarray(sorted(pairs), dtype=np.int32).reshape(-1, 2)
        senders, receivers = edges.T
        return Graph(
            self.values[snapshot],
            senders,
            receivers,
            self.coordinates[receivers] - self.coordinates[senders],
            np.zeros((1, 0), dtype=self.values.dtype),
            np.zeros(len(self.coordinates), dtype=np.int32),
        )


def load_vtk(source, fields, dtype="float32"):
    """Load a fixed-mesh series. No normalisation or fitting occurs here."""
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    fields = tuple(fields)
    if (
        not fields
        or len({f.association for f in fields}) != 1
        or len({f.name for f in fields}) != len(fields)
    ):
        raise ValueError("Select unique fields with one explicit point/cell association")
    _, to_numpy, _ = _vtk()
    entries = snapshot_entries(source)
    reference = None
    reference_id = None
    counts = None
    snapshots = []
    for path, _ in entries:
        mesh = read_mesh(path)
        identity = mesh_identity(mesh)
        if reference_id is None:
            reference, reference_id = mesh, identity
        elif identity != reference_id:
            raise ValueError(f"Mesh geometry, topology or ordering mismatch: {path}")
        data = mesh.GetPointData() if fields[0].association == "point" else mesh.GetCellData()
        channels = []
        for field in fields:
            array = data.GetArray(field.name)
            if array is None:
                raise ValueError(f"Missing {field.association} field: {field.name}")
            values = to_numpy(array).reshape(array.GetNumberOfTuples(), -1)
            if field.components is not None:
                if max(field.components) >= values.shape[1]:
                    raise ValueError(f"Component out of range: {field.name}")
                values = values[:, field.components]
            channels.append(values)
        current_counts = tuple(v.shape[1] for v in channels)
        if counts is not None and counts != current_counts:
            raise ValueError("Field component counts changed between snapshots")
        counts = current_counts
        snapshots.append(np.concatenate(channels, axis=1))
    values = np.asarray(snapshots, dtype=dtype)
    if not np.isfinite(values).all():
        raise ValueError("VTK fields must contain finite values")
    assert counts is not None
    return VTKDataset(
        values,
        reference,
        fields,
        counts,
        tuple(p for p, _ in entries),
        np.asarray([t for _, t in entries]),
    )


def time_split(count, train_fraction=0.6, validation_fraction=0.2):
    """Contiguous train/validation/test indices, in chronological snapshot order."""
    a, b = int(count * train_fraction), int(count * (train_fraction + validation_fraction))
    if (
        not 0 < train_fraction < 1
        or not 0 < validation_fraction < 1
        or train_fraction + validation_fraction >= 1
        or not 2 <= a < b < count
    ):
        raise ValueError("Need >=2 training snapshots and nonempty validation/test segments")
    return np.arange(a), np.arange(a, b), np.arange(b, count)


def write_mesh(path, mesh):
    vtk, _, _ = _vtk()
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(mesh)
    if writer.Write() != 1:
        raise OSError(f"Could not write mesh: {path}")


def write_fields(directory, dataset, values, *, times=None, overwrite=False):
    """Write grouped physical fields to VTU plus a PVD collection."""
    vtk, _, to_vtk = _vtk()
    directory = Path(directory)
    values = np.asarray(values)
    if (
        values.ndim != 3
        or values.shape[1:] != dataset.values.shape[1:]
        or not len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Output must be finite (snapshots, mesh entries, channels)")
    times = np.arange(len(values), dtype=float) if times is None else np.asarray(times)
    if times.shape != (len(values),) or not np.isfinite(times).all():
        raise ValueError("One finite time required per output snapshot")
    paths = [directory / f"prediction_{i:06d}.vtu" for i in range(len(values))]
    if not overwrite and any(p.exists() for p in [*paths, directory / "predictions.pvd"]):
        raise FileExistsError("Prediction output already exists; request overwrite explicitly")
    directory.mkdir(parents=True, exist_ok=True)
    collection = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    group = ET.SubElement(collection, "Collection")
    for path, time, snapshot in zip(paths, times, values):
        mesh = vtk.vtkUnstructuredGrid()
        mesh.DeepCopy(dataset.mesh)
        mesh.GetPointData().Initialize()
        mesh.GetCellData().Initialize()
        data = mesh.GetPointData() if dataset.association == "point" else mesh.GetCellData()
        offset = 0
        for field, count in zip(dataset.fields, dataset.component_counts):
            array = to_vtk(np.ascontiguousarray(snapshot[:, offset : offset + count]), deep=True)
            array.SetName(field.name)
            data.AddArray(array)
            offset += count
        write_mesh(path, mesh)
        ET.SubElement(
            group, "DataSet", timestep=str(float(time)), group="", part="0", file=path.name
        )
    ET.ElementTree(collection).write(
        directory / "predictions.pvd", encoding="utf-8", xml_declaration=True
    )
