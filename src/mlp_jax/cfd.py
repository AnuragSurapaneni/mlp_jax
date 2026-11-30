"""Optional fixed-mesh POD application; no solver or chemistry dependencies."""

from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np
from .persistence import register_component


class StandardScaler:
    def get_config(self):
        return {}

    @staticmethod
    def state_template(features, dtype):
        return {"mean": jnp.zeros(features, dtype), "scale": jnp.zeros(features, dtype)}

    def get_state(self):
        return {"mean": self.mean, "scale": self.scale}

    def restore(self, state):
        if (
            not all(np.isfinite(value).all() for value in state.values())
            or (np.asarray(state["scale"]) <= 0).any()
        ):
            raise ValueError("Scaler state requires finite means and positive finite scales")
        self.mean, self.scale = state["mean"], state["scale"]
        return self

    def fit(self, values):
        values = np.asarray(values)
        if values.ndim != 2 or len(values) < 1 or not np.isfinite(values).all():
            raise ValueError("Scaling requires finite nonempty sample-by-feature data")
        self.mean = jnp.asarray(values.mean(axis=0))
        self.scale = jnp.asarray(np.where(values.std(axis=0) > 1e-12, values.std(axis=0), 1.0))
        return self

    def transform(self, values):
        values = jnp.asarray(values)
        if values.shape[-1] != self.mean.shape[-1]:
            raise ValueError("Scaler feature shape mismatch")
        return (values - self.mean) / self.scale

    def inverse(self, values):
        return jnp.asarray(values) * self.scale + self.mean


class POD:
    """Weighted POD using C-order flattening and unscaled physical fields."""

    def __init__(self, rank, weights=None):
        self.rank, self.weights = rank, weights

    def fit(self, snapshots):
        snapshots = np.asarray(snapshots)
        if snapshots.ndim < 2 or len(snapshots) < 2 or not np.isfinite(snapshots).all():
            raise ValueError("POD requires at least two finite snapshots")
        self.sample_shape = snapshots.shape[1:]
        flat = snapshots.reshape(len(snapshots), -1)
        if not 1 <= self.rank <= min(flat.shape):
            raise ValueError("POD rank must fit the snapshot matrix dimensions")
        weights = (
            np.ones(flat.shape[1], dtype=flat.dtype)
            if self.weights is None
            else np.asarray(self.weights, dtype=flat.dtype).reshape(-1)
        )
        if (
            weights.shape != (flat.shape[1],)
            or not np.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError("POD weights must be positive finite values per flattened field entry")
        mean = flat.mean(0)
        _, _, vt = np.linalg.svd((flat - mean) * np.sqrt(weights), full_matrices=False)
        self.mean = jnp.asarray(mean)
        self.weights = jnp.asarray(weights)
        self.basis = jnp.asarray(vt[: self.rank].T / np.sqrt(weights)[:, None])
        return self

    def get_state(self):
        return {"mean": self.mean, "basis": self.basis, "weights": self.weights}

    def state_template(self, sample_shape, dtype):
        n = int(np.prod(sample_shape))
        return {
            "mean": jnp.zeros(n, dtype),
            "basis": jnp.zeros((n, self.rank), dtype),
            "weights": jnp.zeros(n, dtype),
        }

    def restore(self, state, sample_shape):
        if (
            not all(np.isfinite(value).all() for value in state.values())
            or (np.asarray(state["weights"]) <= 0).any()
        ):
            raise ValueError("POD assets require finite values and positive weights")
        self.sample_shape = tuple(sample_shape)
        self.mean, self.basis, self.weights = state["mean"], state["basis"], state["weights"]
        return self

    def project(self, snapshots):
        snapshots = jnp.asarray(snapshots)
        if snapshots.shape[1:] != self.sample_shape:
            raise ValueError("POD field shape mismatch")
        return ((snapshots.reshape(len(snapshots), -1) - self.mean) * self.weights) @ self.basis

    def reconstruct(self, coefficients):
        coefficients = jnp.asarray(coefficients)
        if coefficients.ndim != 2 or coefficients.shape[-1] != self.rank:
            raise ValueError("POD coefficient shape mismatch")
        return (coefficients @ self.basis.T + self.mean).reshape((-1, *self.sample_shape))


@dataclass
class FieldSchema:
    names: list[str]
    units: list[str]
    mesh_id: str

    def __post_init__(self):
        if (
            not self.names
            or len(set(self.names)) != len(self.names)
            or len(self.units) != len(self.names)
            or not self.mesh_id
        ):
            raise ValueError("Fields require unique names, units, and a mesh identity")

    def split(self, values):
        if values.ndim != 3 or values.shape[-1] != len(self.names):
            raise ValueError("Fields must have shape (cases, mesh points, named fields)")
        return {name: values[..., i] for i, name in enumerate(self.names)}


def simulation_split(simulation_ids, seed=0, train_fraction=0.6, validation_fraction=0.2):
    ids = np.asarray(simulation_ids)
    groups = np.unique(ids)
    if (
        ids.ndim != 1
        or len(groups) < 3
        or not 0 < train_fraction < 1
        or not 0 < validation_fraction < 1
        or train_fraction + validation_fraction >= 1
    ):
        raise ValueError("Need at least three simulation groups and valid split fractions")
    np.random.default_rng(seed).shuffle(groups)
    a = max(1, int(len(groups) * train_fraction))
    b = max(a + 1, int(len(groups) * (train_fraction + validation_fraction)))
    if b >= len(groups):
        raise ValueError("Fractions leave no test simulations")
    return tuple(
        np.flatnonzero(np.isin(ids, subset)) for subset in (groups[:a], groups[a:b], groups[b:])
    )


class PODSurrogate:
    def __init__(
        self,
        trainer,
        schema,
        input_names,
        rank,
        weights=None,
        input_units=None,
        input_transform=None,
        target_transform=None,
    ):
        if not input_names or len(set(input_names)) != len(input_names):
            raise ValueError("Unique input names required")
        self.trainer, self.schema = trainer, schema
        self.input_names = list(input_names)
        self.input_units = list(input_units or ["unspecified"] * len(input_names))
        if len(self.input_units) != len(self.input_names):
            raise ValueError("Input units must match inputs")
        self.pod = POD(rank, weights)
        self.input_scaler = input_transform if input_transform is not None else StandardScaler()
        self.target_scaler = target_transform if target_transform is not None else StandardScaler()

    def inputs(self, x):
        if isinstance(x, dict):
            if set(x) != set(self.input_names):
                raise ValueError("Input names do not match schema")
            x = jnp.stack([jnp.asarray(x[name]) for name in self.input_names], axis=-1)
        x = jnp.asarray(x, self.trainer.dtype)
        if x.ndim != 2 or x.shape[-1] != len(self.input_names):
            raise ValueError(
                "Physical inputs require a sample-by-feature array matching the schema"
            )
        return x

    def fit(self, x, fields, validation_data=None, **kwargs):
        x = self.inputs(x)
        fields = np.asarray(fields, dtype=self.trainer.dtype)
        self.schema.split(fields)
        if len(x) != len(fields):
            raise ValueError("Conditions and fields must have equal case counts")
        if self.trainer.state is not None:
            raise ValueError(
                "Fit preprocessing on a fresh trainer; reuse fitted transforms for continuation"
            )
        self.input_scaler.fit(x)
        self.pod.fit(fields)
        coefficients = self.pod.project(fields)
        self.target_scaler.fit(coefficients)
        validation = None
        if validation_data is not None:
            vx, vf = validation_data
            validation = (
                self.input_scaler.transform(self.inputs(vx)),
                self.target_scaler.transform(self.pod.project(vf)),
            )
        self.trainer.provenance = {
            "preprocessing": "training-only POD and scaling",
            "mesh_id": self.schema.mesh_id,
            "training_cases": len(x),
        }
        return self.trainer.fit(
            self.input_scaler.transform(x),
            self.target_scaler.transform(coefficients),
            validation_data=validation,
            **kwargs,
        )

    def predict_coefficients(self, x):
        return self.target_scaler.inverse(
            self.trainer.predict(self.input_scaler.transform(self.inputs(x)))
        )

    def predict_array(self, x, mesh_id=None):
        if mesh_id is not None and mesh_id != self.schema.mesh_id:
            raise ValueError("Mesh identity mismatch")
        return self.pod.reconstruct(self.predict_coefficients(x))

    def predict(self, x, mesh_id=None):
        return self.schema.split(self.predict_array(x, mesh_id))

    def export(self, path):
        from dataclasses import asdict
        from .persistence import metadata, write_artifact, component_config

        meta = metadata(self.trainer, "pod")
        meta.update(
            {
                "schema": asdict(self.schema),
                "input_names": self.input_names,
                "input_units": self.input_units,
                "rank": self.pod.rank,
                "sample_shape": list(self.pod.sample_shape),
                "input_transform": component_config(self.input_scaler),
                "target_transform": component_config(self.target_scaler),
            }
        )
        tree = {
            "params": self.trainer.state.params,
            "state": self.trainer.state.model_state,
            "input_transform": self.input_scaler.get_state(),
            "target_transform": self.target_scaler.get_state(),
            "pod": self.pod.get_state(),
        }
        write_artifact(path, meta, tree)

    def export_onnx(self, path, dataset, *, validation_inputs, validation_fields):
        """Export physical inference, mesh and held-out parity fixtures (optional extra)."""
        from .onnx_export import export_pod

        return export_pod(
            self,
            path,
            dataset,
            validation_inputs=validation_inputs,
            validation_fields=validation_fields,
        )

    def evaluate(self, x, fields):
        fields = jnp.asarray(fields)
        true_coefficients = self.pod.project(fields)
        predicted_coefficients = self.predict_coefficients(x)
        flat = fields.reshape(len(fields), -1)
        denominator = jnp.maximum(jnp.sum(flat**2 * self.pod.weights), 1e-20)

        def error(prediction):
            difference = prediction.reshape(len(fields), -1) - flat
            return float(jnp.sqrt(jnp.sum(difference**2 * self.pod.weights) / denominator))

        return {
            "coefficient_error": float(
                jnp.linalg.norm(predicted_coefficients - true_coefficients)
                / jnp.maximum(jnp.linalg.norm(true_coefficients), 1e-20)
            ),
            "field_error": error(self.pod.reconstruct(predicted_coefficients)),
            "truncation_error": error(self.pod.reconstruct(true_coefficients)),
            "baseline_error": error(jnp.broadcast_to(self.pod.mean, flat.shape)),
        }


def load_surrogate(path):
    from .persistence import read_metadata, read_arrays, build_layer, build_component
    from .training import Trainer

    meta = read_metadata(path, "pod")
    trainer = Trainer(build_layer(meta["model"]), dtype=meta["dtype"])
    trainer.initialize(jnp.zeros(meta["input_shape"], trainer.dtype))
    assert trainer.state is not None
    result = PODSurrogate(
        trainer,
        FieldSchema(**meta["schema"]),
        meta["input_names"],
        meta["rank"],
        input_units=meta["input_units"],
        input_transform=build_component(meta["input_transform"]),
        target_transform=build_component(meta["target_transform"]),
    )
    template = {
        "params": trainer.state.params,
        "state": trainer.state.model_state,
        "input_transform": result.input_scaler.state_template(
            len(result.input_names), trainer.dtype
        ),
        "target_transform": result.target_scaler.state_template(result.pod.rank, trainer.dtype),
        "pod": result.pod.state_template(meta["sample_shape"], trainer.dtype),
    }
    data = read_arrays(path, template)
    trainer.state = trainer.state._replace(params=data["params"], model_state=data["state"])
    result.input_scaler.restore(data["input_transform"])
    result.target_scaler.restore(data["target_transform"])
    result.pod.restore(data["pod"], meta["sample_shape"])
    result.schema.split(jnp.zeros((1, *result.pod.sample_shape)))
    if meta["input_shape"][-1] != len(result.input_names):
        raise ValueError("Input schema dimensions do not match the model")
    result.predict_array(jnp.zeros((1, len(result.input_names)), trainer.dtype))
    return result


# Register built-in transforms lazily with the optional application module.
register_component("StandardScaler", StandardScaler)


class SparsePOD:
    """Recover POD coefficients from fixed entries observing all selected channels.

    Fit POD on training snapshots first. Construction freezes the reconstruction
    matrix; do not refit or mutate that POD afterwards.
    """

    def __init__(self, pod, sensor_ids, schema):
        if len(pod.sample_shape) != 2:
            raise ValueError("Sparse POD requires (mesh entries, field channels) snapshots")
        ids = np.asarray(sensor_ids)
        if (
            ids.ndim != 1
            or not len(ids)
            or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids)
            or (ids < 0).any()
            or (ids >= pod.sample_shape[0]).any()
        ):
            raise ValueError("Sensors must be unique integer mesh entry IDs")
        self.sensor_ids = ids.astype(np.int64)
        self.sample_shape = tuple(pod.sample_shape)
        if len(schema.names) != self.sample_shape[1]:
            raise ValueError("Schema channels must match the POD fields")
        self.schema = schema
        self.basis, self.mean = np.array(pod.basis), np.array(pod.mean)
        channels = self.sample_shape[1]
        self.flat_ids = (ids[:, None] * channels + np.arange(channels)).reshape(-1)
        sampled_basis = self.basis[self.flat_ids]
        # Diagnose in the deployment precision, even though the factorisation is float64.
        singular = np.linalg.svd(sampled_basis.astype(np.float64), compute_uv=False)
        tolerance = max(sampled_basis.shape) * np.finfo(self.basis.dtype).eps
        if len(singular) < pod.rank or singular[-1] <= tolerance * singular[0]:
            raise ValueError(
                "Rank-deficient sensor selection; add or move sensors or reduce POD rank"
            )
        self.condition_number = float(singular[0] / singular[-1])
        self.inverse = np.linalg.pinv(sampled_basis.astype(np.float64)).astype(self.basis.dtype)

    def observations(self, fields):
        fields = np.asarray(fields, dtype=self.basis.dtype)
        if (
            fields.ndim != 3
            or fields.shape[1:] != self.sample_shape
            or not np.isfinite(fields).all()
        ):
            raise ValueError("Expected finite full fields matching the POD mesh and channels")
        return fields[:, self.sensor_ids, :]

    def predict_array(self, observations):
        values = np.asarray(observations, dtype=self.basis.dtype)
        expected = (len(self.sensor_ids), self.sample_shape[1])
        if values.ndim != 3 or values.shape[1:] != expected or not np.isfinite(values).all():
            raise ValueError(
                "Expected finite (cases, sensors, channels) observations in sensor order"
            )
        coefficients = (values.reshape(len(values), -1) - self.mean[self.flat_ids]) @ self.inverse.T
        return (coefficients @ self.basis.T + self.mean).reshape((-1, *self.sample_shape))

    def evaluate(self, fields):
        fields = np.asarray(fields, dtype=self.basis.dtype)
        return {
            "condition_number": self.condition_number,
            "per_channel": field_errors(self.predict_array(self.observations(fields)), fields),
        }

    def export_onnx(self, path, dataset, *, validation_fields):
        from .onnx_export import export_sparse_pod

        return export_sparse_pod(self, path, dataset, validation_fields=validation_fields)


def field_errors(prediction, reference):
    """Per-channel physical RMSE and relative L2, computed in float64."""
    prediction, reference = (
        np.asarray(prediction, dtype=np.float64),
        np.asarray(reference, dtype=np.float64),
    )
    if (
        prediction.shape != reference.shape
        or reference.ndim != 3
        or not len(reference)
        or not np.isfinite(prediction).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Expected matching finite nonempty physical field batches")
    difference = prediction - reference
    return [
        {
            "rmse": float(np.sqrt(np.mean(difference[..., i] ** 2))),
            "relative_l2": float(
                np.linalg.norm(difference[..., i])
                / max(float(np.linalg.norm(reference[..., i])), 1e-30)
            ),
        }
        for i in range(reference.shape[-1])
    ]
