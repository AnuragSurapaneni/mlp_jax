"""Optional fixed-mesh POD application; no solver or chemistry dependencies."""

from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np


class StandardScaler:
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
    def __init__(self, trainer, schema, input_names, rank, weights=None, input_units=None):
        if not input_names or len(set(input_names)) != len(input_names):
            raise ValueError("Unique input names required")
        self.trainer, self.schema = trainer, schema
        self.input_names = list(input_names)
        self.input_units = list(input_units or ["unspecified"] * len(input_names))
        if len(self.input_units) != len(self.input_names):
            raise ValueError("Input units must match inputs")
        self.pod = POD(rank, weights)
        self.input_scaler, self.target_scaler = StandardScaler(), StandardScaler()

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
        from .persistence import metadata, write_artifact

        meta = metadata(self.trainer, "pod")
        meta.update(
            {
                "schema": asdict(self.schema),
                "input_names": self.input_names,
                "input_units": self.input_units,
                "rank": self.pod.rank,
                "sample_shape": list(self.pod.sample_shape),
            }
        )
        tree = {
            "params": self.trainer.state.params,
            "state": self.trainer.state.model_state,
            "input_mean": self.input_scaler.mean,
            "input_scale": self.input_scaler.scale,
            "target_mean": self.target_scaler.mean,
            "target_scale": self.target_scaler.scale,
            "pod_mean": self.pod.mean,
            "pod_basis": self.pod.basis,
            "pod_weights": self.pod.weights,
        }
        write_artifact(path, meta, tree)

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
    from .persistence import read_metadata, read_arrays, build_layer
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
    )
    result.pod.sample_shape = tuple(meta["sample_shape"])
    n = int(np.prod(result.pod.sample_shape))

    def zero(*shape):
        return jnp.zeros(shape, trainer.dtype)

    template = {
        "params": trainer.state.params,
        "state": trainer.state.model_state,
        "input_mean": zero(len(result.input_names)),
        "input_scale": zero(len(result.input_names)),
        "target_mean": zero(result.pod.rank),
        "target_scale": zero(result.pod.rank),
        "pod_mean": zero(n),
        "pod_basis": zero(n, result.pod.rank),
        "pod_weights": zero(n),
    }
    data = read_arrays(path, template)
    for name, value in data.items():
        if name not in ("params", "state") and not np.isfinite(value).all():
            raise ValueError("Nonfinite preprocessing asset")
    if any(
        (np.asarray(data[name]) <= 0).any()
        for name in ("input_scale", "target_scale", "pod_weights")
    ):
        raise ValueError("Preprocessing scales and weights must be positive")
    trainer.state = trainer.state._replace(params=data["params"], model_state=data["state"])
    result.input_scaler.mean, result.input_scaler.scale = data["input_mean"], data["input_scale"]
    result.target_scaler.mean, result.target_scaler.scale = (
        data["target_mean"],
        data["target_scale"],
    )
    result.pod.mean, result.pod.basis, result.pod.weights = (
        data["pod_mean"],
        data["pod_basis"],
        data["pod_weights"],
    )
    result.schema.split(jnp.zeros((1, *result.pod.sample_shape)))
    return result
