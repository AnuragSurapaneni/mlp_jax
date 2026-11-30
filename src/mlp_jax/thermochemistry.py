"""Explicit synthetic thermochemical state contract; no reaction chemistry implied."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import tempfile
import jax.numpy as jnp
import numpy as np
from .cfd import load_surrogate
from .persistence import read_metadata, versions


@dataclass
class ThermochemicalSchema:
    species: list[str]
    pressure_role: str = "supplied"

    def __post_init__(self):
        if (
            not self.species
            or len(set(self.species)) != len(self.species)
            or self.pressure_role not in ("supplied", "predicted")
        ):
            raise ValueError("Unique species and a supplied/predicted pressure role required")

    @property
    def predicted(self):
        return ["temperature", *(f"Y:{name}" for name in self.species)] + (
            ["pressure"] if self.pressure_role == "predicted" else []
        )

    @property
    def units(self):
        return {
            "temperature": "K",
            "pressure": "Pa",
            "density": "kg/m3",
            "cp": "J/(kg K)",
            "enthalpy": "J/kg",
            **{f"Y:{name}": "kg/kg" for name in self.species},
        }


@dataclass
class IdealGasClosure:
    """Ideal mixture; molecular weights kg/kmol, constant species cp J/(kg K)."""

    species: list[str]
    molecular_weights: list[float]
    heat_capacities: list[float]
    reference_temperature: float = 298.15

    def __post_init__(self):
        if (
            not self.species
            or len(set(self.species)) != len(self.species)
            or len(self.molecular_weights) != len(self.species)
            or len(self.heat_capacities) != len(self.species)
        ):
            raise ValueError("Closure species and property dimensions must match")
        if (
            not np.isfinite(
                [*self.molecular_weights, *self.heat_capacities, self.reference_temperature]
            ).all()
            or min(self.molecular_weights) <= 0
            or min(self.heat_capacities) <= 0
        ):
            raise ValueError("Closure requires positive finite species properties")

    def derive(self, fields):
        fractions = jnp.stack([fields[f"Y:{name}"] for name in self.species], axis=-1)
        inverse_weight = jnp.sum(fractions / jnp.asarray(self.molecular_weights), axis=-1)
        cp = jnp.sum(fractions * jnp.asarray(self.heat_capacities), axis=-1)
        temperature, pressure = fields["temperature"], fields["pressure"]
        return {
            "density": pressure / (8314.46261815324 * temperature * inverse_weight),
            "cp": cp,
            "enthalpy": cp * (temperature - self.reference_temperature),
        }


@dataclass
class OutputConstraints:
    min_temperature: float | None = None
    normalize_species: bool = False

    def __post_init__(self):
        if self.min_temperature is not None and (
            not np.isfinite(self.min_temperature) or self.min_temperature <= 0
        ):
            raise ValueError("Temperature floor must be finite and positive")

    def apply(self, fields, species):
        result = dict(fields)
        if self.min_temperature is not None:
            result["temperature"] = jnp.maximum(fields["temperature"], self.min_temperature)
        if self.normalize_species:
            fractions = jnp.maximum(jnp.stack([fields[f"Y:{name}"] for name in species], -1), 0)
            total = fractions.sum(-1, keepdims=True)
            fractions = jnp.where(
                total > 0,
                fractions / jnp.maximum(total, 1e-30),
                jnp.ones_like(fractions) / len(species),
            )
            result.update({f"Y:{name}": fractions[..., i] for i, name in enumerate(species)})
        return result


def constraint_metrics(fields, species, element_matrix=None, element_targets=None):
    fractions = jnp.stack([fields[f"Y:{name}"] for name in species], -1)
    metrics = {
        "minimum_temperature": float(jnp.min(fields["temperature"])),
        "negative_species_max": float(jnp.max(jnp.maximum(-fractions, 0))),
        "species_sum_error": float(jnp.max(jnp.abs(fractions.sum(-1) - 1))),
    }
    if (element_matrix is None) != (element_targets is None):
        raise ValueError("Element conservation measurement needs both matrix and targets")
    if element_matrix is not None:
        matrix = jnp.asarray(element_matrix)
        if matrix.ndim != 2 or matrix.shape[1] != len(species):
            raise ValueError("Element mass-fraction matrix must have a column per species")
        metrics["element_error_max"] = float(
            jnp.max(jnp.abs(fractions @ matrix.T - jnp.asarray(element_targets)))
        )
    return metrics


class ThermochemicalSurrogate:
    def __init__(self, surrogate, schema, closure, constraints=None):
        if schema.species != closure.species:
            raise ValueError("Schema and closure species ordering must agree")
        if surrogate.schema.names != schema.predicted:
            raise ValueError("Predicted fields must match the thermochemical schema ordering")
        if surrogate.schema.units != [schema.units[name] for name in schema.predicted]:
            raise ValueError("Thermochemical field units must match the declared schema")
        self.surrogate, self.schema, self.closure = surrogate, schema, closure
        self.constraints = constraints or OutputConstraints()

    def predict(self, x, supplied=None):
        fields = self.constraints.apply(self.surrogate.predict(x), self.schema.species)
        supplied = supplied or {}
        expected = {"pressure"} if self.schema.pressure_role == "supplied" else set()
        if set(supplied) != expected:
            raise ValueError(f"Required supplied quantities: {sorted(expected)}")
        if expected:
            pressure = jnp.asarray(supplied["pressure"])
            shape = fields["temperature"].shape
            if pressure.shape == (shape[0],):
                pressure = pressure[:, None]
            try:
                fields["pressure"] = jnp.broadcast_to(pressure, shape)
            except ValueError as error:
                raise ValueError("Supplied pressure shape mismatch") from error
        if any(not np.isfinite(value).all() for value in fields.values()):
            raise ValueError("Nonfinite thermochemical state")
        if (np.asarray(fields["temperature"]) <= 0).any() or (
            np.asarray(fields["pressure"]) <= 0
        ).any():
            raise ValueError("Closure requires positive temperature and pressure")
        fractions = np.stack([fields[f"Y:{name}"] for name in self.schema.species], -1)
        if (fractions < 0).any() or not np.allclose(fractions.sum(-1), 1, atol=1e-5):
            raise ValueError(
                "Closure requires nonnegative species fractions summing to one; configure constraints or correct the model"
            )
        fields.update(self.closure.derive(fields))
        return fields

    def evaluate(self, x, true_fields, supplied=None, element_matrix=None, element_targets=None):
        self.surrogate.schema.split(jnp.asarray(true_fields))
        raw = self.surrogate.predict(x)
        prediction = self.predict(x, supplied)
        per_field = {
            name: float(jnp.sqrt(jnp.mean((prediction[name] - true_fields[..., i]) ** 2)))
            for i, name in enumerate(self.surrogate.schema.names)
        }
        return {
            "field_rmse": per_field,
            "raw": constraint_metrics(raw, self.schema.species, element_matrix, element_targets),
            "constrained": constraint_metrics(
                prediction, self.schema.species, element_matrix, element_targets
            ),
        }

    def export(self, path):
        path = Path(path).resolve()
        if path.exists():
            raise ValueError("Artifact already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            stage = Path(temporary) / "artifact"
            stage.mkdir()
            self.surrogate.export(stage / "pipeline")
            meta = {
                "format_version": 1,
                "kind": "thermochemical",
                "dependencies": versions(),
                "schema": asdict(self.schema),
                "closure": {"type": "ideal_gas_constant_cp", "config": asdict(self.closure)},
                "constraints": asdict(self.constraints),
                "units": self.schema.units,
            }
            (stage / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
            stage.rename(path)


def load_thermochemical(path):
    meta = read_metadata(path, "thermochemical")
    if meta["closure"]["type"] != "ideal_gas_constant_cp":
        raise ValueError("Unknown thermochemical closure")
    result = ThermochemicalSurrogate(
        load_surrogate(Path(path) / "pipeline"),
        ThermochemicalSchema(**meta["schema"]),
        IdealGasClosure(**meta["closure"]["config"]),
        OutputConstraints(**meta["constraints"]),
    )
    if result.schema.units != meta["units"]:
        raise ValueError("Thermochemical units mismatch")
    return result
