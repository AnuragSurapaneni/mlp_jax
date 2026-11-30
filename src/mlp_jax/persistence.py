"""Versioned JSON configuration and Orbax numerical storage, without pickle."""

from dataclasses import asdict
from contextlib import contextmanager
import importlib.metadata
import json
from pathlib import Path
import tempfile
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from .models import Layer, Linear, MLP, Sequential, Tanh, ReLU, Sigmoid, SiLU, Dropout, LayerNorm
from .training import Adam, MSE, Trainer
from .graphs import Graph
from .spatial import Conv2D, UNet2D, MeshGNN
from .pinn import CoordinateField, PINNStep

LAYERS = {
    cls.__name__: cls
    for cls in [
        Linear,
        Sequential,
        Tanh,
        ReLU,
        Sigmoid,
        SiLU,
        Dropout,
        LayerNorm,
        Conv2D,
        UNet2D,
        MeshGNN,
        CoordinateField,
    ]
}
COMPONENTS = {"Adam": Adam, "MSE": MSE, "PINNStep": PINNStep}


def register_layer(name, cls):
    """Register a trusted Layer class; custom classes implement get_config()."""
    if name in LAYERS and LAYERS[name] is not cls:
        raise ValueError(f"Layer registration already exists: {name}")
    if not issubclass(cls, Layer):
        raise ValueError("Registered layers must implement Layer")
    LAYERS[name] = cls


def register_component(name, cls):
    """Register a trusted callable class with get_config() and keyword construction."""
    if name in COMPONENTS and COMPONENTS[name] is not cls:
        raise ValueError(f"Component registration already exists: {name}")
    COMPONENTS[name] = cls


def layer_config(model):
    if type(model) in (Sequential, MLP):
        return {"type": "Sequential", "config": {"layers": [layer_config(x) for x in model.layers]}}
    name = next((k for k, cls in LAYERS.items() if type(model) is cls), None)
    if name is None:
        raise ValueError(f"Missing layer registration: {type(model).__name__}")
    if type(model) is Linear:
        config = {
            k: getattr(model, k)
            for k in ("in_features", "out_features", "kernel_init", "bias_init")
        }
    elif type(model) is Dropout:
        config = {"rate": model.rate}
    elif type(model) is LayerNorm:
        config = {"features": model.features, "epsilon": model.epsilon}
    elif type(model) in (Tanh, ReLU, Sigmoid, SiLU):
        config = {}
    else:
        config = model.get_config()
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Layer configuration must be JSON; register a layer with named initialisers"
        ) from error
    return {"type": name, "config": config}


def build_layer(spec):
    name, config = spec["type"], spec["config"]
    if name not in LAYERS:
        raise ValueError(f"Missing layer registration: {name}")
    if name == "Sequential":
        return Sequential(*(build_layer(x) for x in config["layers"]))
    return LAYERS[name](**config)


def component_config(obj):
    if obj is None:
        return None
    name = next((k for k, cls in COMPONENTS.items() if type(obj) is cls), None)
    if name is None:
        raise ValueError(f"Missing component registration: {type(obj).__name__}")
    config = asdict(obj) if type(obj) is Adam else {} if type(obj) is MSE else obj.get_config()
    return {"type": name, "config": config}


def build_component(spec):
    if spec is None:
        return None
    if spec["type"] not in COMPONENTS:
        raise ValueError(f"Missing component registration: {spec['type']}")
    return COMPONENTS[spec["type"]](**spec["config"])


def versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("jax", "flax", "optax", "orbax-checkpoint", "mlp-jax")
    }


def input_spec(example):
    if isinstance(example, Graph):
        return {
            "type": "graph",
            "arrays": [{"shape": list(x.shape), "dtype": str(x.dtype)} for x in example],
        }
    return {"type": "array", "shape": [1, *example.shape[1:]], "dtype": str(example.dtype)}


def example_from_metadata(meta):
    spec = meta.get("input_spec")
    if spec is None:
        return jnp.zeros(meta["input_shape"], meta["dtype"])
    if spec["type"] == "graph":
        return Graph(*(jnp.zeros(x["shape"], x["dtype"]) for x in spec["arrays"]))
    if spec["type"] != "array":
        raise ValueError("Unknown input specification")
    return jnp.zeros(spec["shape"], spec["dtype"])


def metadata(trainer, kind):
    if trainer.state is None:
        raise ValueError("Initialise or fit before saving")
    return {
        "format_version": 1,
        "kind": kind,
        "model": layer_config(trainer.model),
        "dtype": str(trainer.dtype),
        "input_shape": None if trainer.input_shape is None else list(trainer.input_shape),
        "input_spec": input_spec(trainer.input_example),
        "provenance": trainer.provenance,
        "dependencies": versions(),
    }


@contextmanager
def artifact_stage(path, meta):
    """Publish an artifact directory only after every writer has succeeded."""
    path = Path(path).resolve()
    if path.exists():
        raise ValueError(f"Artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        yield stage
        stage.rename(path)


def write_artifact(path, meta, tree):
    with artifact_stage(path, meta) as stage:
        with ocp.StandardCheckpointer() as checkpointer:
            checkpointer.save(stage / "arrays", tree)
            checkpointer.wait_until_finished()


def read_metadata(path, kind):
    try:
        meta = json.loads((Path(path) / "metadata.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError("Missing or invalid artifact metadata") from error
    if meta.get("format_version") != 1:
        raise ValueError("Unsupported artifact format version")
    if meta.get("kind") != kind:
        raise ValueError(f"Expected {kind} artifact")
    actual = versions()
    if meta.get("dependencies") != actual:
        raise ValueError("Dependency version mismatch; use the recorded environment")
    return meta


def read_arrays(path, template):
    try:
        with ocp.StandardCheckpointer() as checkpointer:
            restored = checkpointer.restore(Path(path).resolve() / "arrays", template)
        for actual, expected in zip(
            jax.tree.leaves(restored), jax.tree.leaves(template), strict=True
        ):
            if (
                np.shape(actual) != np.shape(expected)
                or np.asarray(actual).dtype != np.asarray(expected).dtype
            ):
                raise ValueError("Stored array shape or dtype mismatch")
        return jax.tree.map(jnp.asarray, restored)
    except Exception as error:
        raise ValueError(f"Incompatible numerical artifact: {error}") from error


def export_model(trainer, path):
    meta = metadata(trainer, "network")
    write_artifact(path, meta, {"params": trainer.state.params, "state": trainer.state.model_state})


def load_model(path):
    meta = read_metadata(path, "network")
    model = build_layer(meta["model"])
    result = Trainer(model, dtype=meta["dtype"])
    result.initialize(example_from_metadata(meta))
    assert result.state is not None
    restored = read_arrays(path, {"params": result.state.params, "state": result.state.model_state})
    result.state = result.state._replace(params=restored["params"], model_state=restored["state"])
    result.provenance = meta.get("provenance", {})
    return result


def save_checkpoint(trainer, path):
    trainer.validate_optimizer()
    meta = metadata(trainer, "checkpoint")
    meta.update(
        {
            "optimizer": component_config(trainer.optimizer),
            "groups": {name: component_config(opt) for name, opt in trainer.groups.items()},
            "frozen": list(trainer.frozen),
            "default_group": trainer.default_group,
            "loss": component_config(trainer.loss),
            "train_step": component_config(trainer.train_step),
            "seed": trainer.seed,
            "epoch": trainer.epoch,
            "history": trainer.history,
            "provenance": trainer.provenance,
        }
    )
    write_artifact(path, meta, trainer.state)


def load_checkpoint(path):
    meta = read_metadata(path, "checkpoint")
    result = Trainer(
        build_layer(meta["model"]),
        optimizer=build_component(meta["optimizer"]),
        loss=build_component(meta["loss"]),
        train_step=build_component(meta["train_step"]),
        seed=meta["seed"],
        dtype=meta["dtype"],
        frozen=meta["frozen"],
        groups={name: build_component(opt) for name, opt in meta["groups"].items()},
        default_group=meta["default_group"],
    )
    result.initialize(example_from_metadata(meta))
    result.state = read_arrays(path, result.state)
    result.epoch, result.history, result.provenance = (
        meta["epoch"],
        meta["history"],
        meta["provenance"],
    )
    return result
