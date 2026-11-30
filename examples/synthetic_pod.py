"""Synthetic integration demonstration, not scientific CFD validation."""

import tempfile
from pathlib import Path
import numpy as np
from mlp_jax import Adam, MLP, Trainer
from mlp_jax.cfd import FieldSchema, PODSurrogate, load_surrogate, simulation_split


def dataset():
    conditions = np.linspace(-1, 1, 60, dtype=np.float32)[:, None]
    grid = np.linspace(0, 1, 16, dtype=np.float32)
    fields = (2 + conditions[:, 0, None] * np.cos(grid)[None, :])[..., None]
    return conditions, fields


def main():
    x, fields = dataset()
    train, val, test = simulation_split(np.arange(len(x)), seed=42)
    surrogate = PODSurrogate(
        Trainer(MLP(1, [16], 1), optimizer=Adam(0.02)),
        FieldSchema(["scalar"], ["arbitrary"], "reference-grid-16"),
        input_names=["condition"],
        input_units=["dimensionless"],
        rank=1,
    )
    surrogate.fit(x[train], fields[train], validation_data=(x[val], fields[val]), epochs=150)
    print(surrogate.evaluate(x[test], fields[test]))
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "pipeline"
        surrogate.export(path)
        np.testing.assert_allclose(
            load_surrogate(path).predict(x[test])["scalar"],
            surrogate.predict(x[test])["scalar"],
            atol=1e-6,
        )
        print("Inference bundle round trip passed")


if __name__ == "__main__":
    main()
