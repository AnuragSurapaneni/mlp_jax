"""Synthetic ideal-gas state retrieval; not a reacting-flow accuracy claim."""

import tempfile
from pathlib import Path
import numpy as np
from mlp_jax import Adam, MLP, Trainer
from mlp_jax.cfd import FieldSchema, PODSurrogate
from mlp_jax.thermochemistry import (
    IdealGasClosure,
    OutputConstraints,
    ThermochemicalSchema,
    ThermochemicalSurrogate,
    load_thermochemical,
)

x = np.linspace(-1, 1, 24, dtype=np.float32)[:, None]
fields = np.stack(
    [
        np.broadcast_to(300 + 10 * x, (24, 4)),
        np.broadcast_to(0.4 + 0.05 * x, (24, 4)),
        np.broadcast_to(0.6 - 0.05 * x, (24, 4)),
    ],
    axis=-1,
)
pipeline = PODSurrogate(
    Trainer(MLP(1, [8], 1), optimizer=Adam(0.02)),
    FieldSchema(["temperature", "Y:A", "Y:B"], ["K", "kg/kg", "kg/kg"], "mesh4"),
    ["condition"],
    1,
)
pipeline.fit(x, fields, epochs=100)
model = ThermochemicalSurrogate(
    pipeline,
    ThermochemicalSchema(["A", "B"]),
    IdealGasClosure(["A", "B"], [28.0, 32.0], [1000.0, 1200.0]),
    OutputConstraints(min_temperature=1.0, normalize_species=True),
)
with tempfile.TemporaryDirectory() as temporary:
    path = Path(temporary) / "state-model"
    model.export(path)
    state = load_thermochemical(path).predict([[0.0]], supplied={"pressure": 101325.0})
    print({name: value.tolist() for name, value in state.items()})
print(model.evaluate(x, fields, supplied={"pressure": 101325.0}))
