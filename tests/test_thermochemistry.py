import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from mlp_jax import Adam, MLP, Trainer
from mlp_jax.cfd import FieldSchema, PODSurrogate
from mlp_jax.thermochemistry import (
    IdealGasClosure,
    OutputConstraints,
    ThermochemicalSchema,
    ThermochemicalSurrogate,
    load_thermochemical,
)


def test_thermochemical_bundle_closure_and_constraints(tmp_path):
    x = np.linspace(-1, 1, 12, dtype=np.float32)[:, None]
    data = np.stack(
        [
            np.broadcast_to(300 + 10 * x, (12, 3)),
            np.broadcast_to(0.4 + 0.05 * x, (12, 3)),
            np.broadcast_to(0.6 - 0.05 * x, (12, 3)),
        ],
        axis=-1,
    )
    pod = PODSurrogate(
        Trainer(MLP(1, [4], 1), optimizer=Adam(0.02)),
        FieldSchema(["temperature", "Y:A", "Y:B"], ["K", "kg/kg", "kg/kg"], "mesh3"),
        ["condition"],
        1,
    )
    pod.fit(x, data, epochs=20)
    schema = ThermochemicalSchema(["A", "B"])
    closure = IdealGasClosure(["A", "B"], [28.0, 32.0], [1000.0, 1200.0])
    model = ThermochemicalSurrogate(pod, schema, closure, OutputConstraints(1.0, True))
    result = model.predict(x, supplied={"pressure": 101325.0})
    np.testing.assert_allclose(result["Y:A"] + result["Y:B"], 1.0, atol=1e-6, rtol=1e-6)
    assert np.all(result["density"] > 0)
    known = closure.derive(
        {
            "temperature": np.array([300.0]),
            "pressure": np.array([101325.0]),
            "Y:A": np.array([1.0]),
            "Y:B": np.array([0.0]),
        }
    )
    np.testing.assert_allclose(known["density"], [1.13741566], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(known["cp"], [1000.0], rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="supplied"):
        model.predict(x)
    artifact = tmp_path / "thermo"
    model.export(artifact)
    loaded = load_thermochemical(artifact)
    np.testing.assert_allclose(
        loaded.predict(x, supplied={"pressure": 101325.0})["density"],
        result["density"],
        atol=1e-6,
        rtol=1e-6,
    )
    metrics = model.evaluate(x, data, supplied={"pressure": 101325.0})
    assert "Y:A" in metrics["field_rmse"]
    assert metrics["constrained"]["species_sum_error"] < 1e-6
    env = dict(os.environ, PYTHONPATH=str(Path("src").resolve()))
    code = "from mlp_jax.thermochemistry import load_thermochemical; import sys; m=load_thermochemical(sys.argv[1]); print(float(m.predict([[0.]], supplied={'pressure':101325.})['density'][0,0]))"
    value = subprocess.check_output([sys.executable, "-c", code, str(artifact)], env=env, text=True)
    assert float(value.strip()) == pytest.approx(
        float(model.predict([[0.0]], supplied={"pressure": 101325.0})["density"][0, 0]),
        abs=1e-6,
        rel=1e-6,
    )
