import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from mlp_jax import Dropout, LayerNorm, Linear, Sequential, Trainer, load_model


def test_network_export_loads_in_a_fresh_process(tmp_path):
    model = Sequential(Linear(2, 3), LayerNorm(3), Dropout(0.2), Linear(3, 1))
    trainer = Trainer(model, seed=8)
    trainer.fit(np.ones((3, 2)), np.ones((3, 1)), epochs=2)
    artifact = tmp_path / "network"
    trainer.export(artifact)
    expected = np.asarray(trainer.predict([[1.0, 1.0]]))
    env = dict(os.environ, PYTHONPATH=str(Path("src").resolve()))
    code = "from mlp_jax import load_model; import numpy as np; m=load_model(__import__('sys').argv[1]); print(float(m.predict([[1.,1.]])[0,0]))"
    value = subprocess.check_output([sys.executable, "-c", code, str(artifact)], env=env, text=True)
    assert float(value.strip()) == pytest.approx(float(expected[0, 0]), abs=1e-6, rel=1e-6)
    loaded = load_model(artifact)
    np.testing.assert_allclose(loaded.predict([[1.0, 1.0]]), expected, atol=1e-6, rtol=1e-6)
    metadata = json.loads((artifact / "metadata.json").read_text())
    assert metadata["kind"] == "network"
    assert "optimizer" not in metadata
    metadata["format_version"] = 999
    (artifact / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="version"):
        load_model(artifact)


def test_registered_custom_layer_and_corrupt_shapes_fail_clearly(tmp_path):
    import jax.numpy as jnp
    from mlp_jax import Layer, register_layer

    class CustomScale(Layer):
        def __init__(self, scale=2.0):
            self.scale = scale

        def initialise(self, key, dtype):
            return {"scale": jnp.array(self.scale, dtype)}, {}

        def forward(self, params, state, x, training, key):
            return x * params["scale"], state

        def get_config(self):
            return {"scale": self.scale}

    trainer = Trainer(CustomScale())
    trainer.initialize([[1.0]])
    with pytest.raises(ValueError, match="registration"):
        trainer.export(tmp_path / "unregistered")
    register_layer("test.CustomScale", CustomScale)
    trainer.export(tmp_path / "custom")
    loaded = load_model(tmp_path / "custom")
    np.testing.assert_allclose(loaded.predict([[3.0]]), [[6.0]], atol=1e-6, rtol=1e-6)
    file = tmp_path / "custom" / "metadata.json"
    metadata = json.loads(file.read_text())
    metadata["model"]["type"] = "missing"
    file.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="registration"):
        load_model(tmp_path / "custom")
    linear = Trainer(Linear(1, 1))
    linear.initialize([[1.0]])
    linear.export(tmp_path / "shape")
    file = tmp_path / "shape" / "metadata.json"
    metadata = json.loads(file.read_text())
    metadata["model"]["config"]["out_features"] = 2
    file.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="shape|Incompatible"):
        load_model(tmp_path / "shape")
