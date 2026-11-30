import numpy as np
from mlp_jax import Adam, MLP, Trainer
from mlp_jax.cfd import FieldSchema, PODSurrogate, simulation_split


def fields(x):
    grid = np.linspace(0, 1, 8)
    return (2 + x[:, 0, None] * np.cos(grid)[None, :])[..., None].astype(np.float32)


def test_conditions_to_fields_fits_only_training_cases_and_reports_errors():
    x = np.linspace(-1, 1, 40, dtype=np.float32)[:, None]
    train, val, test = simulation_split(np.arange(40), seed=3)
    schema = FieldSchema(["scalar"], ["arbitrary"], "reference-8")
    surrogate = PODSurrogate(
        Trainer(MLP(1, [8], 1), optimizer=Adam(0.03)), schema, input_names=["condition"], rank=1
    )
    surrogate.fit(x[train], fields(x[train]), validation_data=(x[val], fields(x[val])), epochs=100)
    prediction = surrogate.predict(x[test])
    assert prediction["scalar"].shape == (len(test), 8)
    metrics = surrogate.evaluate(x[test], fields(x[test]))
    assert metrics["field_error"] < metrics["baseline_error"]
    assert metrics["truncation_error"] < 1e-5
    assert set(metrics) == {
        "coefficient_error",
        "field_error",
        "baseline_error",
        "truncation_error",
    }
    np.testing.assert_allclose(
        surrogate.pod.mean, fields(x[train]).reshape(len(train), -1).mean(0), atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        surrogate.pod.reconstruct(surrogate.pod.project(fields(x[test]))),
        fields(x[test]),
        atol=1e-5,
        rtol=1e-6,
    )
    repeated = np.repeat(np.arange(10), 2)
    splits = simulation_split(repeated, seed=2)
    groups = [set(repeated[indices]) for indices in splits]
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]


def test_complete_pipeline_export_and_fresh_process_loading(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from mlp_jax.cfd import load_surrogate

    x = np.array([[-1.0], [0.0], [1.0]], np.float32)
    schema = FieldSchema(["scalar"], ["arbitrary"], "mesh-8")
    surrogate = PODSurrogate(Trainer(MLP(1, [4], 1)), schema, ["condition"], 1)
    surrogate.fit(x, fields(x), epochs=2)
    artifact = tmp_path / "pipeline"
    surrogate.export(artifact)
    loaded = load_surrogate(artifact)
    np.testing.assert_allclose(
        loaded.predict(x)["scalar"], surrogate.predict(x)["scalar"], atol=1e-6, rtol=1e-6
    )
    env = dict(os.environ, PYTHONPATH=str(Path("src").resolve()))
    code = "from mlp_jax.cfd import load_surrogate; import sys; m=load_surrogate(sys.argv[1]); print(float(m.predict({'condition':[0.]})['scalar'][0,0]))"
    value = subprocess.check_output([sys.executable, "-c", code, str(artifact)], env=env, text=True)
    np.testing.assert_allclose(
        float(value.strip()), surrogate.predict([[0.0]])["scalar"][0, 0], atol=1e-6, rtol=1e-6
    )
    import pytest

    with pytest.raises(ValueError, match="Mesh"):
        loaded.predict(x, mesh_id="different")


def test_validation_values_do_not_change_fitted_preprocessing():
    x = np.array([[-1.0], [0.0], [1.0]], np.float32)

    def build(validation):
        s = PODSurrogate(Trainer(MLP(1, [2], 1)), FieldSchema(["scalar"], ["u"], "mesh"), ["c"], 1)
        s.fit(x, fields(x), validation_data=(x, validation), epochs=1)
        return s

    a, b = build(fields(x)), build(fields(x) * 1000)
    np.testing.assert_array_equal(a.pod.basis, b.pod.basis)
    np.testing.assert_array_equal(a.input_scaler.mean, b.input_scaler.mean)
    np.testing.assert_array_equal(a.target_scaler.scale, b.target_scaler.scale)


def test_registered_custom_fitted_transform_survives_export(tmp_path):
    from mlp_jax import register_component
    from mlp_jax.cfd import StandardScaler, load_surrogate

    class CustomScaler(StandardScaler):
        def __init__(self, factor=2.0):
            self.factor = factor

        def fit(self, values):
            super().fit(values)
            self.scale = self.scale * self.factor
            return self

        def get_config(self):
            return {"factor": self.factor}

    register_component("test.CustomScaler", CustomScaler)
    x = np.array([[-1.0], [0.0], [1.0]], np.float32)
    model = PODSurrogate(
        Trainer(MLP(1, [3], 1)),
        FieldSchema(["scalar"], ["u"], "mesh"),
        ["condition"],
        1,
        input_transform=CustomScaler(3.0),
    )
    model.fit(x, fields(x), epochs=2)
    model.export(tmp_path / "custom-transform")
    loaded = load_surrogate(tmp_path / "custom-transform")
    assert isinstance(loaded.input_scaler, CustomScaler)
    assert loaded.input_scaler.factor == 3.0
    np.testing.assert_allclose(
        loaded.predict(x)["scalar"], model.predict(x)["scalar"], atol=1e-6, rtol=1e-6
    )
