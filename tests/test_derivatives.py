import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mlp_jax import Batch, Layer, Trainer, input_derivative


class Cubic(Layer):
    def initialise(self, key, dtype):
        return {"amplitude": jnp.array(0.5, dtype)}, {}

    def forward(self, params, state, x, training, key):
        return params["amplitude"] * (2 * x + 1) ** 3 * 3 + 4, state


def check_derivatives(dtype):
    model = Cubic()
    params, state = model.init(dtype=dtype)
    x = jnp.array([[0.0], [0.5]], dtype=dtype)

    def derivative(p, order):
        return input_derivative(
            lambda z: model.apply(p, state, z)[0],
            x,
            ["coordinate"],
            ["physical"],
            "coordinate",
            "physical",
            order,
        )

    np.testing.assert_allclose(derivative(params, 1), [9.0, 36.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(derivative(params, 2), [36.0, 72.0], rtol=1e-6, atol=1e-6)

    def residual(p):
        return jnp.mean((derivative(p, 2) / jnp.array([72.0, 144.0]) - 1) ** 2)

    np.testing.assert_allclose(jax.grad(residual)(params)["amplitude"], -1.0, rtol=1e-6, atol=1e-6)

    def step(s, batch):
        value, grads = jax.value_and_grad(residual)(s.params)
        return s._replace(
            params=jax.tree.map(lambda p, g: p - 0.1 * g, s.params, grads), step=s.step + 1
        ), {"loss": value}

    trainer = Trainer(model, train_step=step, dtype=dtype)
    trainer.fit(lambda epoch: [Batch(x)], epochs=30)
    assert trainer.history[-1]["loss"] < 1e-5




@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_derivative_residual_workflow_in_isolated_precision_modes(dtype):
    import os
    from pathlib import Path
    import subprocess
    import sys

    script = "import jax,runpy,sys; jax.config.update('jax_enable_x64',sys.argv[1]=='float64'); runpy.run_path('tests/test_derivatives.py')['check_derivatives'](sys.argv[1])"
    subprocess.run(
        [sys.executable, "-c", script, dtype],
        env=dict(os.environ, PYTHONPATH=str(Path("src").resolve())),
        check=True,
        capture_output=True,
        text=True,
    )
