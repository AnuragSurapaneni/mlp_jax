import jax
import jax.numpy as jnp
import numpy as np
from mlp_jax import Batch, Layer, Trainer, input_derivative


class Cubic(Layer):
    def initialise(self, key, dtype):
        return {"amplitude": jnp.array(0.5, dtype)}, {}

    def forward(self, params, state, x, training, key):
        return params["amplitude"] * (2 * x + 1) ** 3 * 3 + 4, state


def test_physical_derivatives_and_gradients_through_residual_training():
    model = Cubic()
    params, state = model.init()
    x = jnp.array([[0.0], [0.5]])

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

    np.testing.assert_allclose(derivative(params, 1), [9.0, 36.0])
    np.testing.assert_allclose(derivative(params, 2), [36.0, 72.0])

    def residual(p):
        return jnp.mean((derivative(p, 2) / jnp.array([72.0, 144.0]) - 1) ** 2)

    np.testing.assert_allclose(jax.grad(residual)(params)["amplitude"], -1.0)

    def step(s, batch):
        value, grads = jax.value_and_grad(residual)(s.params)
        return s._replace(
            params=jax.tree.map(lambda p, g: p - 0.1 * g, s.params, grads), step=s.step + 1
        ), {"loss": value}

    trainer = Trainer(model, train_step=step)
    trainer.fit(lambda epoch: [Batch(x)], epochs=30)
    assert trainer.history[-1]["loss"] < 1e-5
