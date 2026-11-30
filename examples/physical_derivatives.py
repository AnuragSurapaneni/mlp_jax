"""Physical scaling chain rules; coordinate derivatives require a coordinate representation."""

import jax
import jax.numpy as jnp
from mlp_jax import input_derivative

x = jnp.array([[0.0], [0.5]])


def physical(amplitude, coordinates):
    return amplitude * 3 * (2 * coordinates + 1) ** 3 + 4


def residual(amplitude):
    second = input_derivative(
        lambda z: physical(amplitude, z), x, ["coordinate"], ["field"], "coordinate", "field", 2
    )
    return jnp.mean((second / jnp.array([72.0, 144.0]) - 1) ** 2)


print(
    {
        "first": input_derivative(
            lambda z: physical(1.0, z), x, ["coordinate"], ["field"], "coordinate", "field", 1
        ).tolist(),
        "second": input_derivative(
            lambda z: physical(1.0, z), x, ["coordinate"], ["field"], "coordinate", "field", 2
        ).tolist(),
        "parameter_gradient": float(jax.grad(residual)(0.5)),
    }
)
