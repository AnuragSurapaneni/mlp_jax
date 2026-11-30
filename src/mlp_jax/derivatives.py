"""Pointwise physical-output derivatives; prediction must be pure and deterministic."""

import jax
import jax.numpy as jnp


def input_derivative(function, x, input_names, output_names, input_name, output_name, order=1):
    """Return one scalar derivative per sample, holding other inputs fixed.

    function accepts (samples, inputs) and returns (samples, scalar outputs).
    Calls are pointwise: cross-sample coupling is intentionally excluded.
    Close over explicit parameters/state in function to differentiate residual losses.
    """
    if len(set(input_names)) != len(input_names) or len(set(output_names)) != len(output_names):
        raise ValueError("Input and output names must be unique")
    if input_name not in input_names or output_name not in output_names or order not in (1, 2):
        raise ValueError("Select known input/output names and derivative order 1 or 2")
    x = jnp.asarray(x)
    if x.ndim != 2 or x.shape[-1] != len(input_names):
        raise ValueError("Derivative inputs must be a sample-by-feature array")
    i, o = input_names.index(input_name), output_names.index(output_name)

    def scalar(row):
        value = function(row[None, :])
        if value.shape != (1, len(output_names)):
            raise ValueError("Derivative target must return one scalar per named output and sample")
        return value[0, o]

    def first(row):
        return jax.grad(scalar)(row)[i]

    selected = first if order == 1 else lambda row: jax.grad(first)(row)[i]
    return jax.vmap(selected)(x)
