import jax
import jax.numpy as jnp
import numpy as np
from mlp_jax import Layer, Linear, ReLU, Sequential, Trainer


class Scale(Layer):
    def initialise(self, key, dtype):
        return {"scale": jnp.array(2.0, dtype)}, {}

    def forward(self, params, state, x, training, key):
        return params["scale"] * x, state


def test_custom_layer_and_initialisers_compose_and_differentiate():
    model = Sequential(Linear(1, 1, kernel_init="ones", bias_init="zeros"), ReLU(), Scale())
    params, state = model.init(example_input=jnp.ones((1, 1)))
    y, _ = model.apply(params, state, jnp.array([[3.0]]))
    np.testing.assert_allclose(y, [[6.0]], rtol=1e-6, atol=1e-6)
    derivative = jax.grad(lambda z: model.apply(params, state, z.reshape(1, 1))[0].sum())(
        jnp.array(3.0)
    )
    np.testing.assert_allclose(derivative, 2.0, rtol=1e-6, atol=1e-6)
    trainer = Trainer(model)
    trainer.fit(jnp.ones((4, 1)), jnp.ones((4, 1)), epochs=2)


def test_dropout_and_normalisation_have_explicit_modes_and_keys():
    from mlp_jax import Dropout, LayerNorm

    model = Sequential(LayerNorm(3), Dropout(0.5))
    x = jnp.tile(jnp.array([[1.0, 2.0, 3.0]]), (20, 1))
    params, state = model.init(example_input=x)
    inference, _ = model.apply(params, state, x)
    np.testing.assert_allclose(inference[0], [-1.2247357, 0.0, 1.2247357], atol=1e-5, rtol=1e-6)
    key = jax.random.PRNGKey(9)
    a, _ = model.apply(params, state, x, training=True, rng=key)
    b, _ = model.apply(params, state, x, training=True, rng=key)
    c, _ = model.apply(params, state, x, training=True, rng=jax.random.PRNGKey(10))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.testing.assert_array_equal(inference, model.apply(params, state, x)[0])
