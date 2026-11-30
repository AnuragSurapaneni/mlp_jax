"""Small functional layer protocol, backed by NNX numerical layers."""

from typing import Any
import jax
import jax.numpy as jnp
from flax import nnx
from .graphs import input_array


def precision(dtype):
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    if dtype == "float64" and not jax.config.x64_enabled:
        raise ValueError("Enable jax_enable_x64 before initialisation to use float64")
    return jnp.dtype(dtype)


class Layer:
    """Override initialise(key, dtype) and forward(params, state, x, training, key)."""

    def init(self, seed=0, example_input=None, dtype="float32"):
        dtype = precision(dtype)
        params, state = self.initialise(jax.random.PRNGKey(seed), dtype)
        if example_input is not None:
            self.apply(params, state, input_array(example_input, dtype))
        return params, state

    def apply(self, params, state, x, training=False, rng=None):
        return self.forward(params, state, input_array(x), training, rng)

    def initialise(self, key, dtype):
        raise NotImplementedError

    def forward(self, params, state, x, training, key):
        raise NotImplementedError


class Linear(Layer):
    def __init__(self, in_features, out_features, kernel_init="lecun_normal", bias_init="zeros"):
        if in_features < 1 or out_features < 1:
            raise ValueError("Feature sizes must be positive")
        self.in_features, self.out_features = in_features, out_features
        self.kernel_init, self.bias_init = kernel_init, bias_init
        self.graph: Any = None

    def initialise(self, key, dtype):
        layer = nnx.Linear(
            self.in_features,
            self.out_features,
            rngs=nnx.Rngs(key),
            dtype=dtype,
            param_dtype=dtype,
            kernel_init=initialiser(self.kernel_init),
            bias_init=initialiser(self.bias_init),
        )
        self.graph, state = nnx.split(layer)
        return state.to_pure_dict(), {}

    def forward(self, params, state, x, training, key):
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected inputs with last dimension {self.in_features}")
        variables = nnx.State(
            {name: nnx.VariableState(nnx.Param, value) for name, value in params.items()}
        )
        return nnx.merge(self.graph, variables)(x), state


def initialiser(value):
    if callable(value):
        return value
    choices = {
        "lecun_normal": jax.nn.initializers.lecun_normal(),
        "glorot_uniform": jax.nn.initializers.glorot_uniform(),
        "ones": jax.nn.initializers.ones,
        "zeros": jax.nn.initializers.zeros,
    }
    if value not in choices:
        raise ValueError(f"Unknown initialiser: {value}")
    return choices[value]


class StatelessLayer(Layer):
    def initialise(self, key, dtype):
        return {}, {}


class Tanh(StatelessLayer):
    def forward(self, params, state, x, training, key):
        return jnp.tanh(x), state


class ReLU(StatelessLayer):
    def forward(self, params, state, x, training, key):
        return jax.nn.relu(x), state


class Sigmoid(StatelessLayer):
    def forward(self, params, state, x, training, key):
        return jax.nn.sigmoid(x), state


class SiLU(StatelessLayer):
    def forward(self, params, state, x, training, key):
        return jax.nn.silu(x), state


class Sequential(Layer):
    def __init__(self, *layers):
        if not layers:
            raise ValueError("Sequential requires at least one layer")
        self.layers = list(layers)

    def initialise(self, key, dtype):
        params, states = {}, {}
        for i, (layer, subkey) in enumerate(
            zip(self.layers, jax.random.split(key, len(self.layers)))
        ):
            params[str(i)], states[str(i)] = layer.initialise(subkey, dtype)
        return params, states

    def forward(self, params, state, x, training, key):
        keys = [None] * len(self.layers) if key is None else jax.random.split(key, len(self.layers))
        states = {}
        for i, (layer, subkey) in enumerate(zip(self.layers, keys)):
            x, states[str(i)] = layer.apply(params[str(i)], state[str(i)], x, training, subkey)
        return x, states


class MLP(Sequential):
    def __init__(self, in_features, hidden_sizes, out_features, activation="tanh"):
        activations = {"tanh": Tanh, "relu": ReLU, "sigmoid": Sigmoid, "silu": SiLU}
        if activation not in activations:
            raise ValueError("Unknown activation")
        sizes = [in_features, *hidden_sizes, out_features]
        layers: list[Layer] = []
        for i in range(len(sizes) - 1):
            layers.append(Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(activations[activation]())
        super().__init__(*layers)


class Dropout(StatelessLayer):
    def __init__(self, rate=0.5):
        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be in [0, 1)")
        self.rate = rate

    def forward(self, params, state, x, training, key):
        if not training or self.rate == 0:
            return x, state
        if key is None:
            raise ValueError("Training dropout requires an explicit random key")
        keep = jax.random.bernoulli(key, 1 - self.rate, x.shape)
        return jnp.where(keep, x / (1 - self.rate), 0), state


class LayerNorm(Layer):
    def __init__(self, features, epsilon=1e-5):
        if features < 1 or epsilon <= 0:
            raise ValueError("Positive features and epsilon required")
        self.features, self.epsilon = features, epsilon

    def initialise(self, key, dtype):
        return {
            "scale": jnp.ones(self.features, dtype),
            "bias": jnp.zeros(self.features, dtype),
        }, {}

    def forward(self, params, state, x, training, key):
        if x.shape[-1] != self.features:
            raise ValueError("LayerNorm feature size mismatch")
        mean = jnp.mean(x, axis=-1, keepdims=True)
        variance = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(variance + self.epsilon) * params["scale"] + params[
            "bias"
        ], state
