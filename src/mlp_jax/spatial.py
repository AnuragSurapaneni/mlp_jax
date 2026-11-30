"""Small structured-grid and mesh models using explicit parameter/state trees."""

import jax
import jax.numpy as jnp
from .models import Layer, MLP, Sequential, SiLU, initialiser
from .graphs import Graph


class Conv2D(Layer):
    """NHWC convolution with explicit SAME or VALID padding."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding="SAME"):
        if min(in_channels, out_channels, kernel_size, stride) < 1:
            raise ValueError("Channel, kernel and stride sizes must be positive")
        if padding not in ("SAME", "VALID"):
            raise ValueError("padding must be SAME or VALID")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def initialise(self, key, dtype):
        shape = (self.kernel_size, self.kernel_size, self.in_channels, self.out_channels)
        return {
            "kernel": initialiser("lecun_normal")(key, shape, dtype),
            "bias": jnp.zeros(self.out_channels, dtype),
        }, {}

    def forward(self, params, state, x, training, key):
        if x.ndim != 4 or x.shape[-1] != self.in_channels:
            raise ValueError("Conv2D expects NHWC inputs with matching channels")
        y = jax.lax.conv_general_dilated(
            x,
            params["kernel"],
            (self.stride, self.stride),
            self.padding,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        return y + params["bias"], state

    def get_config(self):
        return {
            name: getattr(self, name)
            for name in ("in_channels", "out_channels", "kernel_size", "stride", "padding")
        }


class UNet2D(Layer):
    """One-level U-Net with a skip connection; odd grid dimensions are supported.

    SAME convolution uses zero padding. Physical boundary enforcement belongs to
    explicit data channels or a user-supplied output transformation.
    """

    def __init__(self, in_channels, out_channels, width=16):
        self.in_channels, self.out_channels, self.width = in_channels, out_channels, width
        self.blocks = {
            "encoder": Sequential(Conv2D(in_channels, width), SiLU(), Conv2D(width, width), SiLU()),
            "down": Sequential(
                Conv2D(width, 2 * width, stride=2), SiLU(), Conv2D(2 * width, 2 * width), SiLU()
            ),
            "decoder": Sequential(
                Conv2D(3 * width, width), SiLU(), Conv2D(width, out_channels, kernel_size=1)
            ),
        }

    def initialise(self, key, dtype):
        params, states = {}, {}
        for (name, block), subkey in zip(self.blocks.items(), jax.random.split(key, 3)):
            params[name], states[name] = block.initialise(subkey, dtype)
        return params, states

    def forward(self, params, state, x, training, key):
        keys = [None] * 3 if key is None else jax.random.split(key, 3)
        high, encoder = self.blocks["encoder"].apply(
            params["encoder"], state["encoder"], x, training, keys[0]
        )
        low, down = self.blocks["down"].apply(
            params["down"], state["down"], high, training, keys[1]
        )
        up = jax.image.resize(low, (*high.shape[:-1], low.shape[-1]), method="linear")
        result, decoder = self.blocks["decoder"].apply(
            params["decoder"], state["decoder"], jnp.concatenate([high, up], -1), training, keys[2]
        )
        return result, {"encoder": encoder, "down": down, "decoder": decoder}

    def get_config(self):
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "width": self.width,
        }


class MeshGNN(Layer):
    """Directed edge message passing with mean aggregation and residual node updates.

    Include coordinates and boundary labels in nodes, relative geometry in edges,
    and operating conditions in globals. Supply both edge directions if needed.
    """

    def __init__(
        self, node_features, edge_features, global_features, out_features, width=32, steps=3
    ):
        if min(node_features, out_features, width, steps) < 1:
            raise ValueError("Positive node/output/hidden sizes and steps required")
        if min(edge_features, global_features) < 0:
            raise ValueError("Edge and global feature sizes cannot be negative")
        self.node_features, self.edge_features = node_features, edge_features
        self.global_features, self.out_features = global_features, out_features
        self.width, self.steps = width, steps
        self.blocks = {
            "encoder": MLP(node_features + global_features, [width], width, "silu"),
            "decoder": MLP(width, [width], out_features, "silu"),
        }
        for i in range(steps):
            self.blocks[f"edge_{i}"] = MLP(2 * width + edge_features, [width], width, "silu")
            self.blocks[f"node_{i}"] = MLP(2 * width, [width], width, "silu")

    def initialise(self, key, dtype):
        params, states = {}, {}
        for (name, block), subkey in zip(
            self.blocks.items(), jax.random.split(key, len(self.blocks))
        ):
            params[name], states[name] = block.initialise(subkey, dtype)
        return params, states

    def forward(self, params, state, x, training, key):
        if not isinstance(x, Graph):
            raise ValueError("MeshGNN requires a Graph input")
        if (x.nodes.shape[-1], x.edges.shape[-1], x.globals.shape[-1]) != (
            self.node_features,
            self.edge_features,
            self.global_features,
        ):
            raise ValueError("Graph feature sizes do not match MeshGNN")
        states = {}

        def apply(name, value):
            result, states[name] = self.blocks[name].apply(
                params[name], state[name], value, training, key
            )
            return result

        h = apply("encoder", jnp.concatenate([x.nodes, x.globals[x.node_graph]], -1))
        degree = jnp.zeros((len(x.nodes), 1), h.dtype).at[x.receivers].add(1)
        for i in range(self.steps):
            messages = apply(
                f"edge_{i}", jnp.concatenate([h[x.senders], h[x.receivers], x.edges], -1)
            )
            aggregate = jnp.zeros_like(h).at[x.receivers].add(messages) / jnp.maximum(degree, 1)
            h = h + apply(f"node_{i}", jnp.concatenate([h, aggregate], -1))
        return apply("decoder", h), states

    def get_config(self):
        return {
            name: getattr(self, name)
            for name in (
                "node_features",
                "edge_features",
                "global_features",
                "out_features",
                "width",
                "steps",
            )
        }
