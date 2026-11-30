"""Small backend comparison; run in an isolated JAX environment."""

import importlib.metadata as md
import tempfile
from pathlib import Path
import jax

import jax.numpy as jnp
import numpy as np
from flax import linen as nn, nnx
import equinox as eqx
import optax
import orbax.checkpoint as ocp

jax.config.update("jax_enable_x64", True)


class LinenLayer(nn.Module):
    @nn.compact
    def __call__(self, x):
        w = self.param("w", nn.initializers.ones, (1, 1))
        b = self.param("b", nn.initializers.zeros, (1,))
        return jnp.tanh(x @ w + b)


class NNXLayer(nnx.Module):
    def __init__(self, p):
        self.w, self.b = nnx.Param(p["w"]), nnx.Param(p["b"])

    def __call__(self, x):
        return jnp.tanh(x @ self.w.value + self.b.value)


class EQXLayer(eqx.Module):
    w: jax.Array
    b: jax.Array

    def __call__(self, x):
        return jnp.tanh(x @ self.w + self.b)


print({n: md.version(n) for n in ["jax", "flax", "equinox", "optax", "orbax-checkpoint"]})
print("devices", jax.devices())
for dtype in (jnp.float32, jnp.float64):
    p = {"w": jnp.ones((1, 1), dtype), "b": jnp.zeros((1,), dtype)}
    x = jnp.asarray([[0.2], [0.5]], dtype)
    lm = LinenLayer()
    graph, template = nnx.split(NNXLayer(p))

    def nnx_apply(p, x):
        state = jax.tree.map(lambda z: z, template)
        state["w"].value, state["b"].value = p["w"], p["b"]
        return nnx.merge(graph, state)(x)

    adapters = {
        "linen": lambda p, x: lm.apply({"params": p}, x),
        "nnx": nnx_apply,
        "equinox": lambda p, x: EQXLayer(**p)(x),
    }
    results = []
    for name, apply in adapters.items():
        tx = optax.partition(
            {"train": optax.adam(0.01), "freeze": optax.set_to_zero()},
            {"w": "train", "b": "freeze"},
        )

        def loss(p):
            return jnp.mean((apply(p, x) - 0.7) ** 2)

        @jax.jit
        def step(p, s):
            value, grads = jax.value_and_grad(loss)(p)
            updates, s = tx.update(grads, s, p)
            return optax.apply_updates(p, updates), s, value

        ps, os = p, tx.init(p)
        initial = float(loss(ps))
        for _ in range(8):
            ps, os, _ = step(ps, os)
        assert float(loss(ps)) < initial
        np.testing.assert_array_equal(ps["b"], p["b"])
        derivative = jax.grad(jax.grad(lambda z: apply(ps, z.reshape(1, 1)).sum()))(
            jnp.asarray(0.2, dtype)
        )
        assert jnp.isfinite(derivative)
        key = jax.random.PRNGKey(7)
        checkpoint = {"params": ps, "optimizer": os, "rng": key, "step": jnp.array(8)}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "checkpoint"
            with ocp.StandardCheckpointer() as cp:
                cp.save(path, checkpoint)
                cp.wait_until_finished()
                restored = cp.restore(path, checkpoint)
            a = step(ps, os)
            b = step(restored["params"], restored["optimizer"])
            for aa, bb in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_array_equal(aa, bb)
            np.testing.assert_array_equal(restored["rng"], key)
        assert apply(ps, x).dtype == dtype
        results.append(np.asarray(apply(ps, x)))
        print(
            name,
            str(dtype),
            "PASS: jit/training/freeze/second-derivative/continuation",
            float(loss(ps)),
        )
    for result in results[1:]:
        np.testing.assert_allclose(result, results[0], rtol=1e-6, atol=1e-7)
print("All comparisons passed")
