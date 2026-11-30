"""Custom layer and complete JIT-compatible update step through the public trainer."""

import jax
import jax.numpy as jnp
from mlp_jax import Batch, Layer, Trainer, register_layer, register_component


class Scale(Layer):
    def initialise(self, key, dtype):
        return {"scale": jnp.array(0.5, dtype)}, {}

    def forward(self, params, state, x, training, key):
        return params["scale"] * x, state

    def get_config(self):
        return {}


class ScaleStep:
    def __init__(self, lr=0.1):
        self.lr = lr

    def __call__(self, state, batch):
        def objective(params):
            return jnp.mean((params["scale"] * batch.inputs - batch.targets) ** 2)

        loss, grads = jax.value_and_grad(objective)(state.params)
        return state._replace(
            params=jax.tree.map(lambda p, g: p - self.lr * g, state.params, grads),
            step=state.step + 1,
        ), {"loss": loss}

    def get_config(self):
        return {"lr": self.lr}


register_layer("example.Scale", Scale)
register_component("example.ScaleStep", ScaleStep)
trainer = Trainer(Scale(), train_step=ScaleStep())
records = []


def log_epoch(trainer, metrics):
    records.append(metrics)


trainer.fit(
    lambda epoch: [
        Batch(jnp.ones((3, 1)), jnp.ones((3, 1)) * 2),
        Batch(jnp.ones((1, 1)), jnp.ones((1, 1)) * 2),
    ],
    epochs=40,
    validation_data=(jnp.ones((2, 1)), jnp.ones((2, 1)) * 2),
    callbacks=[log_epoch],
)
print({"epochs_logged": len(records), "last_metrics": records[-1]})
print({"prediction": float(trainer.predict([[1.0]])[0, 0])})
