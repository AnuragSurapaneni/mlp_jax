import jax
import jax.numpy as jnp
import numpy as np
from mlp_jax import (
    Adam,
    Dropout,
    Layer,
    Linear,
    Sequential,
    Trainer,
    load_checkpoint,
    register_component,
    register_layer,
)


class Counter(Layer):
    def initialise(self, key, dtype):
        return {}, {"count": jnp.array(0)}

    def forward(self, params, state, x, training, key):
        return x, {"count": state["count"] + int(training)}

    def get_config(self):
        return {}


class RegisteredStep:
    def __init__(self, rate=0.02):
        self.rate = rate

    def __call__(self, state, batch):
        key, next_key = jax.random.split(state.rng)
        noise = jax.random.normal(key, ())
        params = jax.tree.map(lambda p: p - self.rate * noise, state.params)
        return state._replace(params=params, rng=next_key, step=state.step + 1), {"loss": noise**2}

    def get_config(self):
        return {"rate": self.rate}


def test_stochastic_stateful_grouped_checkpoint_continues(tmp_path):
    register_layer("test.Counter", Counter)
    x = np.arange(12, dtype=np.float32).reshape(6, 2) / 10
    y = x[:, :1]
    model = Sequential(Linear(2, 4), Counter(), Dropout(0.3), Linear(4, 1))
    trainer = Trainer(
        model, optimizer=Adam(0.01), groups={"0/kernel": Adam(0.02)}, frozen=["0/bias"], seed=5
    )
    trainer.fit(x, y, epochs=2, shuffle=True, batch_size=2)
    trainer.save_checkpoint(tmp_path / "checkpoint")
    restored = load_checkpoint(tmp_path / "checkpoint")
    trainer.fit(x, y, epochs=2, shuffle=True, batch_size=2)
    restored.fit(x, y, epochs=2, shuffle=True, batch_size=2)
    for a, b in zip(jax.tree.leaves(trainer.state), jax.tree.leaves(restored.state), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)
    assert trainer.epoch == restored.epoch == 4
    assert int(restored.state.model_state["1"]["count"]) == 12
    register_component("test.Step", RegisteredStep)
    custom = Trainer(Linear(2, 1), train_step=RegisteredStep())
    custom.fit(x, y, epochs=1)
    custom.save_checkpoint(tmp_path / "custom")
    loaded = load_checkpoint(tmp_path / "custom")
    custom.fit(x, y, epochs=1)
    loaded.fit(x, y, epochs=1)
    np.testing.assert_array_equal(custom.predict(x), loaded.predict(x))
