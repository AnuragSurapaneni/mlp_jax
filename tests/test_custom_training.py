import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mlp_jax import Batch, Linear, Trainer


def test_custom_step_preserves_orchestration_and_has_explicit_updates():
    def objective(prediction, target, auxiliary):
        return jnp.mean((prediction - target) ** 2) * auxiliary["weight"]

    def step(state, batch):
        params = jax.tree.map(lambda p: p * 0.5, state.params)
        return state._replace(params=params, step=state.step + 1), {"loss": jnp.array(3.0)}

    trainer = Trainer(Linear(1, 1, kernel_init="ones"), loss=objective, train_step=step)

    def factory(epoch):
        return [Batch(np.ones((2, 1)), np.zeros((2, 1)), {"weight": 2.0})]

    history = trainer.fit(factory, epochs=2)
    np.testing.assert_allclose(trainer.predict([[1.0]]), [[0.25]], rtol=1e-6, atol=1e-6)
    assert int(trainer.state.step) == 2
    assert history[-1]["loss"] == 3.0
    trainer2 = Trainer(Linear(1, 1), loss=objective)
    trainer2.fit(factory, epochs=2)
    invalid = Trainer(Linear(1, 1), train_step=lambda state, batch: (state, {"loss": jnp.ones(2)}))
    with pytest.raises(ValueError, match="scalar"):
        invalid.fit(factory, epochs=1)


def test_bad_state_is_rejected_without_corrupting_trainer():
    trainer = Trainer(
        Linear(1, 1),
        train_step=lambda state, batch: (state._replace(params={}), {"loss": jnp.array(0.0)}),
    )
    with pytest.raises(ValueError, match="state structure"):
        trainer.fit(np.ones((2, 1)), np.ones((2, 1)), epochs=1)
    assert "kernel" in trainer.state.params
