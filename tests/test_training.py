import numpy as np
from mlp_jax import Adam, MLP, MSE, Trainer


def test_mlp_learns_nonlinear_regression_and_exposes_explicit_state():
    x = np.linspace(-1, 1, 41, dtype=np.float32)[:, None]
    y = np.sin(2 * x)
    trainer = Trainer(MLP(1, [12], 1), optimizer=Adam(0.03), loss=MSE(), seed=7)
    trainer.fit(x, y, epochs=120)
    prediction = trainer.predict(x)
    assert np.mean((prediction - y) ** 2) < 0.03
    explicit, state = trainer.model.apply(trainer.state.params, trainer.state.model_state, x)
    np.testing.assert_allclose(explicit, prediction, atol=1e-6, rtol=1e-6)


def test_invalid_shapes_fail_clearly():
    import pytest

    trainer = Trainer(MLP(2, [3], 1))
    with pytest.raises(ValueError, match="last dimension"):
        trainer.fit(np.ones((3, 1)), np.ones((3, 1)), epochs=1)
    with pytest.raises(ValueError, match="Target shape"):
        Trainer(MLP(1, [3], 1)).fit(np.ones((3, 1)), np.ones((3, 2)), epochs=1)
