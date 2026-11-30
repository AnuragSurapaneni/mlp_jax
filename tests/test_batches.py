import numpy as np
import pytest
from mlp_jax import Batch, Linear, Trainer


def test_iterators_validation_weighted_metrics_and_callback_stop():
    x = np.zeros((3, 1), np.float32)
    y = np.array([[1.0], [1.0], [4.0]], np.float32)

    def batches(epoch):
        return [Batch(x[:2], y[:2]), Batch(x[2:], y[2:])]

    from mlp_jax import Adam

    trainer = Trainer(Linear(1, 1, kernel_init="zeros"), optimizer=Adam(0.0))
    seen = []

    def stop(trainer, metrics):
        seen.append(metrics)
        return False

    history = trainer.fit(batches, epochs=4, callbacks=[stop], validation_data=(x, y))
    assert len(history) == 1
    assert history[0]["loss"] == pytest.approx(6.0, rel=1e-6, abs=1e-6)
    assert history[0]["val_loss"] == pytest.approx(6.0, rel=1e-6, abs=1e-6)
    assert trainer.epoch == 1
    with pytest.raises(ValueError, match="restartable"):
        trainer.fit(iter(batches(0)), epochs=1)
