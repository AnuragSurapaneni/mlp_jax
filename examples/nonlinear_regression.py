"""Run: python examples/nonlinear_regression.py"""

import numpy as np
from mlp_jax import Adam, MLP, MSE, Trainer

x = np.linspace(-1, 1, 81, dtype=np.float32)[:, None]
y = np.sin(2 * x)
trainer = Trainer(MLP(1, [16, 16], 1), optimizer=Adam(0.02), loss=MSE(), seed=42)
trainer.fit(x[::2], y[::2], validation_data=(x[1::2], y[1::2]), epochs=150)
prediction = trainer.predict(x[1::2])
print(
    {
        "held_out_mse": float(np.mean((prediction - y[1::2]) ** 2)),
        "baseline_mse": float(np.mean((y[::2].mean() - y[1::2]) ** 2)),
    }
)
