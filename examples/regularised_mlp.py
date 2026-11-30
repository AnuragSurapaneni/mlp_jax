"""Dropout and layer normalisation through the public trainer."""

import numpy as np
from mlp_jax import Adam, Dropout, LayerNorm, Linear, Sequential, Tanh, Trainer

x = np.linspace(-1, 1, 40, dtype=np.float32)[:, None]
model = Sequential(Linear(1, 8), LayerNorm(8), Tanh(), Dropout(0.1), Linear(8, 1))
trainer = Trainer(model, optimizer=Adam(0.02), seed=42)
trainer.fit(x, np.sin(x), epochs=50)
a, b = trainer.predict(x), trainer.predict(x)
np.testing.assert_array_equal(a, b)
print({"mse": float(np.mean((a - np.sin(x)) ** 2)), "repeatable_inference": True})
