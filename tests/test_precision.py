import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_precision_modes_in_isolated_processes(dtype):
    script = """
import sys
import jax
jax.config.update('jax_enable_x64', sys.argv[1] == 'float64')
import numpy as np
from mlp_jax import Trainer, MLP, named_parameters
trainer = Trainer(MLP(1, [3], 1), dtype=sys.argv[1], seed=19)
trainer.fit([[0.], [1.]], [[0.], [1.]], epochs=2)
assert str(trainer.predict([[0.]]).dtype) == sys.argv[1]
assert all(str(p.dtype) == sys.argv[1] for p in named_parameters(trainer.state.params).values())
assert 'cantera' not in sys.modules
"""
    env = dict(os.environ, PYTHONPATH=str(Path("src").resolve()))
    subprocess.run(
        [sys.executable, "-c", script, dtype], env=env, check=True, capture_output=True, text=True
    )
