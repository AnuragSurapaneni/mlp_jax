# mlp-jax

Small JAX neural networks with a familiar training interface and explicit advanced control. Applications include fixed-mesh CFD represented by POD coefficients, structured-grid CNNs, mesh GNNs, and case-agnostic Navier–Stokes PINN templates.

## Installation and supported environment

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

The runtime dependencies are pinned to the tested compatibility stack: JAX/jaxlib 0.4.38, Flax 0.10.4, Optax 0.2.5, and Orbax 0.11.5. Local verification uses Python 3.13.12 on x86_64 macOS CPU. This is not a claim of current-release JAX support; newer backends require adapter verification. GPU support and performance have not been validated. The backend evaluation records primary-source research and limitations.

## Train and predict

```python
import numpy as np
from mlp_jax import Adam, MLP, MSE, Trainer

x = np.linspace(-1, 1, 41, dtype=np.float32)[:, None]
y = np.sin(2*x)
trainer = Trainer(MLP(1, [16, 16], 1, activation="tanh"),
                  optimizer=Adam(lr=0.02), loss=MSE(), seed=42)
trainer.fit(x, y, epochs=150, batch_size=16, shuffle=True,
            validation_data=(x, y))  # use separate validation cases in research
prediction = trainer.predict(x)
```

Feature arrays have shape `(samples, features)`. Targets must match prediction shape. Available layers are `Linear`, `Tanh`, `ReLU`, `Sigmoid`, `SiLU`, `Sequential`, `Dropout`, and `LayerNorm`. Named initialisers include `lecun_normal`, `glorot_uniform`, `ones`, and `zeros`; a custom callable is accepted for training but needs a registered custom layer with JSON configuration for export.

## Explicit control

`model.init(seed, example_input, dtype)` returns parameter and non-parameter state dictionaries. `model.apply(params, state, inputs, training=False, rng=None)` returns outputs and next state. Inputs and outputs remain JAX arrays. Initialise a model before explicit application so its NNX graph is available. Parameters use stable slash-separated paths, such as `0/kernel`.

`named_parameters` inspects values; `replace_parameters` returns a new parameter tree after validating paths, shapes, and dtypes. Assign the returned tree through `trainer.state._replace(params=...)` when deliberately replacing trained parameters. Optimiser moments are retained unless explicitly reset.

Pass `frozen=["0/*"]` or `groups={"2/kernel": Adam(0.0001)}` to a trainer. Selectors use shell-style patterns; overlapping rules and unknown selectors are errors. The default optimiser covers unmatched parameters unless `default_group=False`. Frozen values receive zero updates, including weight decay. Change rules with `reconfigure_optimizer(...)`, which explicitly resets optimiser state.

Set `dtype="float64"` only after enabling `jax.config.update("jax_enable_x64", True)` before creating arrays or models. Float32 is the default. Precision configuration is process-global; changing it during a run is unsupported. Seeds control initialisation, random streams, and array shuffling; cross-platform bitwise identity is not guaranteed.

## Batches and custom research

A restartable `factory(epoch)` returns `Batch(inputs, targets, auxiliary)` objects. Targets can be absent when a custom step/loss supports that. Auxiliary data must be a JAX-compatible PyTree; keep structure and non-batch shapes stable to avoid recompilation. Factories own reproducible external ordering and restart from the supplied epoch. One-shot iterators are rejected.

POD transforms can be replaced using `input_transform` and `target_transform`. Register their classes with `register_component`; they implement `get_config`, `fit`, `transform`, `inverse`, `get_state`, `state_template(features, dtype)`, and `restore(state)`. Configuration is JSON; fitted state is a numerical PyTree. Custom transforms must preserve feature dimensions and validate fitted state on restoration.

Custom losses have signature `(prediction, target, auxiliary) -> scalar`. Complete custom steps have signature `(TrainingState, Batch) -> (TrainingState, scalar_metrics_dict)` and are JIT-compiled. State contains parameters, model state, optimiser state, random key, and step. A custom step owns all its updates and key splitting exactly once; the default step handles these automatically. The trainer validates the returned tree structure, shapes, and dtypes. Metric values must be sample-mean scalars for correct weighted aggregation.

Validation uses inference mode; epoch metrics weight each batch by its number of samples. Callbacks receive `(trainer, metrics)` after each complete epoch; returning `False` stops cleanly. `fit(..., epochs=n)` runs n additional epochs. Histories and epoch counters accumulate.

Implement `Layer.initialise(key, dtype)` and `Layer.forward(params, state, x, training, key)` for custom layers. `get_config()` returns JSON constructor arguments when persistence is needed. Register trusted classes through `register_layer` or `register_component` in every process before loading. Arbitrary Python callables are not serialised.

## Checkpoints and exports

- `trainer.export(new_path)` saves a bare inference network; `load_model(path).predict(x)` returns raw outputs.
- `trainer.save_checkpoint(new_path)` and `load_checkpoint(path)` preserve training state, registered loss/step, optimiser groups, history, epoch, and user-supplied JSON `trainer.provenance`.
- `PODSurrogate.export(new_path)` and `load_surrogate(path)` include scaling, POD mean/basis/weights, input names/units, field names/units, and mesh identity. Their `predict` returns named physical fields directly.
- `ThermochemicalSurrogate.export(new_path)` and `load_thermochemical(path)` additionally retain the state schema, constraints, and explicit closure.

Exports exclude training data and optimiser state. Loading requires this package and the exact recorded dependency versions. Artifacts use JSON and numerical storage, not pickle, and reject existing destination paths. Restore custom registrations first and enable the recorded precision before loading.

Continuation is guaranteed at completed epoch boundaries under the same runtime, dataset, batch size, shuffle policy, and custom factory behaviour. External datasets are not embedded or reconstructed; record their identity in provenance and supply them again. Mid-epoch recovery is unsupported. An early exception inside an epoch is not a valid continuation boundary.

## CFD and physical interpretation

`PODSurrogate.fit` accepts only training conditions/fields, with optional separate validation data. Fields use `(cases, mesh_points, fields)` with C-order flattening. POD uses an optional positive diagonal inner product specified per flattened field entry; coefficients are weighted projections of mean-centred physical fields. Scalers and the POD basis fit only training cases. `simulation_split` keeps all snapshots from a simulation together.

Evaluation reports relative weighted L2 field and truncation errors, relative coefficient L2 error, and a training-mean baseline. Test cases must be excluded from preprocessing, hyperparameter selection, and early stopping. Named input mappings accept one vector per input, or use sample-by-feature arrays. A fixed reference mesh and its ordering must be preserved.

`input_derivative` differentiates scalar named outputs pointwise with respect to a selected input, with orders 1 or 2. Supply a pure deterministic prediction function; state updates and dropout do not belong inside this target. Gradients can propagate through these derivatives to parameters. Cross-sample derivatives are excluded. Discrete POD reconstruction does not by itself define spatial derivatives: use a differentiable coordinate representation for spatial PINN residuals.

The synthetic thermochemical example uses ideal-gas mixing and constant species heat capacities. Molecular weights are kg/kmol, pressure Pa, temperature K, and mass fractions kg/kg; derived density is kg/m3, cp J/(kg K), and sensible enthalpy J/kg relative to a declared reference temperature. It models no reaction kinetics. Pressure is explicitly supplied or predicted. Temperature positivity and species projection are optional enforced transforms; invalid closure inputs fail. Species projection clips negatives and normalises, with a uniform fallback if every clipped fraction is zero. Elemental conservation is measured only when a mass-fraction matrix and targets are supplied; it is not automatically enforced. Nonlinear constraints alter the linear POD reconstruction.

Real CFD validation, real-fuel closures, and scientific accuracy claims require a separate dataset, provenance/licence, physical schema, simulation-level split, and agreed error/runtime tolerances.

## Examples and development

```bash
python examples/nonlinear_regression.py
python examples/custom_training.py
python examples/regularised_mlp.py
python examples/synthetic_pod.py
python examples/physical_derivatives.py
python examples/thermochemical_state.py
python -m pytest
python -m mypy
python -m ruff check src tests examples
python -m ruff format --check src tests examples
python -m build
```

The optional backend comparison additionally requires Equinox, as documented in the backend evaluation. It is not a runtime dependency.

Local issue tickets and their dependencies live in `.scratch/jax-nn-library/`. The primary public test boundary is train → predict → export/load, supplemented by numerical tests for derivatives, parameter control, and continuation.

## Navier–Stokes, CNNs and mesh GNNs

See [the case-agnostic templates](docs/navier-stokes.md) for incompressible and
compressible 2D/3D steady/unsteady PINNs, structured-grid CNNs, mesh GNNs,
normalization, boundary constraints, examples and validation limits.

## VTK data and ONNX deployment

Optional shared VTK adapters support fixed-mesh VTU/PVTU/PVD training data, explicit
point/cell fields, and ID/line/box sampling. POD pipelines export complete physical
inference to ONNX, including parameter-driven prediction or sparse-observation
reconstruction. A standalone C++/VTK consumer writes results for ParaView.
See [VTK/ONNX usage and validation](docs/vtk-onnx.md) and run
`python examples/vtk_pod_onnx.py /tmp/vtk-demo` after installing `.[vtk,onnx]`.
