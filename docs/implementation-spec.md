# JAX neural-network library specification

Status: proposed design for review; implementation is not authorised by this document. Package name `mlp_jax` and signatures below are provisional. Read [the backend evaluation](backend-evaluation.md) for the foundation recommendation and its verification limits.

## Purpose and scope

Build a general neural-network library for Python researchers who understand neural networks and combustion but want routine JAX mechanics managed for them. Prioritise familiar composition and training over PyTorch or TensorFlow compatibility. Provide an explicit advanced API without requiring it for ordinary work.

The first scientific workflow predicts steady, fixed-reference-mesh CFD fields from fixed-length operating-condition vectors through POD coefficients. Fuel surrogate formulation, reactor-network applications, transient dynamics, variable geometries, distributed training, and external-runtime deployment are later work.

## Public workflow

Illustrative API, not executable documentation yet:

```python
from mlp_jax import MLP, Trainer, Adam, MSE

model = MLP(in_features=5, hidden_sizes=[128, 128], out_features=20,
            activation="tanh")
trainer = Trainer(model, optimizer=Adam(lr=1e-3), loss=MSE(), seed=42,
                  dtype="float32")
trainer.fit(x_train, coefficients_train,
            validation_data=(x_validation, coefficients_validation), epochs=100)
coefficients = trainer.predict(x_test)
```

Provide arrays for small datasets and a batch-iterator protocol for larger ones. A batch contains inputs, optional targets, and auxiliary numerical data; coordinate, boundary, and graph fields can be added without changing the trainer. Iterators must document epoch restart behaviour and stable batch structure. Validate shapes before compilation and explain shape-triggered recompilation in advanced documentation.

`predict()` uses inference mode: dropout is disabled and model state is not updated. Training randomness is explicit internally; users provide a seed for routine work. Log losses and validation metrics, allow callbacks, and define reduction weights so uneven final batches do not bias epoch metrics.

## Model, layer, and parameter contracts

Start with `Linear`, standard activations including smooth `tanh`, `Sequential`, `MLP`, dropout, layer normalisation, and documented initialisers. Layers implement one public protocol for initialisation and application. Standard layers demonstrate the same protocol available to custom layers.

The advanced interface separates trainable parameters, non-parameter model state, and random keys. Conceptually:

```python
params, state = model.init(seed=42, example_input=x)
y, next_state = model.apply(params, state, x, training=False, rng=None)
```

The implementation may adapt the backend representation, but must publish the exact contracts before freezing this API. Architecture descriptions are separate from parameter values. Compiled numerical computation must not depend on hidden Python mutation.

Expose stable named parameter paths, inspection, shape/dtype-validated replacement, custom initialisation, layer freezing, and optimiser groups. Frozen parameters receive no optimiser updates, including weight decay. Reject overlapping or unmatched parameter-group rules unless an explicit default group handles them.

## Training and differentiation

Offer a custom loss and a complete custom step. A step accepts explicit training state and batch data, returns new state and named scalar metrics, and remains usable with JAX transformations. Training state contains parameters, model state, optimiser state, random state, and progress. Specify ownership of random splitting and state updates to prevent double updates.

Provide documented access to JAX arrays and transformations. Derivative helpers operate on physical outputs with respect to named numerical inputs, support second derivatives and differentiation through residual losses, and state pointwise versus batch semantics. Verify chain rules through scaling and POD reconstruction. A coordinate-independent POD coefficient model does not automatically define a spatially differentiable field: spatial PINN derivatives require a differentiable coordinate representation, added in a separate example.

Support single-device `float32` and `float64`. Configure JAX precision before array/model initialisation and record effective dtypes; test precision modes in separate processes. Reproducibility means controlled seeds and documented numerical tolerances, not guaranteed bitwise equivalence across devices or versions.

## CFD/POD pipeline and physical outputs

Keep general components independent of CFD solvers, mesh formats, and chemistry dependencies. Optional application modules own data adapters, units, named species ordering, POD, and constraints.

The first pipeline maps conditions to coefficients, inverse-scales coefficients, then reconstructs fields using the stored mean and basis. Fit all scaling and the POD basis exclusively on training simulations. Specify flattening order, mesh identity, field names, units, coefficient convention, and any volume-weighted inner product. Fit target scaling after projecting training snapshots.

Return named fields or a schema-backed result. Declare which thermochemical quantities are supplied and which are predicted. Species ordering is fixed by schema. Derived quantities require an explicit closure/property model and dependency; predicting temperature and mass fractions alone does not establish a complete thermodynamic state for every application.

Configure positivity, species normalisation, conservation losses, and validation separately. Document enforced versus measured constraints. Nonlinear physical output transforms can change the POD reconstruction and must be evaluated explicitly. The first demonstration may use a generic synthetic scalar field; a thermochemical example must declare a valid state schema and closure.

## Persistence and inference

Provide two artifacts:

- **Training checkpoint:** architecture/configuration, parameters, model state, optimiser and random state, progress, precision, preprocessing references, and provenance. Exact continuation requires the same software/device assumptions and recoverable batch/shuffle position. Guarantee epoch-boundary continuation first; claim mid-epoch continuation only for resumable iterators.
- **Inference bundle:** architecture/configuration, parameters, inference state, fitted scaling, POD mean/basis, mesh/field/species schema, required property assets, and format/dependency versions. Exclude training data and optimiser state.

A loaded inference bundle accepts its declared physical inputs and returns named physical outputs without the caller manually reconstructing fields. Distinguish this pipeline from a bare network export, which returns its declared raw outputs. Runtime initially requires this package and compatible Python/JAX dependencies.

Use versioned metadata plus numerical storage and a registered architecture factory. Loading custom layers requires their registered implementation; arbitrary Python objects and executable-code deserialisation are outside the supported interchange contract. Validate compatibility and array shapes on load and report missing registrations clearly.

## Proposed module boundaries

```text
src/mlp_jax/
  layers/          # protocol, standard layers, initialisation
  models/          # composition and architecture configuration
  training/        # trainer, state, losses, optimisers, batches, callbacks
  parameters/      # paths, selection, replacement, freezing
  transforms/      # fitted numerical preprocessing
  derivatives/     # advanced physical-output differentiation
  persistence/     # checkpoints, inference bundles, schema versions
  applications/cfd/  # optional POD, field schemas and adapters
examples/          # synthetic POD, custom layer/step, derivative verification
scripts/           # backend comparison and development utilities
tests/             # numerical and integration verification
```

## Verification and scientific acceptance

Test numerical gradients against analytic results; shapes and state transitions; dropout train/evaluation behaviour; frozen/grouped parameters; custom layers/steps; preprocessing inversion; POD reconstruction; checkpoint continuation; and export/load prediction agreement.

Use simulation-level train/validation/test splits and keep test data out of model selection. Report coefficient error, reconstructed-field error, and POD truncation error on the same held-out fields with stated norms/weights. For thermochemical examples, report constraint violations and per-species errors. Include a simple training-mean baseline.

Synthetic data proves integration, not scientific accuracy. A real-data milestone requires a selected dataset, provenance/licence, physical schema, split, and agreed error/runtime targets before training. Those application-specific values remain deliberately unset until a representative dataset exists.

## Subsequent architectures

CNNs first accept structured-grid fields with explicit channel/layout and boundary conventions. Mesh interpolation belongs to an adapter. GNNs accept node/edge/global features and explicit connectivity; graph batching, geometry features, and boundary encoding must be specified before implementation. PINNs use differentiable models and physics-loss interfaces rather than a separate layer family.
