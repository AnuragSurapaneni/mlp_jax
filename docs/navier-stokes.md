# Case-agnostic Navier–Stokes models and PINN templates

The extension supplies explicit-state CNN/GNN models and coordinate-based PINN
building blocks. No geometry, mesh, CFD solver, or boundary-value problem is
hard-coded into the library. The runnable examples use manufactured/synthetic
fields; they establish software behavior, not accuracy on production CFD data.

## Start with a template

```python
from mlp_jax import (
    Adam, Batch, Constraint, CoordinateField, IncompressibleNS,
    MLP, PINNStep, Trainer,
)

physics = IncompressibleNS(dim=2, unsteady=False, density=1., viscosity=0.01)
model = CoordinateField(
    MLP(2, [32, 32], 3, activation="tanh"),
    input_offset=[0., 0.], input_scale=[1., 1.],
    output_offset=[0., 0., 0.], output_scale=[1., 1., 1.],
)
constraints = [Constraint("wall", ("u", "v")), Constraint("pressure_reference", ("p",))]
trainer = Trainer(model, Adam(1e-3), train_step=PINNStep(physics, constraints))
# Supply your case's sampled arrays:
# trainer.fit(lambda epoch: [Batch(collocation_points, observed_fields, {
#     "constraints": {
#         "wall": {"points": wall_points, "targets": wall_velocities},
#         "pressure_reference": {"points": reference_point, "targets": reference_pressure},
#     },
# })], epochs=100)
```

`observed_fields` can be `None`; the supported first workflow combines CFD
supervision and physics. Convergence of physics-only solutions is not established.
The example boundary specification is illustrative, not a complete well-posed case.

For compressible flow replace the equations with
`CompressibleNS(dim=2, unsteady=False, gamma=1.4, gas_constant=287.05,
viscosity=1.8e-5, conductivity=0.025)` and output `(rho, u, v, p)`.
Set `positive_fields=(0, 3)` in `CoordinateField` to enforce positive density and
pressure using softplus. Output scales and nonnegative offsets then set their
physical magnitudes. Inspect `min/rho` and `min/p`; arbitrary field functions do
not get clipped, and require positive rho/p themselves.

## Fields, coordinates and equations

| Configuration | Coordinate prefix | Primitive output order |
| --- | --- | --- |
| Incompressible 2D | x, y | u, v, p |
| Incompressible 3D | x, y, z | u, v, w, p |
| Compressible 2D | x, y | rho, u, v, p |
| Compressible 3D | x, y, z | rho, u, v, w, p |

Unsteady templates append `t` after the spatial coordinates. Any operating
conditions follow this prefix and remain fixed when taking spatial/time derivatives.
Use a smooth deterministic pointwise model (for example a tanh MLP). ReLU's second
derivatives are unsuitable for these viscous strong-form residuals. A CNN/GNN
mixes spatial samples and cannot be substituted into this coordinate derivative API.

`physics.residuals(field, points)` returns named arrays, where `field(point)`
returns one primitive vector. This API works independently of `Trainer`, including
under JIT and gradients with respect to closed-over model parameters.
`field_from_model(model, params, model_state)` adapts a deterministic pointwise Layer.

Incompressible equations are `div(u)` and
`du/dt + (u.grad)u + grad(p)/rho - (mu/rho) laplacian(u)`.
Pressure can use a gauge reference; declare the convention in dataset metadata.
Compressible equations conserve mass, momentum and total energy with
`E=p/(gamma-1)+rho*|u|²/2`, `T=p/(rho*R)`, Stokes stress
`tau=mu*(grad(u)+grad(u).T - (2/3)*div(u)*I)`, and Fourier heat flux
`q=-conductivity*grad(T)`. The energy flux is `(E+p)*u - tau@u + q`.
The 2D template represents planar 3D physics and retains the 2/3 factor.
Pressure is absolute for the ideal-gas relation. Geometry is Cartesian, not
axisymmetric. No turbulence, shocks, reacting gases or variable transport closure
is included.

An optional `source(point)` in `residuals()` subtracts a source vector in equation
order. For training, put precomputed `(N, equation_count)` sources in auxiliary
`source`. Incompressible momentum sources have acceleration units; compressible
momentum sources have force-per-volume units. Manufactured-source tests exercise
the equations without installing a CFD solver.

## Scaling and constraints

Keep dimensional analysis separate from network normalization. `ReferenceScales`
converts coordinates, primitive fields and material constants to a consistent
nondimensional system using length L, velocity U, density rho0 and temperature T0.
Pressure scale is rho0*U² and time scale L/U. Convert all three together:

```python
from mlp_jax import ReferenceScales
scales = ReferenceScales(length=0.1, velocity=10., density=1.2, temperature=300.)
# x_star = scales.coordinates(x, dim=physics.dim, unsteady=physics.unsteady)
# y_star = scales.primitives(y, physics)
physics_star = scales.equations(physics)
```

`CoordinateField` then applies statistical affine normalization inside the AD
graph. Its output restores the same unit system used by the residuals; first and
second derivative chain rules follow automatically. Positive fields use
`output_offset + output_scale*softplus(raw)` instead of affine output scaling.

Constraints are named static specifications; sampled arrays are supplied separately
in `Batch.auxiliary["constraints"][name]`:

| Kind | Required arrays | Compared quantity |
| --- | --- | --- |
| value | points, targets | selected primitive fields |
| normal | points, targets, normals | outward normal spatial derivative |
| periodic | points, targets, paired_points | field difference between paired locations |

Targets always have shape `(N, selected_components)`, even for one component.
Normals have shape `(N, spatial_dimension)` and must be unit normals supplied by
the caller. Normal conditions constrain gradients, not general stresses or fluxes.
Periodic constraints here enforce values; derivative periodicity needs an additional
custom constraint. Use value constraints for initial conditions and pressure gauges.
Initial points must explicitly have the chosen initial time. The caller is
responsible for physically compatible inlet/outlet/thermal conditions and consistent
boundary normals. Box sampling helpers are optional; arbitrary geometry samplers
can supply the same arrays. Mask singular corners explicitly in case adapters.

For exact boundary enforcement, compose a differentiable field transformation,
for example `u(x)=g(x)+distance(x)*network(x)` with distance zero on the boundary.
Use a registered custom `Layer` wrapping the model when that transformation must
survive export. `field_from_model` and standalone residuals accept such models.
The generic penalty template does not infer a boundary distance function.

## Losses, sampling and checkpoints

`PINNStep` binds to the trainer's optimizer, including parameter groups and freezing.
It reports separate `pde/<equation>`, `data/<field>` and
`constraint/<name>/<field>` mean-square terms. `weights` maps these exact names to
finite nonnegative weights; omitted terms have weight one. All terms are in the
equations' declared units. Choose scales/weights deliberately; a small aggregate
loss alone does not demonstrate physical accuracy. Compressible minima are
reported over collocation points and reduced by minimum across an epoch, not as
a global positivity proof. Trainer metrics prefixed `min/` use minimum reduction;
other scalar metrics use sample-weighted means.

Supply restartable epoch factories for collocation batches. `sample_box` and
`sample_boundary` take explicit JAX keys. Use `fold_in(base_key, epoch)` for
reproducible resampling or a fixed key for fixed points. A checkpoint preserves
epoch, optimizer, model state and RNG, while the caller supplies datasets/samplers
again. Adaptive sampling and automatic loss balancing are later extensions.

Built-in spatial models, `CoordinateField` and `PINNStep` are registered for
serialization. Network exports preserve prediction parameters, architecture,
normalization and `trainer.provenance`. Set provenance explicitly to include
coordinate/condition order, field order, units, reference scales, physics, dataset
origin and pressure convention. Checkpoints additionally preserve optimizer rules,
random state and PINN configuration. Custom layers/functions require trusted named
registrations in each loading process; Python closures are not serialized.

## CNNs and mesh GNNs

`Conv2D` and `UNet2D` consume `(batch, height, width, channels)` arrays. UNet2D is a
small one-level U-Net using SiLU, a stride-two encoder, interpolation and a skip
connection. Convolutions use zero SAME padding, which is a numerical padding rule,
not a physical boundary condition. Put coordinates, boundary masks/values and
broadcast operating conditions in input channels. Apply explicit boundary
transformations when exact enforcement is required.

`Graph(nodes, senders, receivers, edges, globals, node_graph)` is a JAX PyTree:

- nodes: `(N, node_features)`, including coordinates and boundary information;
- senders/receivers: integer arrays `(E,)` with directed connectivity;
- edges: `(E, edge_features)`, such as displacement and distance;
- globals: `(G, condition_features)` for G graphs;
- node_graph: integer `(N,)` membership indices.

`MeshGNN` encodes nodes and graph conditions, performs residual message passing
with mean incoming aggregation, then decodes node fields. Include both directions
for bidirectional mesh edges. `batch_graphs` offsets connectivity and graph indices
for disconnected batches. Use a restartable batch factory to shuffle/batch whole
graphs; array-style node slicing is rejected. Mean metrics weight by node count.
Different graph sizes can trigger JIT recompilation; padding/bucketing is not yet
provided. Exported graph input metadata stores shapes, not the training mesh;
callers supply the inference graph.

For supervised CFD data, split entire simulations before fitting preprocessing.
Use matched cases across CNN/GNN evaluations, record interpolation/masking errors,
and compare against a mean-field or other declared baseline. The small matched
example uses the same Cartesian nodes, so interpolation error is zero. The initial
acceptance examples are 2D and single-device; 3D residual correctness does not
establish 3D training cost or accuracy. Distributed training is not included.

## Run and validate

Use the pinned environment in README; CPU is sufficient. No downloaded assets are
required for these examples:

```bash
python examples/navier_stokes_pinn.py
python examples/navier_stokes_pinn.py --compressible
python examples/navier_stokes_pinn.py --dim 3 --unsteady --resample
python examples/navier_stokes_pinn.py --compressible --dim 3 --unsteady
python examples/spatial_surrogates.py
python -m pytest
python -m mypy
python -m ruff check src tests examples
python -m build
```

Use `--export <new-directory>` on the PINN example to check a saved-model prediction
round trip. The analytic tests cover continuity, advection, pressure, viscosity,
energy transport, heat conduction, planar bulk correction, time derivatives,
reference scaling, normalization chain rules, parameter gradients, constraints,
graph permutation equivariance, training and checkpoint continuation. CFD accuracy,
substantial compressibility, mesh convergence and accelerator performance require
separate datasets and measured benchmarks.
