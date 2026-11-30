import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mlp_jax import (
    Adam,
    Batch,
    CompressibleNS,
    Constraint,
    CoordinateField,
    IncompressibleNS,
    Linear,
    MLP,
    PINNStep,
    Trainer,
    load_checkpoint,
    load_model,
    sample_boundary,
    sample_box,
)
from mlp_jax.pinn import constraint_values, field_from_model


def test_coordinate_normalization_is_inside_derivative_graph():
    model = CoordinateField(Linear(2, 3), [1, 2], [2, 4], [3, 4, 5], [6, 8, 10])
    params, state = model.init(0, [[1.0, 2.0]])
    params = {"kernel": jnp.array([[2.0, 0.0, 1.0], [0.0, 3.0, 1.0]]), "bias": jnp.zeros(3)}
    field = field_from_model(model, params, state)
    np.testing.assert_allclose(field(jnp.array([3.0, 6.0])), [15, 28, 25], atol=1e-6)
    np.testing.assert_allclose(
        jax.jacfwd(field)(jnp.array([3.0, 6.0])), [[6, 0], [0, 6], [5, 2.5]], atol=1e-6
    )
    # Parameter gradients must pass through PDE derivatives, not just predictions.
    eq = IncompressibleNS()

    def objective(p):
        return jnp.sum(
            eq.point_residual(field_from_model(model, p, state), jnp.array([3.0, 6.0])) ** 2
        )

    grad = jax.grad(objective)(params)
    assert np.isfinite(grad["kernel"]).all() and np.linalg.norm(grad["kernel"]) > 0


def test_normalized_second_derivatives_and_parameter_gradients():
    # Smooth nonlinear field with input scale 2 and output scale 3.
    model = CoordinateField(MLP(2, [3], 3), [0, 0], [2, 4], [0] * 3, [3, 5, 7])
    params, state = model.init(4, [[0.0, 0.0]])
    point = jnp.array([0.2, 0.3])
    raw = field_from_model(model.model, params, state)
    wrapped = field_from_model(model, params, state)
    hess = jax.jacfwd(jax.jacfwd(raw))(point / jnp.array([2, 4]))
    expected = (
        hess
        * jnp.array([3, 5, 7])[:, None, None]
        / jnp.array([2, 4])[None, :, None]
        / jnp.array([2, 4])[None, None, :]
    )
    np.testing.assert_allclose(
        jax.jacfwd(jax.jacfwd(wrapped))(point), expected, atol=2e-6, rtol=2e-6
    )


def test_value_normal_periodic_and_initial_constraints():
    eq = IncompressibleNS(unsteady=True)

    def field(x):
        return jnp.array([x[0] ** 2 + x[2], x[1], x[0] + x[1]])

    points = jnp.array([[0.2, 0.3, 0.0], [0.4, 0.5, 0.0]])
    spec = Constraint("initial", ("u", "v"))
    data = {"points": points, "targets": jax.vmap(field)(points)[:, :2]}
    np.testing.assert_allclose(constraint_values(field, spec, data, eq), 0, atol=1e-6)
    spec = Constraint("outlet", ("u", "p"), "normal")
    data = {
        "points": points,
        "normals": jnp.array([[1.0, 0.0]] * 2),
        "targets": jnp.stack([2 * points[:, 0], jnp.ones(2)], -1),
    }
    np.testing.assert_allclose(constraint_values(field, spec, data, eq), 0, atol=1e-6)
    spec = Constraint("periodic", ("v",), "periodic")
    data = {"points": points, "paired_points": points.at[:, 0].add(1), "targets": jnp.zeros((2, 1))}
    np.testing.assert_allclose(constraint_values(field, spec, data, eq), 0, atol=1e-6)


@pytest.mark.parametrize("compressible", [False, True])
def test_pinn_training_checkpoint_and_export(compressible, tmp_path):
    eq = CompressibleNS(gas_constant=1, viscosity=0.01) if compressible else IncompressibleNS()
    fields = len(eq.fields)
    positive = (0, fields - 1) if compressible else ()
    model = CoordinateField(
        MLP(2, [4], fields), [0, 0], [1, 1], [0] * fields, [1] * fields, positive
    )
    condition = Constraint("reference", eq.fields)
    step = PINNStep(eq, [condition], {f"data/{name}": 2 for name in eq.fields})
    trainer = Trainer(model, optimizer=Adam(0.02), seed=3, train_step=step)
    points = sample_box(jax.random.PRNGKey(8), [0, 0], [1, 1], 4)
    target = jnp.tile(jnp.array(([1.0] if compressible else []) + [0.2, 0.0, 1.0]), (4, 1))
    auxiliary = {"constraints": {"reference": {"points": points[:1], "targets": target[:1]}}}

    def factory(epoch):
        return [Batch(points, target, auxiliary)]

    trainer.fit(factory, epochs=30)
    assert trainer.history[-1]["loss"] < trainer.history[0]["loss"] * 0.25
    assert all(f"pde/{name}" in trainer.history[-1] for name in eq.equations)
    if compressible:
        assert trainer.history[-1]["min/rho"] > 0 and trainer.history[-1]["min/p"] > 0
    trainer.provenance = {
        "physics": eq.get_config(),
        "coordinates": list(eq.coordinates),
        "fields": list(eq.fields),
        "units": "nondimensional",
    }
    trainer.export(tmp_path / "network")
    exported = load_model(tmp_path / "network")
    assert exported.provenance == trainer.provenance
    np.testing.assert_allclose(
        exported.predict(points), trainer.predict(points), atol=1e-6, rtol=1e-6
    )
    trainer.save_checkpoint(tmp_path / "checkpoint")
    restored = load_checkpoint(tmp_path / "checkpoint")
    trainer.fit(factory, epochs=1)
    restored.fit(factory, epochs=1)
    for a, b in zip(jax.tree.leaves(trainer.state), jax.tree.leaves(restored.state), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-6)


def test_manufactured_source_and_individual_loss_weights():
    eq = IncompressibleNS()

    def field(x):
        return jnp.array([x[0], -x[1], 0.0])

    points = jnp.array([[0.2, 0.3], [0.4, 0.5]])
    # div(u)=0; (u.grad)u=(x,y), independent analytic forcing.
    source = jnp.column_stack([jnp.zeros(2), points])
    terms, _ = PINNStep(eq).loss_terms(field, Batch(points, auxiliary={"source": source}))
    for value in terms.values():
        np.testing.assert_allclose(value, 0, atol=1e-6)
    with pytest.raises(ValueError, match="weight"):
        PINNStep(eq, weights={"pde/typo": 1})


def test_reproducible_sampling_and_boundary_faces():
    key = jax.random.PRNGKey(4)
    np.testing.assert_array_equal(
        sample_box(key, [0, 0], [1, 2], 4), sample_box(key, [0, 0], [1, 2], 4)
    )
    face = sample_boundary(key, [0, 0], [1, 2], 4, axis=1, side=1)
    np.testing.assert_array_equal(face[:, 1], 2)
    with pytest.raises(ValueError):
        sample_box(key, [1], [0], 3)


def test_epoch_positivity_diagnostics_preserve_worst_batch():
    def step(state, batch):
        return state, {"min/rho": jnp.min(batch.inputs), "loss": jnp.mean(batch.inputs)}

    trainer = Trainer(Linear(1, 1), train_step=step)

    def batches(epoch):
        return [Batch(jnp.array([[-1.0]])), Batch(jnp.array([[3.0], [3.0], [3.0]]))]

    record = trainer.fit(batches, epochs=1)[0]
    assert record["min/rho"] == -1
    assert record["loss"] == 2
