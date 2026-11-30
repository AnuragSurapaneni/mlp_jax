import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mlp_jax import Adam, Graph, MeshGNN, Trainer, UNet2D, batch_graphs, load_checkpoint, load_model
from mlp_jax.graphs import validate_graph


def graph():
    return Graph(
        jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        jnp.array([0, 1, 0, 2]),
        jnp.array([1, 0, 2, 0]),
        jnp.ones((4, 1)),
        jnp.array([[0.5]]),
        jnp.zeros(3, dtype=jnp.int32),
    )


def test_graph_batch_offsets_and_disconnected_predictions():
    a = graph()
    both = batch_graphs([a, a])
    np.testing.assert_array_equal(both.senders[4:], a.senders + 3)
    np.testing.assert_array_equal(both.node_graph, [0, 0, 0, 1, 1, 1])
    model = MeshGNN(2, 1, 1, 2, width=4, steps=2)
    params, state = model.init(7, a)
    prediction = jax.jit(lambda x: model.apply(params, state, x)[0])(both)
    expected = model.apply(params, state, a)[0]
    np.testing.assert_allclose(prediction[:3], expected, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(prediction[3:], expected, atol=1e-6, rtol=1e-6)
    # Globals and edge geometry must actually influence the model.
    changed = model.apply(params, state, a._replace(globals=a.globals + 2, edges=a.edges * 2))[0]
    assert not np.allclose(changed, expected)


def test_graph_node_permutation_equivariance():
    a = graph()
    perm = jnp.array([2, 0, 1])
    inverse = jnp.argsort(perm)
    b = a._replace(
        nodes=a.nodes[perm],
        node_graph=a.node_graph[perm],
        senders=inverse[a.senders],
        receivers=inverse[a.receivers],
    )
    model = MeshGNN(2, 1, 1, 2, width=4, steps=1)
    params, state = model.init(3, a)
    np.testing.assert_allclose(
        model.apply(params, state, b)[0],
        model.apply(params, state, a)[0][perm],
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("kind", ["cnn", "gnn"])
def test_spatial_training_export_and_checkpoint_round_trip(kind, tmp_path):
    if kind == "cnn":
        model = UNet2D(2, 1, width=3)
        x = jax.random.normal(jax.random.PRNGKey(4), (2, 5, 7, 2))
        y = x[..., :1] * 0.2
    else:
        model = MeshGNN(2, 1, 1, 1, width=4, steps=1)
        x = graph()
        y = x.nodes[:, :1] * 0.2
    trainer = Trainer(model, optimizer=Adam(0.02), seed=7)
    trainer.initialize(x)
    before = np.mean((trainer.predict(x) - y) ** 2)
    trainer.fit(x, y, epochs=35)
    after = np.mean((trainer.predict(x) - y) ** 2)
    assert after < before * 0.2
    trainer.provenance = {"fields": ["u"], "units": "nondimensional"}
    trainer.export(tmp_path / "network")
    loaded = load_model(tmp_path / "network")
    assert loaded.provenance == trainer.provenance
    np.testing.assert_allclose(loaded.predict(x), trainer.predict(x), atol=1e-6, rtol=1e-6)
    trainer.save_checkpoint(tmp_path / "checkpoint")
    resumed = load_checkpoint(tmp_path / "checkpoint")
    trainer.fit(x, y, epochs=1)
    resumed.fit(x, y, epochs=1)
    np.testing.assert_allclose(resumed.predict(x), trainer.predict(x), atol=1e-6, rtol=1e-6)


def test_graph_validation_and_unsafe_node_slicing():
    a = graph()
    with pytest.raises(ValueError, match="integers"):
        validate_graph(a._replace(senders=a.senders.astype(float)))
    with pytest.raises(ValueError, match="bounds"):
        validate_graph(a._replace(receivers=a.receivers + 5))
    with pytest.raises(ValueError, match="different graphs"):
        validate_graph(a._replace(globals=jnp.ones((2, 1)), node_graph=jnp.array([0, 1, 0])))
    with pytest.raises(ValueError, match="whole graphs"):
        Trainer(MeshGNN(2, 1, 1, 1)).fit(a, jnp.ones((3, 1)), batch_size=2)
