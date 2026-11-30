"""Matched synthetic whole-case splits for a CNN and mesh GNN; no CFD solver needed."""

import argparse
import jax.numpy as jnp
import numpy as np
from mlp_jax import Adam, Graph, MeshGNN, Trainer, UNet2D, batch_graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    axis = np.linspace(-1, 1, 5, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    coordinates = np.stack([xx, yy], -1)
    boundary = (np.abs(coordinates).max(-1) == 1).astype(np.float32)
    nodes = np.concatenate([coordinates, boundary[..., None]], -1).reshape(-1, 3)
    pairs = []
    for i in range(5):
        for j in range(5):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < 5 and j + dj < 5:
                    a, b = 5 * i + j, 5 * (i + di) + j + dj
                    pairs.extend([(a, b), (b, a)])
    senders, receivers = np.array(pairs, dtype=np.int32).T
    relative = nodes[receivers, :2] - nodes[senders, :2]
    edge_features = np.concatenate([relative, np.linalg.norm(relative, axis=1, keepdims=True)], -1)

    def cases(conditions):
        images, targets, graphs = [], [], []
        for value in conditions:
            images.append(np.concatenate([nodes.reshape(5, 5, 3), np.full((5, 5, 1), value)], -1))
            targets.append(np.stack([value * yy, np.zeros_like(xx), np.ones_like(xx)], -1))
            graphs.append(
                Graph(
                    jnp.asarray(nodes),
                    jnp.asarray(senders),
                    jnp.asarray(receivers),
                    jnp.asarray(edge_features),
                    jnp.array([[value]]),
                    jnp.zeros(len(nodes), dtype=jnp.int32),
                )
            )
        return (
            jnp.asarray(np.stack(images), jnp.float32),
            jnp.asarray(np.stack(targets)),
            batch_graphs(graphs),
        )

    # Split operating conditions before any fitting. Both models see identical
    # nodes/fields; interpolation error here is exactly zero.
    train_images, train_fields, train_graph = cases([0.2, 0.4, 0.6])
    test_images, test_fields, test_graph = cases([0.3, 0.5])
    baseline = jnp.mean(train_fields, axis=0)
    print(
        {
            "held_out_cases": [0.3, 0.5],
            "interpolation_error": 0.0,
            "mean_case_baseline_rmse": float(jnp.sqrt(jnp.mean((test_fields - baseline) ** 2))),
        }
    )
    for name, model, train_x, test_x, train_y, test_y in (
        ("cnn", UNet2D(4, 3, width=4), train_images, test_images, train_fields, test_fields),
        (
            "gnn",
            MeshGNN(3, 3, 1, 3, width=8, steps=2),
            train_graph,
            test_graph,
            train_fields.reshape(-1, 3),
            test_fields.reshape(-1, 3),
        ),
    ):
        trainer = Trainer(model, Adam(0.01), seed=7)
        trainer.provenance = {
            "fields": ["u", "v", "p"],
            "units": "nondimensional",
            "coordinates": ["x", "y"],
            "conditions": ["shear_rate"],
            "data": "synthetic shear; same physical cases for CNN/GNN",
        }
        trainer.fit(train_x, train_y, epochs=args.epochs)
        error = trainer.predict(test_x) - test_y
        print(
            {
                "model": name,
                "held_out_rmse_by_field": np.asarray(
                    jnp.sqrt(jnp.mean(error.reshape(-1, 3) ** 2, axis=0))
                ).tolist(),
            }
        )


if __name__ == "__main__":
    main()
