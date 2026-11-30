"""Case-agnostic PINN wiring, exercised with an analytic forced shear field.

python examples/navier_stokes_pinn.py --compressible --dim 3 --unsteady
The manufactured source is deliberate: this example validates a training
pipeline, not CFD accuracy or an unforced physical flow.
"""

import argparse
from dataclasses import asdict
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from mlp_jax import (
    Adam,
    Batch,
    CompressibleNS,
    Constraint,
    CoordinateField,
    IncompressibleNS,
    MLP,
    PINNStep,
    ReferenceScales,
    Trainer,
    load_model,
    sample_boundary,
    sample_box,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compressible", action="store_true")
    parser.add_argument("--dim", type=int, choices=[2, 3], default=2)
    parser.add_argument("--unsteady", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--resample", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    eq = (
        CompressibleNS(
            dim=args.dim, unsteady=args.unsteady, gas_constant=1, viscosity=0.01, conductivity=0.01
        )
        if args.compressible
        else IncompressibleNS(dim=args.dim, unsteady=args.unsteady, viscosity=0.01)
    )
    # A trailing operating condition controls the shear rate. AD differentiates
    # space/time only; parameter/condition dependence is retained for training.
    lower = [-1.0] * args.dim + ([0.0] if args.unsteady else []) + [0.2]
    upper = [1.0] * args.dim + ([1.0] if args.unsteady else []) + [0.8]
    n_inputs, n_fields = len(lower), len(eq.fields)

    def exact(point):
        velocity = point[-1] * point[1] + (point[args.dim] if args.unsteady else 0.0)
        return jnp.concatenate(
            [
                jnp.ones(1) if args.compressible else jnp.zeros(0),
                velocity[None],
                jnp.zeros(args.dim - 1),
                jnp.ones(1),
            ]
        )

    def source(point):
        momentum = jnp.zeros(args.dim).at[0].set(float(args.unsteady))
        if not args.compressible:
            return jnp.concatenate([jnp.zeros(1), momentum])
        u = point[-1] * point[1] + (point[args.dim] if args.unsteady else 0.0)
        energy = (u if args.unsteady else 0.0) - eq.viscosity * point[-1] ** 2
        return jnp.concatenate([jnp.zeros(1), momentum, energy[None]])

    specs = [
        Constraint(f"face_{axis}_{side}", eq.fields) for axis in range(args.dim) for side in (0, 1)
    ]
    if args.unsteady:
        specs.append(Constraint("initial", eq.fields))
    model = CoordinateField(
        MLP(n_inputs, [8, 8], n_fields, activation="tanh"),
        [0.0] * n_inputs,
        [1.0] * n_inputs,
        [0.0] * n_fields,
        [1.0] * n_fields,
        positive_fields=(0, n_fields - 1) if args.compressible else (),
    )
    trainer = Trainer(
        model,
        Adam(0.01),
        seed=7,
        train_step=PINNStep(eq, specs, {f"data/{x}": 5.0 for x in eq.fields}),
    )
    trainer.provenance = {
        "coordinates": list(eq.coordinates),
        "conditions": ["shear_rate"],
        "fields": list(eq.fields),
        "units": "nondimensional",
        "reference_scales": asdict(ReferenceScales()),
        "physics": eq.get_config(),
        "example": "manufactured forced shear; no CFD accuracy claim",
    }

    def batches(epoch):
        key = jax.random.fold_in(jax.random.PRNGKey(42), epoch if args.resample else 0)
        keys = jax.random.split(key, len(specs) + 1)
        points = sample_box(keys[0], lower, upper, 16)
        constraints = {}
        for i, spec in enumerate(specs):
            axis, side = (
                (args.dim, 0)
                if spec.name == "initial"
                else tuple(map(int, spec.name.split("_")[1:]))
            )
            boundary = sample_boundary(keys[i + 1], lower, upper, 4, axis, side)
            constraints[spec.name] = {"points": boundary, "targets": jax.vmap(exact)(boundary)}
        return [
            Batch(
                points,
                jax.vmap(exact)(points),
                {"source": jax.vmap(source)(points), "constraints": constraints},
            )
        ]

    trainer.fit(batches, epochs=args.epochs)
    print(
        {
            "equations": type(eq).__name__,
            "dimension": args.dim,
            "unsteady": args.unsteady,
            "initial_loss": trainer.history[0]["loss"],
            "final_metrics": trainer.history[-1],
        }
    )
    if args.export is not None:
        trainer.export(args.export)
        restored = load_model(args.export)
        probe = batches(0)[0].inputs
        np.testing.assert_allclose(
            restored.predict(probe), trainer.predict(probe), atol=1e-6, rtol=1e-6
        )
        print({"export": str(args.export), "prediction_round_trip": "passed"})


if __name__ == "__main__":
    main()
