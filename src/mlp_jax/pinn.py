"""Composable PINN templates: coordinate models, constraints, sampling and updates."""

from dataclasses import asdict, dataclass
import jax
import jax.numpy as jnp
import numpy as np
import optax
from .models import Layer
from .navier_stokes import CompressibleNS, equations_from_config


class CoordinateField(Layer):
    """Normalize coordinates and restore primitive units inside the AD graph.

    Selected positive outputs use offset + scale*softplus(raw). Offsets must be
    nonnegative for those fields. Outputs are in the equations' unit system.
    This wrapper is pointwise; the wrapped model must not mix samples.
    """

    def __init__(
        self, model, input_offset, input_scale, output_offset, output_scale, positive_fields=()
    ):
        if isinstance(model, dict):
            from .persistence import build_layer

            model = build_layer(model)
        self.model = model
        self.input_offset, self.input_scale = tuple(input_offset), tuple(input_scale)
        self.output_offset, self.output_scale = tuple(output_offset), tuple(output_scale)
        self.positive_fields = tuple(positive_fields)
        for offset, scale in (
            (self.input_offset, self.input_scale),
            (self.output_offset, self.output_scale),
        ):
            if (
                not len(scale)
                or len(offset) != len(scale)
                or not np.isfinite([offset, scale]).all()
                or np.any(np.asarray(scale) <= 0)
            ):
                raise ValueError("Normalization needs matching finite offsets and positive scales")
        if any(
            i < 0 or i >= len(self.output_scale) or self.output_offset[i] < 0
            for i in self.positive_fields
        ):
            raise ValueError("Positive field indices require nonnegative output offsets")

    def initialise(self, key, dtype):
        return self.model.initialise(key, dtype)

    def forward(self, params, state, x, training, key):
        if x.shape[-1] != len(self.input_scale):
            raise ValueError("Coordinate count does not match normalization")
        raw, state = self.model.apply(
            params,
            state,
            (x - jnp.asarray(self.input_offset)) / jnp.asarray(self.input_scale),
            training,
            key,
        )
        if raw.shape[-1] != len(self.output_scale):
            raise ValueError("Field count does not match normalization")
        for index in self.positive_fields:
            raw = raw.at[..., index].set(jax.nn.softplus(raw[..., index]) + 1e-8)
        return raw * jnp.asarray(self.output_scale) + jnp.asarray(self.output_offset), state

    def get_config(self):
        from .persistence import layer_config

        return {
            "model": layer_config(self.model),
            "input_offset": self.input_offset,
            "input_scale": self.input_scale,
            "output_offset": self.output_offset,
            "output_scale": self.output_scale,
            "positive_fields": self.positive_fields,
        }


def field_from_model(model, params, state):
    """Bind explicit model state to a single-point, deterministic primitive field."""
    return lambda point: model.apply(params, state, point[None, :])[0][0]


@dataclass(frozen=True)
class Constraint:
    """Static specification; sampled arrays live in Batch.auxiliary['constraints'].

    Each named entry contains points and targets (N, number_of_components).
    normal constraints also need outward unit normals (N, spatial_dimension).
    periodic constraints need paired_points of the same shape as points.
    Use value constraints for initial conditions and a pressure reference too.
    """

    name: str
    components: tuple[str, ...]
    kind: str = "value"

    def __post_init__(self):
        object.__setattr__(self, "components", tuple(self.components))
        if not self.name or "/" in self.name or not self.components:
            raise ValueError("Constraints need a name without '/' and at least one component")
        if len(set(self.components)) != len(self.components):
            raise ValueError("Constraint components must be unique")
        if self.kind not in ("value", "normal", "periodic"):
            raise ValueError("Constraint kind must be value, normal or periodic")


def constraint_values(field, spec, data, equations):
    points = jnp.asarray(data["points"])
    if points.ndim != 2 or not len(points) or points.shape[1] < len(equations.coordinates):
        raise ValueError("Constraint points must be nonempty coordinate rows")
    indices = jnp.asarray([equations.fields.index(name) for name in spec.components])
    if spec.kind == "normal":
        normals = jnp.asarray(data["normals"])
        if normals.shape != (len(points), equations.dim):
            raise ValueError("Normals must have one spatial vector per constraint point")
        jac = jax.vmap(jax.jacfwd(field))(points)[:, indices, : equations.dim]
        prediction = jnp.einsum("nfd,nd->nf", jac, normals)
    else:
        prediction = jax.vmap(field)(points)[:, indices]
        if spec.kind == "periodic":
            paired = jnp.asarray(data["paired_points"])
            if paired.shape != points.shape:
                raise ValueError("Periodic point arrays must have matching shapes")
            prediction = prediction - jax.vmap(field)(paired)[:, indices]
    target = jnp.asarray(data["targets"])
    if target.shape != prediction.shape:
        raise ValueError("Constraint targets must match selected field shape")
    return prediction - target


class PINNStep:
    """Trainer-bound, checkpointable PINN update using the trainer's optimizer.

    Batch.inputs are physical/nondimensional collocation coordinates, including
    trailing operating conditions. Batch.targets optionally supervise those
    same points. Auxiliary holds constraints and optional source (N, equations).
    Fixed weights address pde/<equation>, data/<field>, constraint/<name>/<field>.
    Omitted weights default to one. Residuals use inference-mode pointwise models.
    """

    def __init__(self, equations, constraints=(), weights=None):
        self.equations = (
            equations_from_config(equations) if isinstance(equations, dict) else equations
        )
        self.constraints = tuple(Constraint(**x) if isinstance(x, dict) else x for x in constraints)
        if len({x.name for x in self.constraints}) != len(self.constraints):
            raise ValueError("Constraint names must be unique")
        for spec in self.constraints:
            if not set(spec.components) <= set(self.equations.fields):
                raise ValueError("Unknown constraint field")
        self.weights = dict(weights or {})
        valid = {f"pde/{x}" for x in self.equations.equations}
        valid |= {f"data/{x}" for x in self.equations.fields}
        valid |= {f"constraint/{c.name}/{x}" for c in self.constraints for x in c.components}
        if set(self.weights) - valid:
            raise ValueError("Unknown loss weight name")
        if any(not np.isfinite(x) or x < 0 for x in self.weights.values()):
            raise ValueError("Loss weights must be finite and nonnegative")

    def loss_terms(self, field, batch):
        eq = self.equations
        auxiliary = {} if batch.auxiliary is None else batch.auxiliary
        residuals = eq.residuals(field, batch.inputs)
        values = jnp.stack([residuals[name] for name in eq.equations], axis=-1)
        if "source" in auxiliary:
            source = jnp.asarray(auxiliary["source"])
            if source.shape != values.shape:
                raise ValueError("Source shape must match residuals")
            values = values - source
        terms = {f"pde/{name}": jnp.mean(values[:, i] ** 2) for i, name in enumerate(eq.equations)}
        prediction = jax.vmap(field)(batch.inputs)
        if batch.targets is not None:
            if batch.targets.shape != prediction.shape:
                raise ValueError("Supervision must match primitive fields at collocation points")
            terms.update(
                {
                    f"data/{name}": jnp.mean((prediction[:, i] - batch.targets[:, i]) ** 2)
                    for i, name in enumerate(eq.fields)
                }
            )
        for spec in self.constraints:
            difference = constraint_values(field, spec, auxiliary["constraints"][spec.name], eq)
            terms.update(
                {
                    f"constraint/{spec.name}/{name}": jnp.mean(difference[:, i] ** 2)
                    for i, name in enumerate(spec.components)
                }
            )
        return terms, prediction

    def bind(self, trainer):
        """Bind after initialization so grouped/frozen optimizer rules are respected."""

        def step(state, batch):
            def objective(params):
                field = field_from_model(trainer.model, params, state.model_state)
                terms, prediction = self.loss_terms(field, batch)
                loss = sum(self.weights.get(name, 1.0) * value for name, value in terms.items())
                metrics = dict(terms)
                if isinstance(self.equations, CompressibleNS):
                    metrics["min/rho"] = jnp.min(prediction[:, 0])
                    metrics["min/p"] = jnp.min(prediction[:, -1])
                return loss, metrics

            (loss, metrics), grads = jax.value_and_grad(objective, has_aux=True)(state.params)
            updates, optimizer_state = trainer.tx.update(grads, state.optimizer_state, state.params)
            _, rng = jax.random.split(state.rng)
            return state._replace(
                params=optax.apply_updates(state.params, updates),
                optimizer_state=optimizer_state,
                rng=rng,
                step=state.step + 1,
            ), {**metrics, "loss": loss}

        return step

    def get_config(self):
        return {
            "equations": self.equations.get_config(),
            "constraints": [asdict(x) for x in self.constraints],
            "weights": self.weights,
        }


def sample_box(key, lower, upper, count):
    """Sample coordinates/conditions reproducibly; caller owns the key and resampling policy."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (
        lower.ndim != 1
        or upper.shape != lower.shape
        or not len(lower)
        or count < 1
        or not np.isfinite([lower, upper]).all()
        or np.any(upper <= lower)
    ):
        raise ValueError("Sampling needs finite increasing bounds and positive count")
    return jax.random.uniform(
        key, (count, len(lower)), minval=jnp.asarray(lower), maxval=jnp.asarray(upper)
    )


def sample_boundary(key, lower, upper, count, axis, side):
    """Sample a box face. side=0 selects lower, side=1 upper."""
    if side not in (0, 1) or not 0 <= axis < len(lower):
        raise ValueError("Invalid boundary axis or side")
    points = sample_box(key, lower, upper, count)
    return points.at[:, axis].set((lower if side == 0 else upper)[axis])
