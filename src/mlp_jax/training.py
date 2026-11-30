"""Training orchestration over explicit, transformation-friendly state."""

from typing import Any, NamedTuple
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import optax
import numpy as np
from .models import precision
from .graphs import Graph, input_array, sample_count, validate_graph
from .parameters import grouped_optimizer


@dataclass(frozen=True)
class Adam:
    lr: float = 1e-3
    weight_decay: float = 0.0

    def __post_init__(self):
        if (
            not np.isfinite([self.lr, self.weight_decay]).all()
            or self.lr < 0
            or self.weight_decay < 0
        ):
            raise ValueError("Learning rate and weight decay must be finite and nonnegative")

    def build(self):
        return optax.adamw(self.lr, weight_decay=self.weight_decay)


class MSE:
    def __call__(self, prediction, target, auxiliary=None):
        if target is None:
            raise ValueError("MSE requires targets")
        if prediction.shape != target.shape:
            raise ValueError(
                f"Target shape {target.shape} must match prediction {prediction.shape}"
            )
        return jnp.mean((prediction - target) ** 2)


class Batch(NamedTuple):
    inputs: Any
    targets: Any = None
    auxiliary: Any = None


class TrainingState(NamedTuple):
    params: Any
    model_state: Any
    optimizer_state: Any
    rng: Any
    step: Any


class Trainer:
    def __init__(
        self,
        model,
        optimizer=None,
        loss=None,
        seed=0,
        dtype="float32",
        frozen=(),
        groups=None,
        default_group=True,
        train_step=None,
    ):
        self.train_step = train_step
        self.model = model
        self.optimizer = optimizer or Adam()
        self.loss = loss or MSE()
        self.seed, self.dtype = seed, precision(dtype)
        self.state: TrainingState | None = None
        self.frozen, self.groups, self.default_group = (
            tuple(frozen),
            dict(groups or {}),
            default_group,
        )
        self.tx = self.optimizer.build()
        self.provenance: dict[str, Any] = {}
        self.epoch = 0
        self.history = []

    def initialize(self, example_input):
        self.input_shape = (
            None if isinstance(example_input, Graph) else (1, *jnp.shape(example_input)[1:])
        )
        self.input_example = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
            input_array(example_input, self.dtype),
        )
        params, state = self.model.init(self.seed, example_input, str(self.dtype))
        self.tx = grouped_optimizer(
            params, self.optimizer, self.frozen, self.groups, self.default_group
        )
        self._optimizer_signature = self.optimizer_signature()
        self.state = TrainingState(
            params, state, self.tx.init(params), jax.random.PRNGKey(self.seed + 1), jnp.array(0)
        )

    def optimizer_signature(self):
        return repr((self.optimizer, self.frozen, self.groups, self.default_group))

    def validate_optimizer(self):
        if self.state is not None and self.optimizer_signature() != self._optimizer_signature:
            raise ValueError("Use reconfigure_optimizer to change optimiser rules and reset state")

    def make_step(self):
        if self.train_step is not None:
            return jax.jit(
                self.train_step.bind(self) if hasattr(self.train_step, "bind") else self.train_step
            )

        def step(state, batch):
            key, next_key = jax.random.split(state.rng)

            def objective(params):
                prediction, model_state = self.model.apply(
                    params, state.model_state, batch.inputs, True, key
                )
                return self.loss(prediction, batch.targets, batch.auxiliary), model_state

            (value, model_state), grads = jax.value_and_grad(objective, has_aux=True)(state.params)
            updates, optimizer_state = self.tx.update(grads, state.optimizer_state, state.params)
            return TrainingState(
                optax.apply_updates(state.params, updates),
                model_state,
                optimizer_state,
                next_key,
                state.step + 1,
            ), {"loss": value}

        return jax.jit(step)

    def _batch(self, batch):
        if not isinstance(batch, Batch):
            raise ValueError("Iterators must return Batch objects")
        x = input_array(batch.inputs, self.dtype)
        y = None if batch.targets is None else jnp.asarray(batch.targets, self.dtype)
        if isinstance(x, Graph):
            validate_graph(x)
        elif x.ndim < 2 or len(x) == 0:
            raise ValueError("Inputs require nonempty sample dimensions")
        if y is not None and (y.ndim < 1 or sample_count(x) != len(y)):
            raise ValueError("Inputs and targets require matching nonempty sample dimensions")
        return Batch(x, y, batch.auxiliary)

    def fit(
        self,
        x,
        y=None,
        epochs=100,
        validation_data=None,
        batch_size=None,
        shuffle=False,
        callbacks=(),
    ):
        self.validate_optimizer()
        if epochs < 0 or (batch_size is not None and batch_size < 1):
            raise ValueError("epochs must be nonnegative and batch_size positive")
        if y is None and not callable(x):
            raise ValueError("Provide arrays with targets or a restartable factory(epoch) of Batch")
        arrays = None if callable(x) else self._batch(Batch(x, y))
        if arrays is not None and isinstance(arrays.inputs, Graph) and (batch_size or shuffle):
            raise ValueError("Batch/shuffle whole graphs with a restartable Batch factory")
        compiled = None
        compiled_signature = None
        for _ in range(epochs):
            if arrays is None:
                batches = x(self.epoch)
            elif isinstance(arrays.inputs, Graph):
                batches = [arrays]
            else:
                count = len(arrays.inputs)
                order = np.arange(count)
                if shuffle:
                    np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch])).shuffle(
                        order
                    )
                size = batch_size or count
                batches = (
                    Batch(arrays.inputs[order[i : i + size]], arrays.targets[order[i : i + size]])
                    for i in range(0, count, size)
                )
            totals: dict[str, float] = {}
            samples = 0
            for item in batches:
                batch = self._batch(item)
                if self.state is None:
                    self.initialize(batch.inputs)
                self.validate_optimizer()
                if compiled is None or compiled_signature != self._optimizer_signature:
                    compiled = self.make_step()
                    compiled_signature = self._optimizer_signature
                candidate, metrics = compiled(self.state, batch)
                if not isinstance(candidate, TrainingState) or not isinstance(metrics, dict):
                    raise ValueError("A step must return TrainingState and a metrics dictionary")
                if jax.tree.structure(candidate) != jax.tree.structure(self.state) or any(
                    a.shape != b.shape or a.dtype != b.dtype
                    for a, b in zip(
                        jax.tree.leaves(candidate), jax.tree.leaves(self.state), strict=True
                    )
                ):
                    raise ValueError("Custom step changed state structure, shape, or dtype")
                n = sample_count(batch.inputs)
                for name, value in metrics.items():
                    if jnp.ndim(value) != 0:
                        raise ValueError("Step metrics must be scalar")
                    if name.startswith("min/"):
                        totals[name] = float(np.minimum(totals.get(name, np.inf), float(value)))
                    else:
                        totals[name] = totals.get(name, 0.0) + float(value) * n
                self.state = candidate
                samples += n
            if samples == 0:
                raise ValueError("Batch factory returned an empty epoch")
            record = {
                name: value if name.startswith("min/") else value / samples
                for name, value in totals.items()
            }
            if validation_data is not None:
                validation = self._batch(Batch(*validation_data))
                record["val_loss"] = float(
                    self.loss(
                        self.predict(validation.inputs), validation.targets, validation.auxiliary
                    )
                )
            self.epoch += 1
            self.history.append(record)
            results = [callback(self, dict(record)) for callback in callbacks]
            if any(result is False for result in results):
                break
        return self.history

    def reconfigure_optimizer(self, optimizer=None, frozen=(), groups=None, default_group=True):
        """Explicitly reset optimiser state when changing parameter groups."""
        self.optimizer = optimizer or self.optimizer
        self.frozen, self.groups, self.default_group = (
            tuple(frozen),
            dict(groups or {}),
            default_group,
        )
        if self.state is not None:
            self.tx = grouped_optimizer(
                self.state.params, self.optimizer, self.frozen, self.groups, self.default_group
            )
            self.state = self.state._replace(optimizer_state=self.tx.init(self.state.params))
            self._optimizer_signature = self.optimizer_signature()

    def save_checkpoint(self, path):
        from .persistence import save_checkpoint

        save_checkpoint(self, path)

    def export(self, path):
        from .persistence import export_model

        export_model(self, path)

    def predict(self, x):
        if self.state is None:
            raise ValueError("Initialise or fit the model before prediction")
        if isinstance(x, Graph):
            validate_graph(x)
        result, _ = self.model.apply(
            self.state.params, self.state.model_state, input_array(x, self.dtype)
        )
        return result
