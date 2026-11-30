"""Stable slash-separated parameter paths and validated updates."""

from fnmatch import fnmatchcase
import jax.numpy as jnp
import numpy as np
import optax


def named_parameters(params, prefix=""):
    result = {}
    for name, value in params.items():
        path = f"{prefix}/{name}" if prefix else str(name)
        if isinstance(value, dict):
            result.update(named_parameters(value, path))
        else:
            result[path] = value
    return result


def replace_parameters(params, replacements):
    original = named_parameters(params)
    for name, value in replacements.items():
        if name not in original:
            raise ValueError(f"Unknown parameter: {name}")
        if np.shape(value) != original[name].shape:
            raise ValueError(f"Replacement shape mismatch for {name}")
        if np.asarray(value).dtype != original[name].dtype:
            raise ValueError(f"Replacement dtype mismatch for {name}")

    def rebuild(tree, prefix=""):
        return {
            name: rebuild(value, f"{prefix}{name}/")
            if isinstance(value, dict)
            else jnp.asarray(replacements.get(f"{prefix}{name}", value))
            for name, value in tree.items()
        }

    return rebuild(params)


def grouped_optimizer(params, default, frozen, groups, use_default=True):
    names = named_parameters(params)
    for pattern in [*frozen, *groups]:
        if not any(fnmatchcase(name, pattern) for name in names):
            raise ValueError(f"Unknown parameter selector: {pattern}")
    labels = {}
    transforms = {"default": default.build(), "frozen": optax.set_to_zero()}
    for i, (pattern, optimizer) in enumerate(groups.items()):
        transforms[f"group{i}"] = optimizer.build()
    for name in names:
        matching = [f"group{i}" for i, pattern in enumerate(groups) if fnmatchcase(name, pattern)]
        freezes = any(fnmatchcase(name, pattern) for pattern in frozen)
        if len(matching) > 1 or (matching and freezes):
            raise ValueError(f"Overlapping parameter rules for {name}")
        if not freezes and not matching and not use_default:
            raise ValueError(f"Unmatched parameter: {name}")
        labels[name] = "frozen" if freezes else matching[0] if matching else "default"

    def label(tree, prefix=""):
        return {
            name: label(value, f"{prefix}{name}/")
            if isinstance(value, dict)
            else labels[f"{prefix}{name}"]
            for name, value in tree.items()
        }

    return optax.partition(transforms, label(params))
