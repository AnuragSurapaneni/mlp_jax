# Repository Guidelines

## Current Repository State

The package uses a functional JAX/Flax NNX core with a high-level trainer and optional CFD/POD and thermochemical inference modules. Source lives in `src/mlp_jax/`, public-behaviour tests in `tests/`, and runnable demonstrations in `examples/`.

## Project Structure & Module Organization

When adding the first implementation, keep reusable Python modules in `src/`, automated tests in `tests/`, and runnable demonstrations in `examples/`. Place project documentation in `docs/` when needed. Keep generated outputs and downloaded datasets separate from source files, and document any required assets and how to obtain them.

## Build, Test, and Development Commands

Install with `python -m pip install -e '.[dev]'`. Run `python -m mypy`, `python -m ruff check src tests examples`, and `python -m build` for type, lint, and packaging checks. See `README.md` for pinned compatibility versions.

Use `python -m pytest` to run the test suite. Document any required environment variables, accelerator configuration, or optional dependencies alongside the relevant command.

## Coding Style & Naming Conventions

For new Python code, use four-space indentation, `snake_case` for functions and modules, and `PascalCase` for classes. Prefer small functions with explicit inputs and outputs. Use Ruff for formatting and linting. Keep custom layers and steps compatible with the documented explicit-state interfaces.

## Testing Guidelines

Add tests alongside new behavior under `tests/`, using filenames such as `test_training.py` and descriptive `test_` function names. For numerical code, use fixed random seeds and explicit comparison tolerances. Use pytest; there is no numerical coverage threshold. Test public train/predict/export workflows and focused numerical behaviour.

## Commit & Pull Request Guidelines

Use concise, imperative subjects such as `Add model initialization`. Keep changes focused. Pull requests should explain the behavior added or changed, list validation commands and results, and link relevant issues when available.

## Agent Instructions

Read `/Users/anurag/.codex/RTK.md` before running shell commands and follow its command-prefix requirements.

## Agent skills

### Issue tracker

Issues and specs use local Markdown under `.scratch/<feature>/`.
See `docs/agents/issue-tracker.md`.

### Triage labels

Use the five default triage labels.
See `docs/agents/triage-labels.md`.

### Domain docs

Use a single-context glossary and ADR layout.
See `docs/agents/domain.md`.
