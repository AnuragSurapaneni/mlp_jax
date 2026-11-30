# Repository Guidelines

## Current Repository State

This directory currently contains no source code, dependency manifests, tests, or Git metadata. Treat the conventions below as a starting point; update this guide when the project establishes its implementation and tooling.

## Project Structure & Module Organization

When adding the first implementation, keep reusable Python modules in `src/`, automated tests in `tests/`, and runnable demonstrations in `examples/`. Place project documentation in `docs/` when needed. Keep generated outputs and downloaded datasets separate from source files, and document any required assets and how to obtain them.

## Build, Test, and Development Commands

No build, installation, or test commands are configured yet. When choosing dependency management, record exact setup and execution commands in `README.md` and declare dependencies in a project manifest such as `pyproject.toml`.

Once pytest is configured, use `python -m pytest` to run the test suite. Document any required environment variables, accelerator configuration, or optional dependencies alongside the relevant command.

## Coding Style & Naming Conventions

For new Python code, use four-space indentation, `snake_case` for functions and modules, and `PascalCase` for classes. Prefer small functions with explicit inputs and outputs. No formatter or linter is configured; record the selected tools and their commands when introducing them.

## Testing Guidelines

Add tests alongside new behavior under `tests/`, using filenames such as `test_training.py` and descriptive `test_` function names. For numerical code, use fixed random seeds and explicit comparison tolerances. No testing framework or coverage threshold is currently established.

## Commit & Pull Request Guidelines

No Git history exists from which to infer commit conventions. Use concise, imperative subjects such as `Add model initialization`. Keep changes focused. Pull requests should explain the behavior added or changed, list validation commands and results, and link relevant issues when available.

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
