# Contributing

Thanks for helping with flatrl. Bug fixes, tests, and documentation improvements are welcome. For a new task or algorithm, open an issue first so the scope stays one file per concern.

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setup

Use a project virtual environment. Do not install into the system Python.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python rl.py smoke
pytest -q
ruff check .
```

Optional: `pip install pre-commit && pre-commit install` to run ruff before each commit.

Full install notes, including GPU tasks, are in the [README](README.md). Agents should also read [AGENTS.md](AGENTS.md).

## Workflow

1. Fork the repository and create a branch from `main`.
2. Keep the change in the existing layout: one `task_<name>.py` or `algo_<name>.py`, no new managers or config registries.
3. Run `python rl.py smoke`, `pytest -q`, and `ruff check .`.
4. If you change a default, include a ledger comparison against `python rl.py eval --expert` and a CHANGELOG note.
5. Open a pull request against `main` and fill in the pull request template.

## Commit identity

Commits that land on `main` from the repository owner must use the owner email. Outside contributors may use their own name and email. The commit-identity check enforces the owner email on pushes to `main` and on pull requests opened by the owner; it does not reject outside contributor pull requests for using a different email.

## Third-party notes

See [docs/third_party.md](docs/third_party.md).

## License

By contributing, you agree that your contributions are licensed under Apache-2.0.
