# Contributing

1. `pip install -e ".[dev]"`
2. `make lint test` must pass before opening a pull request.
3. Any change to a requirement (`src/safenav/specs.py`) must update `docs/requirements.md` and the
   traceability table in `docs/safety_case.md`.
4. Any change to shield behaviour should come with a test in `tests/test_shield.py` and a re-run of
   `make eval falsify`; update the numbers in the README.
