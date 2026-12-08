# Testing Guide

## Running tests

`pyproject.toml` sets `addopts = "-q -m 'not e2e and not live'"` and `timeout = 30`, so a plain `pytest` run stays tight.

- **CI-parity baseline suite (recommended locally, in git worktrees, and in CI)**:
  ```bash
  ./scripts/ci_test.sh
  ```
  `scripts/ci_test.sh` sets `QT_QPA_PLATFORM=offscreen`, automatically locates the main repository's `.venv` via `git rev-parse --git-common-dir` (so git worktrees never recreate `.venv`), and applies `tests/baseline_deselects.txt` when invoked with no extra arguments.
- **Targeted tests (also reusing the shared `.venv` in worktrees)**:
  ```bash
  ./scripts/ci_test.sh tests/unit/test_architecture_guardrails.py
  ```
- **Opt-in suites**:
  - `./scripts/ci_test.sh -m e2e` — full `MainWindow` smoke tests (requires a real desktop session; hangs under macOS `offscreen` Qt).
  - `./scripts/ci_test.sh -m live` — hits live network/API endpoints (`KKAI_API_KEY` etc.).

## Environment gotchas

- `tvdatafeed`'s upstream GitHub repository was removed, so it is omitted from core dependencies in `pyproject.toml`. TradingView live fetching imports `tvDatafeed` lazily inside `TradingViewSource.connect()`.

## Known pre-existing failures on `main`

Tracked in a single source of truth at `tests/baseline_deselects.txt` (consumed by both `scripts/ci_test.sh` and `.github/workflows/ci.yml`, and checked for stale file paths by `tests/unit/test_architecture_guardrails.py`). Remove entries from `tests/baseline_deselects.txt` as their underlying bugs are fixed.
