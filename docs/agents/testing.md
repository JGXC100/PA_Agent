# Testing Guide

## Running tests

`pyproject.toml` sets `addopts = "-q -m 'not e2e and not live'"` and `timeout = 30`, so a plain `pytest` run stays tight.

- **macOS / headless Linux**: always set `QT_QPA_PLATFORM=offscreen`:
  ```bash
  QT_QPA_PLATFORM=offscreen uv run pytest -p no:cacheprovider
  ```
- **Opt-in suites**:
  - `pytest -m e2e` — full `MainWindow` smoke tests (requires a real desktop session; hangs under macOS `offscreen` Qt).
  - `pytest -m live` — hits live network/API endpoints (`KKAI_API_KEY` etc.).

## Environment gotchas

- `tvdatafeed`'s upstream GitHub repository was removed, so it is omitted from core dependencies in `pyproject.toml`. TradingView live fetching imports `tvDatafeed` lazily inside `TradingViewSource.connect()`.

## Known pre-existing failures on `main`

CI deselects these 19 pre-existing failures (see `.github/workflows/ci.yml`) so all other tests remain a green guardrail. Remove entries here and in `.github/workflows/ci.yml` as they are fixed:

- `tests/unit/test_json_validator.py`: `test_stage2_raw_sample_repair_then_parse`, `test_strip_fences_includes_repair`
- `tests/unit/test_mt5_clock_skew.py`: `test_mt5_server_time_ms_prefers_time_msc`, `test_mt5_server_time_ms_falls_back_to_time_seconds`
- `tests/unit/test_tradingview_connectivity.py`: all 4 tests
- `tests/property/test_json_validator_categories.py`: 3 tests (`test_no_order_with_non_null_price_is_category_c`, `test_truncated_stage1_*`)
- `tests/property/test_logs_have_no_plaintext_key.py::test_log_file_never_contains_plaintext_key`
- `tests/property/test_next_bar_prediction.py::test_p2_direction_equals_argmax`
- `tests/property/test_snapshot_bijection.py::test_live_frame_forming_bar_is_seq1`
- `tests/property/test_stage2_no_order_invariant.py`: 2 tests
- `tests/integration/test_next_bar_prediction.py`: 2 tests
- `tests/integration/test_two_stage_no_order_with_prices.py::test_no_order_with_non_null_price_fails_stage2`
