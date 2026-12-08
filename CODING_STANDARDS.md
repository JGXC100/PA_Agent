# Coding Standards

Judgement-call standards enforced during `/code-review`. Mechanical checks (syntax, undefined names, unused imports, formatting) belong in `ruff` / CI, not here.

## Settings & schema migrations

- Keep Pydantic models in `pa_agent/config/settings.py` limited to active fields. Handle deprecated fields strictly in `load_settings()` (pop/migrate on read) so `save_settings()` writes only active keys.
- In migration tests, assert key absence (`"deprecated_key" not in dumped`), rather than checking falsy defaults (`dumped.get("deprecated_key", "") == ""`), which hides fields still present on the model.

## Single source of truth across GUI views

- Keep error classification, user-facing error formatting, and provider/form validation in `pa_agent/ai/` or `pa_agent/config/`. GUI widgets (`MainWindow`, settings dialogs) consume those helpers instead of duplicating `if/elif` switches or validation logic.
- Type closed sets of error or mode identifiers with `Literal` or `Enum` instead of bare `str`.

## Removing features or modes

- When retiring a mode, contract, or integration, sweep the full repo by both symbol names and persisted marker values (for example `trace_source`, `analysis_contract`, legacy JSON keys) across normalizers, GUI panels, and display helpers so special-case bypasses (such as skipping risk or confidence gates) are retired together.

## Test surfaces

- Test through public interfaces (`TwoStageOrchestrator.submit`, `FreeChatSession.send`, `load_settings`, dialog save methods) with injected fakes at external seams, rather than invoking private `_method` helpers or mutating private instance attributes.
