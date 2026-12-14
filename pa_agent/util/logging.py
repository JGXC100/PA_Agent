"""Centralised logging configuration for PA Agent.

Public API
----------
configure_logging(api_key: str = "") -> None
update_api_key(new_key: str) -> None
verify_logging_handlers() -> bool
"""
from __future__ import annotations

import logging
import logging.handlers
from collections.abc import Iterable
from pathlib import Path
from typing import List

from pa_agent.config.paths import LOG_FILE_PATH
from pa_agent.util.mask_secret import redact_secrets

# ── Module-level state ────────────────────────────────────────────────────────

_active_formatters: List["MaskingFormatter"] = []
_configured: bool = False
_current_api_key: str = ""
_masked_secrets: tuple[str, ...] = ()

# ── MaskingFormatter ──────────────────────────────────────────────────────────


def _normalize_secrets(secrets: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {s.strip() for s in secrets if isinstance(s, str) and s.strip()},
            key=len,
            reverse=True,
        )
    )


def _is_pytest_capture_handler(handler: logging.Handler) -> bool:
    return type(handler).__module__.startswith("_pytest")


class MaskingFormatter(logging.Formatter):
    """Logging formatter that replaces plaintext credentials with masked forms."""

    def __init__(
        self,
        fmt: str,
        api_key: str = "",
        extra_secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(fmt)
        self._api_key = api_key
        self._extra_secrets: tuple[str, ...] = _normalize_secrets(extra_secrets)

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        message = super().format(record)
        secrets = (
            (self._api_key, *self._extra_secrets)
            if self._api_key
            else self._extra_secrets
        )
        if not secrets:
            return message
        return redact_secrets(message, secrets)

    def set_api_key(self, new_key: str) -> None:
        self._api_key = new_key

    def set_extra_secrets(self, secrets: Iterable[str]) -> None:
        self._extra_secrets = _normalize_secrets(secrets)


class _TvDatafeedRootNoiseFilter(logging.Filter):
    """Drop <WARNING records emitted onto the root logger by tvDatafeed."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name == "root" and record.levelno < logging.WARNING:
            pathname = (getattr(record, "pathname", "") or "").lower()
            if "tvdatafeed" in pathname:
                return False
        return True


# ── Public functions ──────────────────────────────────────────────────────────

_LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"

_THIRD_PARTY_LOGGERS = ("urllib3", "openai", "httpx")

# tvdatafeed opens a websocket every refresh tick and logs at DEBUG — keep quiet.
# Never include "root" here: logging.getLogger("root") IS Python's root logger and
# setting it to WARNING silences all application DEBUG/INFO logs!
_QUIET_LOGGER_NAMES = (
    "urllib3",
    "openai",
    "httpx",
    "tvDatafeed",
    "tvDatafeed.main",
    "websocket",
)


def verify_logging_handlers() -> bool:
    """Return True when the expected rotating file handler is attached to root."""
    expected = str(LOG_FILE_PATH.resolve())
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.handlers.RotatingFileHandler):
            base = getattr(handler, "baseFilename", "")
            if str(Path(base).resolve()) == expected:
                return True
    return False


def configure_logging(
    api_key: str = "",
    *,
    extra_secrets: Iterable[str] | None = None,
) -> None:
    """Configure the root logger with rotating file handler and console handler.

    Both handlers use MaskingFormatter that replaces api_key and any extra secrets
    with masked forms. Third-party loggers (urllib3, openai, httpx) are also attached
    to the same handlers.

    If handlers were removed after a prior configure_logging call, re-attaches them.
    """
    global _configured, _current_api_key, _masked_secrets  # noqa: PLW0603

    if _configured:
        if api_key:
            update_api_key(api_key)
        if extra_secrets is not None:
            update_masked_secrets(extra_secrets)
        if verify_logging_handlers():
            return
        # Handlers missing (e.g. external code cleared root.handlers) — re-install.
        _configured = False

    _current_api_key = api_key
    _masked_secrets = _normalize_secrets(extra_secrets) if extra_secrets is not None else ()

    # Build formatters
    file_formatter = MaskingFormatter(
        _LOG_FORMAT,
        api_key=api_key,
        extra_secrets=_masked_secrets,
    )
    console_formatter = MaskingFormatter(
        _LOG_FORMAT,
        api_key=api_key,
        extra_secrets=_masked_secrets,
    )

    # Track all active formatters so update_api_key can reach them
    _active_formatters.clear()
    _active_formatters.append(file_formatter)
    _active_formatters.append(console_formatter)

    # Rotating file handler
    LOG_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE_PATH,
        maxBytes=5 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    noise_filter = _TvDatafeedRootNoiseFilter()
    file_handler.setFormatter(file_formatter)
    file_handler.addFilter(noise_filter)

    # Console (stream) handler — INFO+ only; file keeps DEBUG for troubleshooting
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(noise_filter)

    handlers: list[logging.Handler] = [file_handler, console_handler]

    # Configure root logger (preserve pytest LogCaptureHandler so caplog keeps working)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    for h in list(root_logger.handlers):
        if _is_pytest_capture_handler(h):
            continue
        root_logger.removeHandler(h)
    for h in handlers:
        root_logger.addHandler(h)

    # Attach the same handlers to third-party loggers
    for name in _THIRD_PARTY_LOGGERS:
        tp_logger = logging.getLogger(name)
        for h in list(tp_logger.handlers):
            tp_logger.removeHandler(h)
        for h in handlers:
            tp_logger.addHandler(h)
        # Prevent double-logging via root propagation
        tp_logger.propagate = False

    _silence_noisy_libraries()

    _configured = True
    logging.getLogger("pa_agent.diagnostics").info(
        "configure_logging: handlers attached (log_file=%s)", LOG_FILE_PATH
    )


def _silence_noisy_libraries() -> None:
    """Turn down chatty third-party DEBUG loggers (tvdatafeed websocket spam)."""
    for name in _QUIET_LOGGER_NAMES:
        logging.getLogger(name).setLevel(logging.WARNING)


def update_api_key(new_key: str) -> None:
    """Update the masking key in all active MaskingFormatter instances."""
    global _current_api_key  # noqa: PLW0603
    _current_api_key = new_key
    for formatter in _active_formatters:
        formatter.set_api_key(new_key)


def update_masked_secrets(secrets: Iterable[str]) -> None:
    """Update additional secret strings redacted by all active MaskingFormatter instances."""
    global _masked_secrets  # noqa: PLW0603
    _masked_secrets = _normalize_secrets(secrets)
    for formatter in _active_formatters:
        formatter.set_extra_secrets(_masked_secrets)


def get_masked_secrets() -> tuple[str, ...]:
    """Return all currently tracked secret strings (API key + extra secrets)."""
    if _current_api_key:
        return _normalize_secrets((_current_api_key, *_masked_secrets))
    return _masked_secrets
