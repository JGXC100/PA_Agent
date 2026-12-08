"""Tests that call errors (including 429 rate limits) are logged truthfully.

Both console and file outputs must emit the real error message and log level
without suppression or neutral rewriting, while still masking the API key.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

import pa_agent.util.logging as logging_module
from pa_agent.util.mask_secret import mask_secret


def _cleanup_logging() -> None:
    def _detach(logger: logging.Logger) -> None:
        for handler in list(logger.handlers):
            try:
                handler.flush()
            except ValueError:
                pass
            try:
                handler.close()
            except ValueError:
                pass
            logger.removeHandler(handler)

    _detach(logging.getLogger())
    for name in ("urllib3", "openai", "httpx"):
        _detach(logging.getLogger(name))
    logging_module._configured = False  # noqa: SLF001


@pytest.fixture
def configured_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """Run configure_logging() wired to an isolated temp log file and captured stderr."""
    log_file = tmp_path / "pa_agent.log"
    monkeypatch.setattr(logging_module, "LOG_FILE_PATH", log_file)
    _cleanup_logging()

    def _setup(api_key: str = "") -> Path:
        _cleanup_logging()
        logging_module.configure_logging(api_key=api_key)
        capsys.readouterr()  # discard configure_logging startup info line
        return log_file

    yield _setup
    _cleanup_logging()


def _flush_all() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


@pytest.mark.parametrize(
    "logger_name,level,message,expected_tokens",
    [
        (
            "pa_agent.ai.llm_client",
            logging.ERROR,
            "LLMClient stream error after 805 ms: Error code: 429 - "
            "{'error': {'message': 'tpm exhausted', 'type': 'quota_exceeded_error', 'code': '8'}}",
            ("ERROR", "429", "tpm exhausted", "quota_exceeded_error"),
        ),
        (
            "pa_agent.orchestrator.two_stage",
            logging.ERROR,
            "DeepSeek 限流重试 0 次仍失败，放弃本轮: Error code: 429 - "
            "{'error': {'message': 'inference exceeds tpm/rpm limit', "
            "'type': 'rate_limit_error', 'code': 'insufficient_quota'}}",
            ("ERROR", "429", "rate_limit_error", "insufficient_quota", "放弃本轮"),
        ),
        (
            "pa_agent.orchestrator.free_chat",
            logging.ERROR,
            "free-chat primary provider failed: HTTP 429 Too Many Requests",
            ("ERROR", "free-chat primary provider failed", "429"),
        ),
        (
            "pa_agent.orchestrator.two_stage",
            logging.WARNING,
            "Upstream rate limit warning (429): please retry manually",
            ("WARNING", "429", "rate limit"),
        ),
    ],
)
def test_rate_limit_and_call_errors_emitted_truthfully_to_console_and_file(
    configured_logging,
    capsys: pytest.CaptureFixture[str],
    logger_name: str,
    level: int,
    message: str,
    expected_tokens: tuple[str, ...],
) -> None:
    """429 and call errors reach both console and file logs verbatim without rewriting."""
    log_file = configured_logging(api_key="")

    logging.getLogger(logger_name).log(level, "%s", message)
    _flush_all()

    console_out = capsys.readouterr().err
    file_out = log_file.read_text(encoding="utf-8")

    for output_name, output in (("console", console_out), ("file", file_out)):
        assert message in output, f"{output_name} did not contain original message: {output!r}"
        for token in expected_tokens:
            assert token in output, f"{output_name} missing {token!r}: {output!r}"
        assert "正在进行分析，请稍等。" not in output


def test_call_errors_mask_api_key_in_both_console_and_file(
    configured_logging,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Truthful error logging still masks plaintext API keys, including after update_api_key."""
    initial_key = "sk-secret-initial-1234567890"
    rotated_key = "sk-secret-rotated-9876543210"
    log_file = configured_logging(api_key=initial_key)

    logger = logging.getLogger("pa_agent.ai.llm_client")
    logger.error("HTTP 429 rate limit for key=%s", initial_key)
    logging_module.update_api_key(rotated_key)
    logger.error("HTTP 502 bad gateway for key=%s", rotated_key)
    _flush_all()

    console_out = capsys.readouterr().err
    file_out = log_file.read_text(encoding="utf-8")

    for output in (console_out, file_out):
        assert "HTTP 429 rate limit" in output
        assert "HTTP 502 bad gateway" in output
        assert initial_key not in output
        assert rotated_key not in output
        assert mask_secret(initial_key) in output
        assert mask_secret(rotated_key) in output
