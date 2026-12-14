"""Uniform JSON error envelope and FastAPI exception handlers for PA Agent Web."""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from pa_agent.security.secrets import redact_secrets
from pa_agent.util.mask_secret import mask_secret

logger = logging.getLogger(__name__)


class WebAPIError(Exception):
    """Structured API error rendered into the uniform JSON error envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        detail: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.detail = detail
        self.headers = headers


def error_payload(code: str, message: str, detail: Any = None) -> dict[str, Any]:
    """Build the canonical ``{"error": {"code", "message", "detail"}}`` payload."""
    return {
        "error": {
            "code": code,
            "message": message,
            "detail": detail,
        }
    }


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    detail: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Create a JSONResponse carrying the canonical error envelope."""
    return JSONResponse(
        status_code=status_code,
        content=error_payload(code, message, detail),
        headers=headers,
    )


def sanitize_error_text(text: str, *, secrets: Iterable[str] = ()) -> str:
    """Mask any known secret substrings inside error messages before returning/logging."""
    return redact_secrets(text, secrets)


def _http_status_code_name(status_code: int) -> str:
    mapping = {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        405: "method_not_allowed",
        409: "conflict",
        422: "validation_error",
        429: "rate_limited",
        502: "bad_gateway",
        503: "service_unavailable",
    }
    return mapping.get(status_code, f"http_{status_code}")


_SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "secret",
        "app_secret",
        "token",
        "webhook_url",
        "password",
    }
)


def _scrub_sensitive_value(
    value: Any,
    *,
    parent_key: str = "",
    secrets: tuple[str, ...] = (),
) -> Any:
    """Recursively mask sensitive credential fields and secret substrings in error details."""
    if isinstance(value, dict):
        return {
            k: _scrub_sensitive_value(v, parent_key=str(k).lower(), secrets=secrets)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _scrub_sensitive_value(item, parent_key=parent_key, secrets=secrets)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _scrub_sensitive_value(item, parent_key=parent_key, secrets=secrets)
            for item in value
        )
    if parent_key in _SENSITIVE_FIELD_NAMES and isinstance(value, str) and value:
        return mask_secret(value) if len(value) > 4 else "****"
    if isinstance(value, str) and secrets:
        return sanitize_error_text(value, secrets=secrets)
    return value


def _sanitize_validation_errors(
    errors: Any, *, secrets: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for err in errors:
        if not isinstance(err, dict):
            continue
        item = dict(err)
        if "msg" in item and isinstance(item["msg"], str):
            item["msg"] = sanitize_error_text(item["msg"], secrets=secrets)
        loc = item.get("loc") or ()
        loc_parts = [str(part).lower() for part in loc]
        if "input" in item:
            if any(part in _SENSITIVE_FIELD_NAMES for part in loc_parts):
                raw_val = item["input"]
                item["input"] = (
                    mask_secret(raw_val)
                    if isinstance(raw_val, str) and len(raw_val) > 4
                    else "****"
                )
            else:
                item["input"] = _scrub_sensitive_value(item["input"], secrets=secrets)
        sanitized.append(item)
    return sanitized


def collect_app_secrets(app: Any) -> tuple[str, ...]:
    """Return all currently configured secrets for *app* (settings + PA_WEB_PASSWORD)."""
    state = getattr(app, "state", None)
    if state is None:
        return ()

    collected: list[str] = []

    svc = getattr(state, "settings_service", None)
    if svc is not None and hasattr(svc, "active_secrets"):
        try:
            svc_secrets = svc.active_secrets()
            if isinstance(svc_secrets, (tuple, list)):
                collected.extend(s for s in svc_secrets if isinstance(s, str) and s.strip())
        except Exception:
            pass

    seeded = getattr(state, "seeded_secrets", None)
    if isinstance(seeded, (tuple, list)):
        collected.extend(s for s in seeded if isinstance(s, str) and s.strip())

    auth_svc = getattr(state, "auth_service", None)
    auth_cfg = getattr(auth_svc, "config", None) if auth_svc is not None else None
    web_pw = getattr(auth_cfg, "password", "") if auth_cfg is not None else ""
    if isinstance(web_pw, str) and web_pw.strip():
        collected.append(web_pw.strip())

    return tuple(dict.fromkeys(s.strip() for s in collected if s.strip()))


def _active_secrets_for_request(request: Request) -> tuple[str, ...]:
    return collect_app_secrets(request.app)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach canonical JSON error handlers to *app*."""

    @app.exception_handler(WebAPIError)
    async def _handle_web_api_error(request: Request, exc: WebAPIError) -> JSONResponse:
        secrets = _active_secrets_for_request(request)
        safe_msg = sanitize_error_text(exc.message, secrets=secrets)
        safe_detail = _scrub_sensitive_value(exc.detail, secrets=secrets)
        return error_response(
            exc.status_code,
            exc.code,
            safe_msg,
            detail=safe_detail,
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        secrets = _active_secrets_for_request(request)
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            return JSONResponse(
                status_code=exc.status_code,
                content=_scrub_sensitive_value(exc.detail, secrets=secrets),
                headers=dict(exc.headers) if exc.headers else None,
            )
        raw_msg = exc.detail if isinstance(exc.detail, str) else "Request failed"
        msg = sanitize_error_text(raw_msg, secrets=secrets)
        extra = (
            None
            if isinstance(exc.detail, str)
            else _scrub_sensitive_value(exc.detail, secrets=secrets)
        )
        return error_response(
            exc.status_code,
            _http_status_code_name(exc.status_code),
            msg,
            detail=extra,
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        secrets = _active_secrets_for_request(request)
        return error_response(
            422,
            "validation_error",
            "Request validation failed",
            detail=_sanitize_validation_errors(exc.errors(), secrets=secrets),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        secrets = _active_secrets_for_request(request)
        safe_exc = sanitize_error_text(str(exc), secrets=secrets)
        logger.error("Unhandled error in PA Agent Web (%s): %s", type(exc).__name__, safe_exc)
        return error_response(
            500,
            "internal_error",
            "Internal server error",
        )
