"""Uniform JSON error envelope and FastAPI exception handlers for PA Agent Web."""
from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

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


def sanitize_error_text(text: str, *, secrets: tuple[str, ...] = ()) -> str:
    """Mask any known secret substrings inside error messages before returning/logging."""
    out = text
    for secret in secrets:
        if secret and len(secret) >= 4 and secret in out:
            out = out.replace(secret, mask_secret(secret))
    return out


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


def _scrub_sensitive_value(value: Any, *, parent_key: str = "") -> Any:
    """Recursively mask sensitive credential fields in validation error details."""
    if isinstance(value, dict):
        return {
            k: _scrub_sensitive_value(v, parent_key=str(k).lower())
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_sensitive_value(item, parent_key=parent_key) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_sensitive_value(item, parent_key=parent_key) for item in value)
    if parent_key in _SENSITIVE_FIELD_NAMES and isinstance(value, str) and value:
        return mask_secret(value) if len(value) > 4 else "****"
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
                item["input"] = _scrub_sensitive_value(item["input"])
        sanitized.append(item)
    return sanitized


def _active_secrets_for_request(request: Request) -> tuple[str, ...]:
    svc = getattr(request.app.state, "settings_service", None)
    if svc is not None and hasattr(svc, "active_secrets"):
        try:
            secrets = svc.active_secrets()
            if isinstance(secrets, tuple):
                return secrets
        except Exception:
            return ()
    return ()


def register_exception_handlers(app: FastAPI) -> None:
    """Attach canonical JSON error handlers to *app*."""

    @app.exception_handler(WebAPIError)
    async def _handle_web_api_error(request: Request, exc: WebAPIError) -> JSONResponse:
        secrets = _active_secrets_for_request(request)
        safe_msg = sanitize_error_text(exc.message, secrets=secrets)
        safe_detail = _scrub_sensitive_value(exc.detail)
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
                content=exc.detail,
                headers=dict(exc.headers) if exc.headers else None,
            )
        raw_msg = exc.detail if isinstance(exc.detail, str) else "Request failed"
        msg = sanitize_error_text(raw_msg, secrets=secrets)
        extra = None if isinstance(exc.detail, str) else _scrub_sensitive_value(exc.detail)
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
