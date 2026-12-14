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


def register_exception_handlers(app: FastAPI) -> None:
    """Attach canonical JSON error handlers to *app*."""

    @app.exception_handler(WebAPIError)
    async def _handle_web_api_error(_request: Request, exc: WebAPIError) -> JSONResponse:
        return error_response(
            exc.status_code,
            exc.code,
            exc.message,
            detail=exc.detail,
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            return JSONResponse(
                status_code=exc.status_code,
                content=exc.detail,
                headers=dict(exc.headers) if exc.headers else None,
            )
        msg = exc.detail if isinstance(exc.detail, str) else "Request failed"
        extra = None if isinstance(exc.detail, str) else exc.detail
        return error_response(
            exc.status_code,
            _http_status_code_name(exc.status_code),
            msg,
            detail=extra,
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_response(
            422,
            "validation_error",
            "Request validation failed",
            detail=exc.errors(),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in PA Agent Web: %s", exc)
        return error_response(
            500,
            "internal_error",
            "Internal server error",
        )
