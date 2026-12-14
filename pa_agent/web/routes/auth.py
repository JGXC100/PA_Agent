"""Authentication routes (``/api/auth/*``)."""
from __future__ import annotations

from fastapi import APIRouter, Request, Response

from pa_agent.web.auth import (
    SESSION_COOKIE_NAME,
    AuthService,
    client_ip_from_request,
    request_is_https,
)
from pa_agent.web.errors import WebAPIError
from pa_agent.web.schemas import AuthStatusResponse, LoginRequest, LoginResponse

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _get_auth_service(request: Request) -> AuthService:
    svc: AuthService = request.app.state.auth_service
    return svc


@router.get("/status", response_model=AuthStatusResponse)
async def auth_status(request: Request) -> AuthStatusResponse:
    svc = _get_auth_service(request)
    return AuthStatusResponse(
        auth_required=svc.auth_required,
        authenticated=svc.is_request_authenticated(request),
        auth_mode=svc.mode,
    )


@router.post("/login", response_model=LoginResponse)
async def auth_login(
    body: LoginRequest, request: Request, response: Response
) -> LoginResponse:
    svc = _get_auth_service(request)
    if not svc.auth_required:
        return LoginResponse(authenticated=True)

    client_key = client_ip_from_request(
        request,
        trust_proxy_headers=svc.config.trust_proxy_headers,
    )
    retry_after = svc.check_rate_limit(client_key)
    if retry_after is not None:
        raise WebAPIError(
            429,
            "rate_limited",
            f"Too many failed login attempts. Retry after {retry_after}s.",
            detail={"retry_after_seconds": retry_after},
            headers={"Retry-After": str(retry_after)},
        )

    if not svc.verify_password(body.password):
        lockout = svc.record_login_failure(client_key)
        detail = {"retry_after_seconds": lockout} if lockout is not None else None
        raise WebAPIError(
            401,
            "invalid_credentials",
            "Invalid password.",
            detail=detail,
        )

    svc.clear_login_failures(client_key)
    token = svc.issue_session_token()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=svc.config.session_ttl_s,
        httponly=True,
        samesite="lax",
        secure=request_is_https(request),
        path="/",
    )
    return LoginResponse(authenticated=True)


@router.post("/logout", response_model=LoginResponse)
async def auth_logout(request: Request, response: Response) -> LoginResponse:
    svc = _get_auth_service(request)
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=request_is_https(request),
    )
    return LoginResponse(authenticated=not svc.auth_required)
