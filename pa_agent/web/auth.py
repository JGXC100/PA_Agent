"""Adaptive single-user authentication for PA Agent Web.

Three runtime modes:
1. ``local_open``: loopback bind (``127.0.0.1`` / ``localhost`` / ``::1``) with
   ``PA_WEB_PASSWORD`` unset/empty — open without login.
2. ``password``: non-empty ``PA_WEB_PASSWORD`` — enforces HMAC-SHA256 signed
   ``HttpOnly`` ``SameSite=Lax`` session cookies on all protected ``/api/*``
   routes, constant-time password verification, and per-IP failure rate limiting.
3. ``lan_unauthenticated``: non-loopback bind without ``PA_WEB_PASSWORD`` is
   refused by default (``UnsafeBindConfigError``) unless explicitly overridden
   via ``allow_unauthenticated_lan=True`` (``--allow-unauthenticated-lan``).
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from pa_agent.config.paths import WEB_SECRET_PATH
from pa_agent.web.errors import error_response
from pa_agent.web.schemas import AuthMode

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "pa_web_session"
DEFAULT_SESSION_TTL_S = 7 * 24 * 3600
DEFAULT_MAX_LOGIN_FAILURES = 5
DEFAULT_LOCKOUT_BASE_S = 30
DEFAULT_LOCKOUT_MAX_S = 300

PUBLIC_API_PATHS: frozenset[str] = frozenset(
    {
        "/api/health",
        "/api/auth/status",
        "/api/auth/login",
        "/api/auth/logout",
    }
)


class UnsafeBindConfigError(ValueError):
    """Raised when binding a non-loopback address without authentication enabled."""


def is_loopback_host(host: str) -> bool:
    """Return True when *host* refers strictly to the local loopback interface."""
    normalized = (host or "").strip().lower()
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class AuthConfig:
    """Resolved authentication configuration for a Web server instance."""

    host: str
    mode: AuthMode
    password: str
    session_secret: str
    secret_path: Path = WEB_SECRET_PATH
    session_ttl_s: int = DEFAULT_SESSION_TTL_S
    max_login_failures: int = DEFAULT_MAX_LOGIN_FAILURES
    lockout_base_s: int = DEFAULT_LOCKOUT_BASE_S
    lockout_max_s: int = DEFAULT_LOCKOUT_MAX_S

    @property
    def auth_required(self) -> bool:
        return self.mode == "password"


def resolve_auth_config(
    *,
    host: str = "127.0.0.1",
    password: str | None = None,
    session_secret: str | None = None,
    allow_unauthenticated_lan: bool = False,
    secret_path: Path = WEB_SECRET_PATH,
    session_ttl_s: int = DEFAULT_SESSION_TTL_S,
    max_login_failures: int = DEFAULT_MAX_LOGIN_FAILURES,
    lockout_base_s: int = DEFAULT_LOCKOUT_BASE_S,
    lockout_max_s: int = DEFAULT_LOCKOUT_MAX_S,
) -> AuthConfig:
    """Resolve adaptive auth mode from host, env vars, and explicit overrides."""
    resolved_password = (
        os.environ.get("PA_WEB_PASSWORD", "") if password is None else password
    ).strip()
    resolved_secret = (
        os.environ.get("PA_WEB_SESSION_SECRET", "")
        if session_secret is None
        else session_secret
    ).strip()

    if resolved_password:
        mode: AuthMode = "password"
    elif is_loopback_host(host):
        mode = "local_open"
    elif allow_unauthenticated_lan:
        mode = "lan_unauthenticated"
    else:
        raise UnsafeBindConfigError(
            f"Refusing to bind non-loopback host {host!r} without PA_WEB_PASSWORD. "
            "Set the PA_WEB_PASSWORD environment variable for authenticated access, "
            "or pass --allow-unauthenticated-lan to explicitly expose without auth."
        )

    return AuthConfig(
        host=host,
        mode=mode,
        password=resolved_password,
        session_secret=resolved_secret,
        secret_path=secret_path,
        session_ttl_s=max(60, int(session_ttl_s)),
        max_login_failures=max(1, int(max_login_failures)),
        lockout_base_s=max(1, int(lockout_base_s)),
        lockout_max_s=max(1, int(lockout_max_s)),
    )


def load_or_create_secret(secret_path: Path) -> bytes:
    """Load persisted HMAC signing secret or create one with ``0600`` permissions."""
    if secret_path.is_file():
        existing = secret_path.read_text(encoding="utf-8").strip()
        if existing:
            return existing.encode("utf-8")

    secret_path.parent.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_urlsafe(48)

    if os.name == "posix":
        fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(generated + "\n")
        finally:
            with contextlib.suppress(OSError):
                os.chmod(secret_path, 0o600)
    else:
        secret_path.write_text(generated + "\n", encoding="utf-8")

    return generated.encode("utf-8")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


@dataclass
class _RateLimitState:
    failures: int = 0
    locked_until: float = 0.0


class AuthService:
    """Session signer, password verifier, and login failure rate limiter."""

    def __init__(
        self,
        config: AuthConfig,
        *,
        time_fn: Callable[[], float] = time.time,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._time_fn = time_fn
        self._monotonic_fn = monotonic_fn
        self._signing_key: bytes | None = (
            config.session_secret.encode("utf-8") if config.session_secret else None
        )
        self._lock = threading.Lock()
        self._rate_limits: dict[str, _RateLimitState] = {}

    @property
    def config(self) -> AuthConfig:
        return self._config

    @property
    def auth_required(self) -> bool:
        return self._config.auth_required

    @property
    def mode(self) -> AuthMode:
        return self._config.mode

    def _get_signing_key(self) -> bytes:
        with self._lock:
            if self._signing_key is None:
                self._signing_key = load_or_create_secret(self._config.secret_path)
            return self._signing_key

    def verify_password(self, candidate: str) -> bool:
        """Constant-time password check using ``hmac.compare_digest``."""
        if not self.auth_required:
            return True
        expected = self._config.password.encode("utf-8")
        provided = (candidate or "").encode("utf-8")
        return hmac.compare_digest(provided, expected)

    def check_rate_limit(self, client_key: str) -> int | None:
        """Return remaining lockout seconds if *client_key* is currently blocked."""
        now = self._monotonic_fn()
        with self._lock:
            state = self._rate_limits.get(client_key)
            if state is None or state.locked_until <= now:
                return None
            return max(1, int(state.locked_until - now + 0.999))

    def record_login_failure(self, client_key: str) -> int | None:
        """Increment failure count and return lockout seconds if threshold reached."""
        now = self._monotonic_fn()
        with self._lock:
            state = self._rate_limits.setdefault(client_key, _RateLimitState())
            state.failures += 1
            if state.failures >= self._config.max_login_failures:
                over = state.failures - self._config.max_login_failures
                backoff = min(
                    self._config.lockout_base_s * (2**over),
                    self._config.lockout_max_s,
                )
                state.locked_until = now + backoff
                return int(backoff)
            return None

    def clear_login_failures(self, client_key: str) -> None:
        """Reset rate-limit tracking for *client_key* after a successful login."""
        with self._lock:
            self._rate_limits.pop(client_key, None)

    def issue_session_token(self) -> str:
        """Create an HMAC-SHA256 signed session token bound to an expiration time."""
        now = int(self._time_fn())
        payload = {
            "v": 1,
            "iat": now,
            "exp": now + self._config.session_ttl_s,
            "jti": secrets.token_hex(12),
        }
        payload_b64 = _b64url_encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        sig = hmac.new(
            self._get_signing_key(),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
        return f"{payload_b64}.{_b64url_encode(sig)}"

    def verify_session_token(self, token: str | None) -> bool:
        """Validate token signature and expiration in constant time."""
        if not self.auth_required:
            return True
        if not token or "." not in token:
            return False
        parts = token.split(".")
        if len(parts) != 2:
            return False
        payload_b64, sig_b64 = parts
        try:
            expected_sig = hmac.new(
                self._get_signing_key(),
                payload_b64.encode("ascii"),
                hashlib.sha256,
            ).digest()
            provided_sig = _b64url_decode(sig_b64)
            if not hmac.compare_digest(provided_sig, expected_sig):
                return False
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception:
            return False

        if not isinstance(payload, dict):
            return False
        exp = payload.get("exp")
        if not isinstance(exp, int):
            return False
        return self._time_fn() < float(exp)

    def is_request_authenticated(self, request: Request) -> bool:
        if not self.auth_required:
            return True
        token = request.cookies.get(SESSION_COOKIE_NAME)
        return self.verify_session_token(token)


def request_is_https(request: Request) -> bool:
    """Detect HTTPS directly or via reverse-proxy ``X-Forwarded-Proto``."""
    forwarded = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    if forwarded == "https":
        return True
    return request.url.scheme == "https"


def client_ip_from_request(request: Request) -> str:
    """Extract a stable client identifier for rate limiting."""
    forwarded = request.headers.get("x-forwarded-for", "").split(",", 1)[0].strip()
    if forwarded:
        return forwarded
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class AdaptiveAuthMiddleware(BaseHTTPMiddleware):
    """Gate all protected ``/api/*`` endpoints when password authentication is active."""

    def __init__(self, app: object, *, auth_service: AuthService) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._auth_service = auth_service

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        path = request.url.path
        if (
            self._auth_service.auth_required
            and (path == "/api" or path.startswith("/api/"))
            and path not in PUBLIC_API_PATHS
            and not self._auth_service.is_request_authenticated(request)
        ):
            return error_response(
                401,
                "unauthorized",
                "Authentication required. Please log in first.",
            )
        return await call_next(request)
