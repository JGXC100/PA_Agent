"""CLI argument parsing and server launcher for ``pa-agent-web``."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from pa_agent.config.paths import WEB_DIST_DIR
from pa_agent.web.app import create_app
from pa_agent.web.auth import UnsafeBindConfigError, resolve_auth_config

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pa-agent-web",
        description="Run the PA Agent single-process Web Platform server (Qt-free).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable Uvicorn auto-reload for local development.",
    )
    parser.add_argument(
        "--allow-unauthenticated-lan",
        action="store_true",
        help="Explicitly allow binding a non-loopback host without PA_WEB_PASSWORD.",
    )
    parser.add_argument(
        "--static-dir",
        default=None,
        help="Optional override path to the built frontend static bundle (default: web/dist).",
    )
    return parser


def _resolve_static_dir(raw_static_dir: str | None) -> Path:
    value = raw_static_dir if raw_static_dir is not None else os.environ.get("PA_WEB_STATIC_DIR")
    if value and value.strip():
        return Path(value.strip()).expanduser().resolve()
    return WEB_DIST_DIR


def create_app_from_env() -> object:
    """Uvicorn factory entrypoint used when ``--reload`` is enabled."""
    host = os.environ.get("PA_WEB_HOST", "127.0.0.1")
    allow_lan = os.environ.get("PA_WEB_ALLOW_UNAUTHENTICATED_LAN", "") == "1"
    static_dir = _resolve_static_dir(None)
    auth_config = resolve_auth_config(
        host=host,
        allow_unauthenticated_lan=allow_lan,
    )
    return create_app(auth_config=auth_config, static_dir=static_dir)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not (1 <= args.port <= 65535):
        print(
            f"ERROR: Invalid --port {args.port!r}; expected an integer between 1 and 65535.",
            file=sys.stderr,
        )
        return 2

    try:
        auth_config = resolve_auth_config(
            host=args.host,
            allow_unauthenticated_lan=args.allow_unauthenticated_lan,
        )
    except UnsafeBindConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    static_dir = _resolve_static_dir(args.static_dir)
    if not (static_dir / "index.html").is_file():
        logger.warning(
            "Frontend bundle index.html not found at %s; run 'cd web && npm run build' "
            "for single-process UI hosting.",
            static_dir,
        )

    if args.reload:
        os.environ["PA_WEB_HOST"] = args.host
        os.environ["PA_WEB_ALLOW_UNAUTHENTICATED_LAN"] = (
            "1" if args.allow_unauthenticated_lan else "0"
        )
        os.environ["PA_WEB_STATIC_DIR"] = str(static_dir)
        uvicorn.run(
            "pa_agent.web.cli:create_app_from_env",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        app = create_app(auth_config=auth_config, static_dir=static_dir)
        uvicorn.run(app, host=args.host, port=args.port)
    return 0
