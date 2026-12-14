"""CLI argument parsing and server launcher for ``pa-agent-web``."""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

import uvicorn

from pa_agent.web.app import create_app
from pa_agent.web.auth import UnsafeBindConfigError, resolve_auth_config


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
    return parser


def create_app_from_env() -> object:
    """Uvicorn factory entrypoint used when ``--reload`` is enabled."""
    host = os.environ.get("PA_WEB_HOST", "127.0.0.1")
    allow_lan = os.environ.get("PA_WEB_ALLOW_UNAUTHENTICATED_LAN", "") == "1"
    auth_config = resolve_auth_config(
        host=host,
        allow_unauthenticated_lan=allow_lan,
    )
    return create_app(auth_config=auth_config)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        auth_config = resolve_auth_config(
            host=args.host,
            allow_unauthenticated_lan=args.allow_unauthenticated_lan,
        )
    except UnsafeBindConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.reload:
        os.environ["PA_WEB_HOST"] = args.host
        os.environ["PA_WEB_ALLOW_UNAUTHENTICATED_LAN"] = (
            "1" if args.allow_unauthenticated_lan else "0"
        )
        uvicorn.run(
            "pa_agent.web.cli:create_app_from_env",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        app = create_app(auth_config=auth_config)
        uvicorn.run(app, host=args.host, port=args.port)
    return 0
