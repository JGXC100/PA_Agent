"""Module entrypoint for ``python -m pa_agent.web`` and ``pa-agent-web``."""
from __future__ import annotations

from pa_agent.web.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
