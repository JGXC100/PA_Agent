"""Secret masking utility (standalone, no dependencies)."""
from __future__ import annotations

from collections.abc import Iterable


def mask_secret(s: str) -> str:
    """Return s with all but the last 4 characters replaced by '*'.

    If len(s) < 4, return s unchanged (including empty string).
    """
    if len(s) < 4:
        return s
    return "*" * (len(s) - 4) + s[-4:]


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Mask every non-empty secret substring found inside *text* (longest-first)."""
    if not text:
        return text
    out = text
    unique = sorted(
        {s.strip() for s in secrets if isinstance(s, str) and s.strip()},
        key=len,
        reverse=True,
    )
    for secret in unique:
        if secret not in out:
            continue
        replacement = mask_secret(secret) if len(secret) > 4 else "****"
        out = out.replace(secret, replacement)
    return out
