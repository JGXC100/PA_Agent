"""Transparent Fernet secret custody, credential masking, and redaction helpers.

Secrets persisted on disk carry the ``enc:v1:`` prefix so ``load_settings()``
and ``save_settings()`` remain 100% backward-compatible with existing plaintext
``config/settings.json`` files and PyQt6 desktop workflows.
"""
from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlparse

from cryptography.fernet import Fernet, InvalidToken

from pa_agent.config.paths import SECRET_KEY_PATH
from pa_agent.util.mask_secret import mask_secret

ENCRYPTED_PREFIX = "enc:v1:"

_MASKED_RUN_RE = re.compile(r"(\*{4,}|•{4,}|…)")


class SecretDecryptionError(ValueError):
    """Raised when an ``enc:v1:`` secret cannot be decrypted with the available key."""


def is_encrypted_secret(value: str) -> bool:
    """Return True when *value* carries the versioned Fernet ciphertext prefix."""
    return isinstance(value, str) and value.startswith(ENCRYPTED_PREFIX)


def _read_existing_fernet_key(key_path: Path) -> bytes:
    if not key_path.is_file():
        raise SecretDecryptionError(f"Secret key file not found: {key_path}")
    try:
        raw = key_path.read_text(encoding="utf-8").strip().encode("ascii")
        Fernet(raw)
    except Exception as exc:
        raise SecretDecryptionError(f"Secret key file is invalid or unreadable: {key_path}") from exc
    return raw


def load_or_create_fernet_key(key_path: Path = SECRET_KEY_PATH) -> bytes:
    """Load a Fernet key from *key_path*, creating one with ``0600`` perms if missing."""
    if key_path.is_file():
        existing = key_path.read_text(encoding="utf-8").strip()
        if existing:
            raw = existing.encode("ascii")
            Fernet(raw)
            return raw

    key_path.parent.mkdir(parents=True, exist_ok=True)
    generated = Fernet.generate_key()
    key_text = generated.decode("ascii") + "\n"

    if os.name == "posix":
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(key_text)
        finally:
            with contextlib.suppress(OSError):
                os.chmod(key_path, 0o600)
    else:
        key_path.write_text(key_text, encoding="utf-8")

    return generated


def encrypt_secret(plaintext: str, *, key_path: Path = SECRET_KEY_PATH) -> str:
    """Encrypt *plaintext* with Fernet and return an ``enc:v1:`` string.

    Empty strings return ``""``. Already-encrypted values are returned unchanged.
    """
    if not plaintext:
        return ""
    if is_encrypted_secret(plaintext):
        return plaintext
    key = load_or_create_fernet_key(key_path)
    token = Fernet(key).encrypt(plaintext.encode("utf-8")).decode("ascii")
    return f"{ENCRYPTED_PREFIX}{token}"


def decrypt_secret(value: str, *, key_path: Path = SECRET_KEY_PATH) -> str:
    """Decrypt an ``enc:v1:`` value; return empty or legacy plaintext values unchanged.

    Never creates *key_path* on disk when reading plaintext or missing keys.
    """
    if not value or not is_encrypted_secret(value):
        return value
    token = value[len(ENCRYPTED_PREFIX) :].strip()
    if not token:
        raise SecretDecryptionError("Encrypted secret payload is empty.")
    key = _read_existing_fernet_key(key_path)
    try:
        return Fernet(key).decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeDecodeError, ValueError) as exc:
        raise SecretDecryptionError("Failed to decrypt secret with configured key.") from exc


def mask_credential_display(value: str, *, is_url: bool = False) -> str:
    """Format a secret for API responses without ever leaking plaintext."""
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    if is_url and cleaned.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else parsed.scheme
        suffix = cleaned[-4:] if len(cleaned) > 8 else ""
        return f"{origin}/****{suffix}"
    if len(cleaned) <= 4:
        return "****"
    if cleaned.startswith("sk-") and len(cleaned) >= 10:
        return f"sk-****{cleaned[-4:]}"
    return f"****{cleaned[-4:]}"


def is_masked_placeholder(
    candidate: str,
    *,
    existing_secret: str = "",
    existing_masked: str = "",
) -> bool:
    """Return True when *candidate* is blank or a masked display placeholder."""
    cleaned = (candidate or "").strip()
    if not cleaned:
        return True
    if existing_masked and cleaned == existing_masked.strip():
        return True
    if existing_secret:
        if len(existing_secret) >= 4 and cleaned == mask_secret(existing_secret):
            return True
        if cleaned == mask_credential_display(existing_secret):
            return True
        if cleaned == mask_credential_display(existing_secret, is_url=True):
            return True
    if cleaned in {"****", "••••", "..."}:
        return True
    if set(cleaned) <= {"*", "•"}:
        return True
    return bool(_MASKED_RUN_RE.search(cleaned))


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Mask every non-empty secret substring found inside *text*."""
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
