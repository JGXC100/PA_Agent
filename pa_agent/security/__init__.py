"""PA Agent security and transparent Fernet secret custody package."""
from __future__ import annotations

from pa_agent.security.secrets import (
    ENCRYPTED_PREFIX,
    SecretDecryptionError,
    decrypt_secret,
    encrypt_secret,
    is_encrypted_secret,
    is_masked_placeholder,
    load_or_create_fernet_key,
    mask_credential_display,
    redact_secrets,
)

__all__ = [
    "ENCRYPTED_PREFIX",
    "SecretDecryptionError",
    "decrypt_secret",
    "encrypt_secret",
    "is_encrypted_secret",
    "is_masked_placeholder",
    "load_or_create_fernet_key",
    "mask_credential_display",
    "redact_secrets",
]
