"""Unit tests for transparent Fernet secret custody and credential masking."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from pa_agent.security import (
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


def test_load_or_create_fernet_key_persists_with_0600_perms(tmp_path: Path) -> None:
    key_path = tmp_path / "nested" / "secret.key"
    key1 = load_or_create_fernet_key(key_path)
    assert key_path.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(key_path.stat().st_mode) == 0o600

    # Second load returns the exact same persisted key.
    key2 = load_or_create_fernet_key(key_path)
    assert key2 == key1


def test_encrypt_and_decrypt_secret_round_trip(tmp_path: Path) -> None:
    key_path = tmp_path / "secret.key"
    plaintext = "sk-deepseek-super-secret-987654"

    ciphertext = encrypt_secret(plaintext, key_path=key_path)
    assert is_encrypted_secret(ciphertext)
    assert ciphertext.startswith(ENCRYPTED_PREFIX)
    assert plaintext not in ciphertext

    # Idempotent: encrypting an already encrypted value does not double-wrap.
    assert encrypt_secret(ciphertext, key_path=key_path) == ciphertext

    # Decryption recovers exact plaintext.
    assert decrypt_secret(ciphertext, key_path=key_path) == plaintext


def test_empty_and_plaintext_values_pass_through_without_creating_key(tmp_path: Path) -> None:
    key_path = tmp_path / "secret.key"
    assert encrypt_secret("", key_path=key_path) == ""
    assert decrypt_secret("", key_path=key_path) == ""
    assert decrypt_secret("sk-legacy-plaintext-1234", key_path=key_path) == "sk-legacy-plaintext-1234"
    assert not is_encrypted_secret("sk-legacy-plaintext-1234")
    assert not key_path.exists()


def test_decrypt_with_missing_or_wrong_key_raises_secret_decryption_error(tmp_path: Path) -> None:
    key_path_a = tmp_path / "a" / "secret.key"
    key_path_b = tmp_path / "b" / "secret.key"
    missing_key_path = tmp_path / "missing" / "secret.key"

    ciphertext = encrypt_secret("sk-sensitive-token-4321", key_path=key_path_a)
    load_or_create_fernet_key(key_path_b)

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(ciphertext, key_path=missing_key_path)
    assert not missing_key_path.exists()

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(ciphertext, key_path=key_path_b)

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(f"{ENCRYPTED_PREFIX}not-valid-fernet-token", key_path=key_path_a)


def test_mask_credential_display_never_exposes_plaintext() -> None:
    assert mask_credential_display("") == ""
    assert mask_credential_display("   ") == ""
    # Short secrets must never leak verbatim.
    assert mask_credential_display("abc") == "****"
    assert mask_credential_display("1234") == "****"
    # API keys preserve only non-sensitive prefix and last 4 characters.
    masked_key = mask_credential_display("sk-live-secret-key-a1b2")
    assert masked_key == "sk-****a1b2"
    assert "secret" not in masked_key
    # Generic tokens preserve only last 4 characters.
    masked_tok = mask_credential_display("pushplus-token-9876")
    assert masked_tok == "****9876"
    assert "pushplus" not in masked_tok
    # Webhook URLs preserve scheme + host and last 4 characters only.
    hook = "https://open.feishu.cn/open-apis/bot/v2/hook/9f1a2b3c-secret-5678"
    masked_url = mask_credential_display(hook, is_url=True)
    assert masked_url == "https://open.feishu.cn/****5678"
    assert "9f1a2b3c" not in masked_url


def test_is_masked_placeholder_detects_blank_and_masked_values() -> None:
    secret = "sk-live-secret-key-a1b2"
    masked = mask_credential_display(secret)
    assert is_masked_placeholder("", existing_secret=secret, existing_masked=masked) is True
    assert is_masked_placeholder("   ", existing_secret=secret, existing_masked=masked) is True
    assert is_masked_placeholder(masked, existing_secret=secret, existing_masked=masked) is True
    assert is_masked_placeholder("****", existing_secret=secret, existing_masked=masked) is True
    assert is_masked_placeholder("****a1b2", existing_secret=secret, existing_masked=masked) is True
    assert is_masked_placeholder("sk-****a1b2", existing_secret=secret, existing_masked=masked) is True
    assert is_masked_placeholder("https://open.feishu.cn/****5678") is True
    # Genuine new credentials must NOT be mistaken for masked placeholders.
    assert is_masked_placeholder("sk-brand-new-secret-9999", existing_secret=secret, existing_masked=masked) is False
    assert is_masked_placeholder("https://open.feishu.cn/open-apis/bot/v2/hook/new-uuid") is False


def test_redact_secrets_masks_all_occurrences_including_short_and_overlapping() -> None:
    api_key = "sk-deepseek-real-secret-9876"
    hook = "https://open.feishu.cn/open-apis/bot/v2/hook/abcd-efgh-1234"
    short_sec = "xyz"
    raw = f"Request to {hook} failed with key={api_key} and short={short_sec}"

    redacted = redact_secrets(raw, (api_key, hook, short_sec, ""))
    assert api_key not in redacted
    assert hook not in redacted
    assert "abcd-efgh" not in redacted
    assert "9876" in redacted
    assert "****" in redacted
