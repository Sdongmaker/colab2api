"""Native Linux keyring backend for google-colab-cli backed by our Fernet CredentialVault."""
from __future__ import annotations

import os

from keyring.backend import KeyringBackend
from keyring.errors import PasswordSetError

from .config import AppConfig
from .storage import CredentialVault


class ColabPanelVaultBackend(KeyringBackend):
    """Per-account encrypted credential backend used by google-colab-cli on Linux/Docker."""

    priority = 10

    def _vault_and_account(self) -> tuple[CredentialVault, str]:
        cfg = AppConfig.default()
        vault = CredentialVault(cfg.data_root, master_key=cfg.master_key)
        account = os.environ.get("QWEN_COLAB_ACCOUNT", "").strip() or "primary"
        return vault, account

    @staticmethod
    def _ensure_colab(service: str, username: str) -> None:
        if (service, username) != ("google-colab-cli", "oauth_token"):
            raise PasswordSetError("This credential store is dedicated to google-colab-cli.")

    def get_password(self, service: str, username: str) -> str | None:
        self._ensure_colab(service, username)
        vault, account = self._vault_and_account()
        raw = vault.load_grant(account)
        return raw.decode("utf-8") if raw else None

    def set_password(self, service: str, username: str, password: str) -> None:
        self._ensure_colab(service, username)
        vault, account = self._vault_and_account()
        vault.save_grant(account, password.encode("utf-8"))

    def delete_password(self, service: str, username: str) -> None:
        self._ensure_colab(service, username)
        vault, account = self._vault_and_account()
        vault.delete_grant(account)
