"""Cross-platform encrypted secret storage (Windows DPAPI + Linux/Docker Fernet AES/HMAC)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Protocol

from cryptography.fernet import Fernet, InvalidToken

try:
    import win32crypt
except ImportError:  # pragma: no cover - Linux / Docker
    win32crypt = None  # type: ignore[assignment]

ACCOUNT_ID_RE = re.compile(r"^[0-9a-f]{24}$")


def validate_account_id(account_id: str) -> str:
    if account_id == "primary" or ACCOUNT_ID_RE.fullmatch(account_id):
        return account_id
    raise ValueError("账号标识无效。")


def derive_fernet_key(secret: str) -> bytes:
    """Derive a valid 32-byte urlsafe base64 Fernet key from any non-empty master secret."""
    raw = secret.strip().encode("utf-8")
    if not raw:
        raise ValueError("COLAB_PANEL_MASTER_KEY 不能为空。")
    # Accept native Fernet keys directly, or deterministically hash arbitrary high-entropy secrets.
    try:
        decoded = base64.urlsafe_b64decode(raw)
        if len(decoded) == 32:
            Fernet(raw)
            return raw
    except Exception:
        pass
    return base64.urlsafe_b64encode(hashlib.sha256(raw).digest())


def _chmod_private(path: Path, mode: int) -> None:
    if sys.platform != "win32":
        try:
            os.chmod(path, mode)
        except OSError:
            pass


class SecretStore(Protocol):
    """Protocol for encrypted secret persistence."""

    extension: str

    def load_bytes(self, path: Path, *, flags: int = 1) -> bytes | None: ...

    def save_bytes(
        self,
        data: bytes,
        path: Path,
        *,
        description: str = "Colab CLI OAuth",
        flags: int = 1,
    ) -> None: ...

    def delete(self, path: Path) -> None: ...


class WindowsDPAPIStore:
    """Current-user Windows DPAPI storage compatible with existing local grants."""

    extension = ".dpapi"

    def load_bytes(self, path: Path, *, flags: int = 1) -> bytes | None:
        if not path.exists():
            return None
        if win32crypt is None:
            raise RuntimeError("Windows DPAPI (pywin32) 在当前环境不可用。")
        return win32crypt.CryptUnprotectData(path.read_bytes(), None, None, None, flags)[1]

    def save_bytes(
        self,
        data: bytes,
        path: Path,
        *,
        description: str = "Colab CLI OAuth",
        flags: int = 1,
    ) -> None:
        if win32crypt is None:
            raise RuntimeError("Windows DPAPI (pywin32) 在当前环境不可用。")
        path.parent.mkdir(parents=True, exist_ok=True)
        encrypted = win32crypt.CryptProtectData(data, description, None, None, None, flags)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp_file:
                temp_path = Path(tmp_file.name)
                tmp_file.write(encrypted)
            os.replace(temp_path, path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def delete(self, path: Path) -> None:
        path.unlink(missing_ok=True)


class FernetFileStore:
    """Authenticated AES-128-CBC + HMAC-SHA256 encrypted file store for Linux / Docker."""

    extension = ".enc"

    def __init__(self, master_key: str) -> None:
        self._fernet = Fernet(derive_fernet_key(master_key))

    def load_bytes(self, path: Path, *, flags: int = 1) -> bytes | None:
        if not path.exists():
            return None
        token = path.read_bytes()
        try:
            return self._fernet.decrypt(token)
        except InvalidToken as exc:
            raise ValueError(f"无法解密本地凭据文件 {path.name}，请检查 COLAB_PANEL_MASTER_KEY。") from exc

    def save_bytes(
        self,
        data: bytes,
        path: Path,
        *,
        description: str = "Colab CLI OAuth",
        flags: int = 1,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_private(path.parent, 0o700)
        encrypted = self._fernet.encrypt(data)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp_file:
                temp_path = Path(tmp_file.name)
                tmp_file.write(encrypted)
            _chmod_private(temp_path, 0o600)
            os.replace(temp_path, path)
            _chmod_private(path, 0o600)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def delete(self, path: Path) -> None:
        path.unlink(missing_ok=True)


class CredentialVault:
    """High-level encrypted vault for per-account Google OAuth grants and New API channel key."""

    def __init__(
        self,
        data_root: Path,
        store: SecretStore | None = None,
        *,
        master_key: str = "",
    ) -> None:
        self.data_root = data_root
        self._key_lock = threading.Lock()
        self._cached_channel_key: str | None = None
        self._cached_internal_secret: str | None = None
        if store is not None:
            self.store = store
        elif master_key:
            self.store = FernetFileStore(master_key)
        elif sys.platform == "win32" and win32crypt is not None:
            self.store = WindowsDPAPIStore()
        else:
            env_key = os.environ.get("COLAB_PANEL_MASTER_KEY", "").strip()
            if not env_key:
                raise RuntimeError("Linux/容器环境必须设置环境变量 COLAB_PANEL_MASTER_KEY 用于加密凭据存储。")
            self.store = FernetFileStore(env_key)

    def _ext(self) -> str:
        return getattr(self.store, "extension", ".dpapi")

    def grant_path(self, account_id: str) -> Path:
        validate_account_id(account_id)
        filename = f"colab-oauth{self._ext()}"
        if account_id == "primary":
            return self.data_root / filename
        return self.data_root / "accounts" / account_id / filename

    def channel_key_path(self) -> Path:
        return self.data_root / f"new-api-channel{self._ext()}"

    def internal_secret_path(self) -> Path:
        return self.data_root / f"internal-signing{self._ext()}"

    def has_grant(self, account_id: str) -> bool:
        return self.grant_path(account_id).exists()

    def load_grant(self, account_id: str) -> bytes | None:
        return self.store.load_bytes(self.grant_path(account_id), flags=1)

    def save_grant(self, account_id: str, payload: bytes) -> None:
        self.store.save_bytes(
            payload,
            self.grant_path(account_id),
            description="Colab CLI OAuth",
            flags=1,
        )

    def delete_grant(self, account_id: str) -> None:
        path = self.grant_path(account_id)
        self.store.delete(path)
        if account_id != "primary" and path.parent.exists():
            try:
                path.parent.rmdir()
            except OSError:
                pass

    def get_or_create_channel_key(self) -> str:
        """Load or lazily generate the encrypted New API channel Bearer key (cached in memory)."""
        with self._key_lock:
            if self._cached_channel_key is not None:
                return self._cached_channel_key
            key_path = self.channel_key_path()
            existing = self.store.load_bytes(key_path, flags=0)
            if existing:
                self._cached_channel_key = existing.decode("utf-8")
                return self._cached_channel_key
            value = "sk-" + secrets.token_urlsafe(32)
            self.store.save_bytes(value.encode("utf-8"), key_path, description="New API channel", flags=0)
            self._cached_channel_key = value
            return value

    def set_channel_key(self, key_value: str) -> None:
        clean = key_value.strip()
        if not clean:
            raise ValueError("渠道 Key 不能为空。")
        with self._key_lock:
            self.store.save_bytes(
                clean.encode("utf-8"),
                self.channel_key_path(),
                description="New API channel",
                flags=0,
            )
            self._cached_channel_key = clean

    def get_or_create_internal_secret(self) -> str:
        """Load or lazily generate a dedicated internal HMAC signing secret (isolated from channel_key)."""
        with self._key_lock:
            if self._cached_internal_secret is not None:
                return self._cached_internal_secret
            secret_path = self.internal_secret_path()
            existing = self.store.load_bytes(secret_path, flags=0)
            if existing:
                self._cached_internal_secret = existing.decode("utf-8")
                return self._cached_internal_secret
            value = secrets.token_urlsafe(32)
            self.store.save_bytes(value.encode("utf-8"), secret_path, description="Panel internal signing", flags=0)
            self._cached_internal_secret = value
            return value

    def export_encrypted_bundle(self, transfer_secret: str, accounts: list[dict[str, Any]]) -> bytes:
        """Export OAuth client config, channel key, and all account grants into a Fernet-encrypted bundle."""
        grants: dict[str, str] = {}
        for acc in accounts:
            aid = acc["id"]
            raw = self.load_grant(aid)
            if raw:
                grants[aid] = raw.decode("utf-8")

        payload = {
            "version": 1,
            "oauth_client": (
                json.loads((self.data_root / "oauth-client.json").read_text(encoding="utf-8"))
                if (self.data_root / "oauth-client.json").exists()
                else None
            ),
            "oauth_scopes": (
                json.loads((self.data_root / "oauth-scopes.json").read_text(encoding="utf-8"))
                if (self.data_root / "oauth-scopes.json").exists()
                else None
            ),
            "channel_key": self.get_or_create_channel_key(),
            "accounts": accounts,
            "grants": grants,
        }
        fernet = Fernet(derive_fernet_key(transfer_secret))
        return fernet.encrypt(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def import_encrypted_bundle(self, bundle: bytes, transfer_secret: str) -> dict[str, Any]:
        """Decrypt and import a migration bundle into this vault (re-encrypting with local store)."""
        fernet = Fernet(derive_fernet_key(transfer_secret))
        data = json.loads(fernet.decrypt(bundle).decode("utf-8"))
        self.data_root.mkdir(parents=True, exist_ok=True)
        _chmod_private(self.data_root, 0o700)

        if data.get("oauth_client"):
            p = self.data_root / "oauth-client.json"
            p.write_text(json.dumps(data["oauth_client"], ensure_ascii=False, indent=2), encoding="utf-8")
            _chmod_private(p, 0o600)
        if data.get("oauth_scopes"):
            p = self.data_root / "oauth-scopes.json"
            p.write_text(json.dumps(data["oauth_scopes"], ensure_ascii=False, indent=2), encoding="utf-8")
            _chmod_private(p, 0o600)
        if data.get("channel_key"):
            self.set_channel_key(str(data["channel_key"]))

        imported_grants = 0
        for aid, grant_json in (data.get("grants") or {}).items():
            self.save_grant(aid, str(grant_json).encode("utf-8"))
            imported_grants += 1

        return {
            "accounts": data.get("accounts") or [],
            "imported_grants": imported_grants,
        }
