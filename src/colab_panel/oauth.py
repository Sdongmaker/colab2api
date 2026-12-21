"""Two-step Google OAuth flow (generate URL -> paste callback URL) with PKCE & state checks."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

from google.auth.transport.requests import AuthorizedSession
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow

from .config import AppConfig
from .db import AccountRecord, PanelDatabase
from .storage import CredentialVault

# Google can normalize/reorder granted scopes relative to requested scopes.
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

DEFAULT_OAUTH_TTL_SECONDS = 900  # 15 minutes
MAX_PENDING_SESSIONS = 256


class OAuthFlowError(ValueError):
    """Actionable error raised during the two-step OAuth callback flow."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class PendingAuthSession:
    state: str
    auth_url: str
    redirect_uri: str
    code_verifier: str
    scopes: list[str]
    created_at: float
    expires_at: float
    used_at: float | None = None


@dataclass(frozen=True)
class CompletedAuthResult:
    account: AccountRecord
    is_duplicate: bool
    message: str


def fetch_google_identity(creds: Credentials) -> tuple[str, str]:
    """Return (24-hex sha256(sub), email) for an authorized Google credential."""
    with AuthorizedSession(creds) as client:
        response = client.get("https://www.googleapis.com/oauth2/v3/userinfo", timeout=14)
        response.raise_for_status()
        user = response.json()
    sub = user.get("sub")
    email = user.get("email")
    if not sub or not email:
        raise OAuthFlowError("identity_failed", "未能从 Google 获取账号邮箱或唯一标识。")
    return hashlib.sha256(str(sub).encode("utf-8")).hexdigest()[:24], str(email)


class OAuthManager:
    """Manages short-lived PKCE OAuth sessions and validates pasted callback URLs."""

    def __init__(
        self,
        config: AppConfig,
        db: PanelDatabase,
        vault: CredentialVault,
        *,
        ttl_seconds: int = DEFAULT_OAUTH_TTL_SECONDS,
        max_sessions: int = MAX_PENDING_SESSIONS,
        identity_fetcher: Callable[[Credentials], tuple[str, str]] = fetch_google_identity,
        token_exchanger: Callable[[dict[str, Any], list[str], str, str, str], Credentials] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.db = db
        self.vault = vault
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max(16, int(max_sessions))
        self._identity_fetcher = identity_fetcher
        self._token_exchanger = token_exchanger or self._default_exchange_token
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, PendingAuthSession] = {}
        self._latest_state: str | None = None

    def _load_client_and_scopes(self) -> tuple[dict[str, Any], list[str]]:
        if not self.config.oauth_client_path.exists():
            raise OAuthFlowError(
                "missing_oauth_client",
                f"未找到 Google OAuth 客户端配置：{self.config.oauth_client_path}",
            )
        if not self.config.oauth_scopes_path.exists():
            raise OAuthFlowError(
                "missing_oauth_scopes",
                f"未找到 Google OAuth 权限列表：{self.config.oauth_scopes_path}",
            )
        client_config = json.loads(self.config.oauth_client_path.read_text(encoding="utf-8"))
        all_scopes = json.loads(self.config.oauth_scopes_path.read_text(encoding="utf-8"))
        # Additional Colab accounts do not need Google Drive upload scope.
        scopes = [s for s in all_scopes if not str(s).endswith("/drive.file")]
        return client_config, scopes

    def _default_exchange_token(
        self,
        client_config: dict[str, Any],
        scopes: list[str],
        redirect_uri: str,
        code_verifier: str,
        code: str,
    ) -> Credentials:
        flow = Flow.from_client_config(
            client_config,
            scopes=scopes,
            redirect_uri=redirect_uri,
            code_verifier=code_verifier,
        )
        flow.fetch_token(code=code)
        return flow.credentials

    def _prune_old_sessions(self, now: float) -> None:
        # Keep expired/used states for 1 hour so we can report accurate diagnostics.
        cutoff = now - 3600
        stale = [key for key, sess in self._sessions.items() if sess.expires_at < cutoff]
        for key in stale:
            self._sessions.pop(key, None)
        if len(self._sessions) >= self.max_sessions:
            # Prefer evicting already-used or expired entries first, then oldest active entries.
            inactive = [key for key, sess in self._sessions.items() if sess.used_at is not None or sess.expires_at < now]
            for key in inactive:
                self._sessions.pop(key, None)
                if len(self._sessions) < self.max_sessions:
                    break
            while len(self._sessions) >= self.max_sessions:
                oldest_key = next(iter(self._sessions))
                self._sessions.pop(oldest_key, None)

    def start_authorization(self) -> dict[str, Any]:
        """Step 1: Generate an official Google OAuth URL with a fresh state & PKCE verifier."""
        client_config, scopes = self._load_client_and_scopes()
        redirect_uri = self.config.oauth_redirect_uri
        state = secrets.token_urlsafe(24)

        flow = Flow.from_client_config(
            client_config,
            scopes=scopes,
            redirect_uri=redirect_uri,
            autogenerate_code_verifier=True,
        )
        auth_url, returned_state = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="select_account consent",
            state=state,
        )
        code_verifier = flow.code_verifier
        if not code_verifier:
            raise OAuthFlowError("pkce_error", "未能生成 PKCE 校验值，请重试。")

        now = self._clock()
        pending = PendingAuthSession(
            state=returned_state,
            auth_url=auth_url,
            redirect_uri=redirect_uri,
            code_verifier=code_verifier,
            scopes=scopes,
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        with self._lock:
            self._prune_old_sessions(now)
            self._sessions[returned_state] = pending
            self._latest_state = returned_state

        return {
            "state": returned_state,
            "auth_url": auth_url,
            "redirect_uri": redirect_uri,
            "expires_at": int(pending.expires_at),
            "ttl_seconds": self.ttl_seconds,
        }

    def complete_authorization(self, callback_url: str, expected_state: str | None = None) -> CompletedAuthResult:
        """Step 2: Validate pasted callback URL, exchange code with PKCE, persist DPAPI grant."""
        raw_url = (callback_url or "").strip()
        if not raw_url:
            raise OAuthFlowError("empty_callback", "请粘贴浏览器地址栏中的完整回调网址。")

        parsed = urlsplit(raw_url)
        expected_parsed = urlsplit(self.config.oauth_redirect_uri)
        if (
            parsed.scheme != expected_parsed.scheme
            or parsed.hostname not in (expected_parsed.hostname, "127.0.0.1")
            or parsed.port != expected_parsed.port
            or parsed.path.rstrip("/") != expected_parsed.path.rstrip("/")
        ):
            raise OAuthFlowError(
                "invalid_redirect_uri",
                f"回调地址不匹配。请复制授权完成后跳转到 {self.config.oauth_redirect_uri} 的完整网址。",
            )

        query = parse_qs(parsed.query, keep_blank_values=False)
        returned_state = (query.get("state") or [None])[0]
        oauth_error = (query.get("error") or [None])[0]
        code = (query.get("code") or [None])[0]

        if oauth_error:
            if oauth_error == "access_denied":
                raise OAuthFlowError(
                    "user_cancelled",
                    "您已取消本次 Google 授权。已有账号授权不受影响，如需添加请重新生成授权链接。",
                )
            raise OAuthFlowError(
                "google_error",
                f"Google 返回授权错误（{oauth_error}）。请重新生成授权链接再试。",
            )

        if not returned_state or not code:
            raise OAuthFlowError(
                "missing_params",
                "回调网址缺少 code 或 state 参数，请确认复制了地址栏中的完整网址。",
            )

        now = self._clock()
        with self._lock:
            pending = self._sessions.get(returned_state)
            if pending is None:
                raise OAuthFlowError(
                    "unknown_state",
                    "该回调网址不属于当前会话发起的授权，或面板已重启。请点击「生成授权链接」重新发起。",
                )
            if expected_state and returned_state != expected_state:
                raise OAuthFlowError(
                    "state_mismatch",
                    "该回调网址属于另一次授权，与当前页面生成的链接不一致。请使用最新链接或粘贴对应回调。",
                )
            if pending.used_at is not None:
                raise OAuthFlowError(
                    "already_used",
                    "该回调网址已经使用过，一次性授权码无法重复提交。请重新生成授权链接。",
                )
            if now > pending.expires_at:
                raise OAuthFlowError(
                    "expired",
                    "本次授权链接已过期，请重新生成授权链接并在 15 分钟内完成粘贴。",
                )
            # Reserve immediately so concurrent duplicate submissions cannot replay it.
            pending.used_at = now

        client_config, _ = self._load_client_and_scopes()
        try:
            creds = self._token_exchanger(
                client_config,
                pending.scopes,
                pending.redirect_uri,
                pending.code_verifier,
                code,
            )
        except Exception as exc:
            raise OAuthFlowError(
                "token_exchange_failed",
                f"向 Google 换取凭证失败（{type(exc).__name__}）。授权码可能已过期或失效，请重新生成链接。",
            ) from exc

        if not creds.refresh_token:
            raise OAuthFlowError(
                "missing_refresh_token",
                "Google 未返回可持久保存的 refresh_token。请重新生成授权链接并在授权页确认同意权限。",
            )

        subject, email = self._identity_fetcher(creds)
        account_id, is_duplicate = self._resolve_account_slot(subject)
        self.vault.save_grant(account_id, creds.to_json().encode("utf-8"))
        record = self.db.upsert_account(account_id, email, subject)

        if is_duplicate:
            msg = f"识别到已授权账号 {email}，已刷新其本地加密凭证。"
        else:
            msg = f"已成功添加账号 {email}，凭证已加密保存。"
        return CompletedAuthResult(account=record, is_duplicate=is_duplicate, message=msg)

    def _resolve_account_slot(self, subject: str) -> tuple[str, bool]:
        """Determine whether this Google subject matches an existing account or is brand new."""
        existing_by_subject = self.db.find_account_by_subject(subject)
        if existing_by_subject is not None:
            return existing_by_subject.id, True

        # Check any legacy account row missing its subject field.
        for acc in self.db.list_accounts():
            if acc.subject or not self.vault.has_grant(acc.id):
                continue
            try:
                raw_grant = self.vault.load_grant(acc.id)
                if raw_grant:
                    creds = Credentials.from_authorized_user_info(json.loads(raw_grant.decode("utf-8")))
                    acc_sub, acc_email = self._identity_fetcher(creds)
                    self.db.update_account_identity_if_missing(acc.id, acc_email, acc_sub)
                    if acc_sub == subject:
                        return acc.id, True
            except Exception:
                pass

        return subject, False
