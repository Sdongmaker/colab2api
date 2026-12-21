"""Automated unit and integration tests for multi-account, multi-GPU concurrent Colab Web Control Panel."""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from google.oauth2.credentials import Credentials

from colab_panel.app import PanelServices, create_app
from colab_panel.config import AppConfig
from colab_panel.db import PanelDatabase
from colab_panel.gateway import GatewayService
from colab_panel.notebook import (
    build_monitor_script,
    build_policy_update_script,
    build_remote_bootstrap_script,
)
from colab_panel.oauth import OAuthFlowError, OAuthManager
from colab_panel.runtime import RuntimeManager
from colab_panel.storage import CredentialVault


class MemorySecretStore:
    """In-memory stand-in for WindowsDPAPIStore so tests never touch real user DPAPI secrets."""

    def __init__(self) -> None:
        self.files: dict[Path, bytes] = {}

    def load_bytes(self, path: Path, *, flags: int = 1) -> bytes | None:
        return self.files.get(path)

    def save_bytes(
        self,
        data: bytes,
        path: Path,
        *,
        description: str = "Colab CLI OAuth",
        flags: int = 1,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mock-encrypted")
        self.files[path] = data

    def delete(self, path: Path) -> None:
        self.files.pop(path, None)
        path.unlink(missing_ok=True)


def _write_fake_oauth_files(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    client = {
        "installed": {
            "client_id": "test-client-id.apps.googleusercontent.com",
            "project_id": "test-project",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_secret": "test-client-secret",
            "redirect_uris": ["http://localhost"],
        }
    }
    scopes = [
        "openid",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/colaboratory",
        "https://www.googleapis.com/auth/drive.file",
    ]
    (root / "oauth-client.json").write_text(json.dumps(client), encoding="utf-8")
    (root / "oauth-scopes.json").write_text(json.dumps(scopes), encoding="utf-8")


def _make_fake_creds(tag: str) -> Credentials:
    return Credentials(
        token=f"ya29.token-{tag}",
        refresh_token=f"1//refresh-{tag}",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="test-client-id.apps.googleusercontent.com",
        client_secret="test-client-secret",
        scopes=["openid", "https://www.googleapis.com/auth/colaboratory"],
    )


def test_two_step_oauth_flow_and_error_cases(tmp_path: Path) -> None:
    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path)
    db = PanelDatabase(cfg.db_path)
    store = MemorySecretStore()
    vault = CredentialVault(tmp_path, store=store)

    vault.save_grant("primary", _make_fake_creds("primary").to_json().encode("utf-8"))
    db.upsert_account("primary", "main@example.com", "a" * 24)

    now = [1000.0]
    identities = {
        "code-second": ("b" * 24, "second@example.com"),
        "code-dup": ("b" * 24, "second@example.com"),
        "code-primary": ("a" * 24, "main@example.com"),
    }

    def fake_exchange(client_cfg: dict, scopes: list[str], redirect_uri: str, verifier: str, code: str) -> Credentials:
        assert redirect_uri == cfg.oauth_redirect_uri
        assert len(verifier) >= 43
        return _make_fake_creds(code)

    def fake_identity(creds: Credentials) -> tuple[str, str]:
        code_tag = creds.token.removeprefix("ya29.token-")
        return identities[code_tag]

    oauth = OAuthManager(
        cfg,
        db,
        vault,
        ttl_seconds=600,
        identity_fetcher=fake_identity,
        token_exchanger=fake_exchange,
        clock=lambda: now[0],
    )

    s1 = oauth.start_authorization()
    parsed = urlsplit(s1["auth_url"])
    qs = parse_qs(parsed.query)
    assert parsed.hostname == "accounts.google.com"
    assert qs["redirect_uri"] == [cfg.oauth_redirect_uri]
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["state"] == [s1["state"]]
    assert "drive.file" not in qs["scope"][0]

    with pytest.raises(OAuthFlowError) as cancel_exc:
        oauth.complete_authorization(f"{cfg.oauth_redirect_uri}?error=access_denied&state={s1['state']}")
    assert cancel_exc.value.code == "user_cancelled"

    with pytest.raises(OAuthFlowError) as bad_uri_exc:
        oauth.complete_authorization("https://evil.example/cb?code=123&state=456")
    assert bad_uri_exc.value.code == "invalid_redirect_uri"

    res = oauth.complete_authorization(
        f"{cfg.oauth_redirect_uri}?state={s1['state']}&code=code-second",
        expected_state=s1["state"],
    )
    assert not res.is_duplicate
    assert res.account.id == "b" * 24
    assert vault.has_grant("b" * 24)

    with pytest.raises(OAuthFlowError) as replay_exc:
        oauth.complete_authorization(f"{cfg.oauth_redirect_uri}?state={s1['state']}&code=code-second")
    assert replay_exc.value.code == "already_used"

    s2 = oauth.start_authorization()
    res_dup = oauth.complete_authorization(
        f"{cfg.oauth_redirect_uri}?state={s2['state']}&code=code-dup",
        expected_state=s2["state"],
    )
    assert res_dup.is_duplicate

    s3 = oauth.start_authorization()
    s4 = oauth.start_authorization()
    with pytest.raises(OAuthFlowError) as mismatch_exc:
        oauth.complete_authorization(
            f"{cfg.oauth_redirect_uri}?state={s3['state']}&code=code-primary",
            expected_state=s4["state"],
        )
    assert mismatch_exc.value.code == "state_mismatch"

    now[0] += 700
    with pytest.raises(OAuthFlowError) as exp_exc:
        oauth.complete_authorization(f"{cfg.oauth_redirect_uri}?state={s4['state']}&code=code-primary")
    assert exp_exc.value.code == "expired"

    db_reloaded = PanelDatabase(cfg.db_path)
    assert [a.id for a in db_reloaded.list_accounts()] == ["primary", "b" * 24]


def test_multi_gpu_workers_and_parallel_bootstrap_scripts(tmp_path: Path) -> None:
    cfg = AppConfig(data_root=tmp_path)
    db = PanelDatabase(cfg.db_path)
    db.upsert_account("a" * 24, "first@example.com", "a" * 24)
    db.upsert_account("b" * 24, "second@example.com", "b" * 24)

    w1 = db.create_worker(
        worker_id="w_11111111",
        account_id="a" * 24,
        session_name="qwen4-a100-11111111",
        requested_gpu="A100",
        idle_minutes=15,
        keep_alive=True,
        max_concurrency=1,
        in_pool=True,
    )
    w2 = db.create_worker(
        worker_id="w_22222222",
        account_id="a" * 24,
        session_name="qwen4-h100-22222222",
        requested_gpu="H100",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=2,
        in_pool=True,
    )
    assert len(db.list_workers("a" * 24)) == 2
    assert w1.keep_alive is True and w2.max_concurrency == 2

    boot = build_remote_bootstrap_script(
        requested_gpu="H100",
        idle_minutes=15,
        keep_alive=True,
        max_concurrency=2,
    )
    assert "keep_alive_enabled = True" in boot
    assert "_parallel = 2" in boot
    assert "1048576" in boot and "131072" in boot
    assert "--reasoning-effort" in boot and '"QWEN_REASONING_EFFORT": \'low\'' in boot

    patch = build_policy_update_script(idle_minutes=20, keep_alive=True)
    assert "qwen_idle.configure(1200, keep_alive=True)" in patch

    mon = build_monitor_script()
    assert "mark_silent_cell" in mon
    assert "nvidia-smi" in mon
    assert "COLABPANEL_MONITOR" in mon


class _DelayedFakeProcess:
    def __init__(self, output_lines: list[bytes], cmd: list[str], delay: float = 0.0) -> None:
        self.cmd = cmd
        self.delay = delay
        self.stdin = io.BytesIO()
        self._lines = output_lines
        self._code: int | None = None
        self.stdout = self._iter_lines()

    def _iter_lines(self):
        if self.delay > 0:
            time.sleep(self.delay)
        yield from self._lines

    def poll(self) -> int | None:
        return self._code

    def wait(self, timeout: float | None = None) -> int:
        self._code = 0
        return 0

    def kill(self) -> None:
        self._code = -9


def test_concurrent_multi_account_multi_gpu_gateway_and_failover(tmp_path: Path) -> None:
    cfg = AppConfig(data_root=tmp_path, gateway_port=0)
    db = PanelDatabase(cfg.db_path)
    sec_id = "c" * 24
    db.upsert_account("primary", "main@example.com", "a" * 24)
    db.upsert_account(sec_id, "alt@example.com", sec_id)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    key = vault.get_or_create_channel_key()
    runtime = RuntimeManager(cfg, db)

    # Create 2 GPU workers across 2 accounts (total capacity = 2)
    db.create_worker(
        worker_id="w_primary1",
        account_id="primary",
        session_name="qwen4-a100-p1",
        requested_gpu="A100",
        max_concurrency=1,
        in_pool=True,
    )
    db.create_worker(
        worker_id="w_second2",
        account_id=sec_id,
        session_name="qwen4-h100-s2",
        requested_gpu="H100",
        max_concurrency=1,
        in_pool=True,
    )

    state_lock = threading.Lock()
    active_now = [0]
    peak_parallel = [0]
    seen_sessions: list[str] = []
    fail_session: list[str | None] = [None]
    stream_mode = [False]

    def fake_popen(cmd: list[str], **kwargs: Any) -> _DelayedFakeProcess:
        session = cmd[cmd.index("-s") + 1]
        is_secondary = any(f"QWEN_COLAB_ACCOUNT={sec_id}" in arg for arg in cmd)
        if session == "qwen4-h100-s2":
            assert is_secondary
        else:
            assert not is_secondary

        with state_lock:
            seen_sessions.append(session)
            active_now[0] += 1
            peak_parallel[0] = max(peak_parallel[0], active_now[0])

        try:
            if fail_session[0] == session:
                msg = base64.b64encode(b"Kernel gone").decode("ascii")
                return _DelayedFakeProcess([f"COLABCHANNEL unavailable {msg}\n".encode()], cmd, delay=0.02)

            if stream_mode[0]:
                status = base64.b64encode(b"200").decode("ascii")
                ev1 = base64.b64encode(f'data: {{"worker":"{session}"}}'.encode()).decode("ascii")
                ev2 = base64.b64encode(b"data: [DONE]").decode("ascii")
                return _DelayedFakeProcess(
                    [
                        f"COLABCHANNEL status {status}\n".encode(),
                        f"COLABCHANNEL event {ev1}\n".encode(),
                        f"COLABCHANNEL event {ev2}\n".encode(),
                    ],
                    cmd,
                    delay=0.05,
                )

            status = base64.b64encode(b"200").decode("ascii")
            body_json = json.dumps(
                {
                    "id": f"chatcmpl-{session}",
                    "model": "qwen4-ja-fixed",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": session}}],
                }
            ).encode("utf-8")
            body_b64 = base64.b64encode(body_json).decode("ascii")
            time.sleep(0.2)
            return _DelayedFakeProcess(
                [f"COLABCHANNEL status {status}\n".encode(), f"COLABCHANNEL body {body_b64}\n".encode()],
                cmd,
            )
        finally:
            with state_lock:
                active_now[0] -= 1

    gw = GatewayService(cfg, db, vault, runtime, popen_factory=fake_popen, queue_timeout_seconds=5.0)
    gw.start()
    try:
        base = f"http://127.0.0.1:{gw.bound_port}"
        auth = {"Authorization": f"Bearer {key}"}
        payload = {"model": "qwen4-ja-fixed", "messages": [{"role": "user", "content": "hi"}]}

        # 1. Bad key -> 401
        assert httpx.get(f"{base}/v1/models").status_code == 401
        assert httpx.get(f"{base}/v1/models", headers=auth).status_code == 200

        # 2. No ready workers -> 503
        assert httpx.post(f"{base}/v1/chat/completions", headers=auth, json=payload).status_code == 503

        # 3. Mark BOTH workers across BOTH accounts ready -> 3 concurrent requests
        runtime.mark_worker_ready_for_test("w_primary1")
        runtime.mark_worker_ready_for_test("w_second2")

        def send_one(_idx: int) -> tuple[int, str]:
            r = httpx.post(f"{base}/v1/chat/completions", headers=auth, json=payload, timeout=10)
            return r.status_code, r.json()["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(send_one, range(3)))

        assert all(code == 200 for code, _ in results)
        used = {reply for _, reply in results}
        assert used == {"qwen4-a100-p1", "qwen4-h100-s2"}
        assert peak_parallel[0] == 2  # True parallel execution across both accounts/GPUs!

        # 4. Transparent failover: kill w_primary1 -> round-robin hits it and fails over to w_second2 with 200!
        fail_session[0] = "qwen4-a100-p1"
        for _ in range(2):
            r_failover = httpx.post(f"{base}/v1/chat/completions", headers=auth, json=payload, timeout=10)
            assert r_failover.status_code == 200
            assert r_failover.json()["choices"][0]["message"]["content"] == "qwen4-h100-s2"
        assert runtime.get_worker_status("w_primary1")["phase"] == "offline"

        # 5. Streaming SSE on remaining healthy worker
        stream_mode[0] = True
        r_stream = httpx.post(f"{base}/v1/chat/completions", headers=auth, json={**payload, "stream": True})
        assert r_stream.status_code == 200
        assert "text/event-stream" in r_stream.headers["content-type"]
        assert "data: [DONE]" in r_stream.text
    finally:
        gw.stop()


def test_fastapi_web_panel_multi_gpu_endpoints(tmp_path: Path) -> None:
    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path)
    db = PanelDatabase(cfg.db_path)
    db.upsert_account("primary", "first@example.com", "a" * 24)
    db.upsert_account("b" * 24, "second@example.com", "b" * 24)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    svc = PanelServices(cfg, db=db, vault=vault)
    app = create_app(svc)

    db.create_worker(
        worker_id="w_demo1234",
        account_id="primary",
        session_name="qwen4-a100-demo1234",
        requested_gpu="A100",
        max_concurrency=2,
        in_pool=True,
    )
    svc.runtime.mark_worker_ready_for_test("w_demo1234")

    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "GPU 实例与实时监控" in r_home.text
        assert "空闲 10m 释放" in r_home.text

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        body = r_state.json()
        assert body["pool"]["ready_workers_count"] == 1
        assert body["pool"]["total_capacity"] == 2
        assert len(body["workers"]) == 1

        # Toggle per-worker keep_alive and remove from pool
        r_pol = client.put(
            "/api/workers/w_demo1234/policy",
            json={"keep_alive": True, "in_pool": False, "idle_minutes": 25},
        )
        assert r_pol.status_code == 200
        assert r_pol.json()["worker"]["keep_alive"] is True
        assert r_pol.json()["pool"]["ready_workers_count"] == 0

        # Switch routing mode
        r_route = client.put("/api/channel/routing", json={"routing_mode": "single_account", "account_id": "primary"})
        assert r_route.status_code == 200
        assert r_route.json()["channel"]["routing_mode"] == "single_account"

        # No primary-account distinction: any account (including legacy "primary") can be removed cleanly
        r_del = client.delete("/api/accounts/primary")
        assert r_del.status_code == 200
        assert [a["id"] for a in r_del.json()["accounts"]] == ["b" * 24]
        assert r_del.json()["channel"]["active_account_id"] == "b" * 24


def test_tunnel_url_regex_matching() -> None:
    from colab_panel.tunnel import LHR_LIFE_RE, TRYCLOUDFLARE_RE

    m1 = TRYCLOUDFLARE_RE.search("INF | https://alpha-beta-123.trycloudflare.com |")
    assert m1 is not None and m1.group(0) == "https://alpha-beta-123.trycloudflare.com"

    m2 = LHR_LIFE_RE.search("9c10dbb5601132.app.lhr.life tunneled with tls termination, https://9c10dbb5601132.app.lhr.life")
    assert m2 is not None and m2.group(0) == "https://9c10dbb5601132.app.lhr.life"
    assert LHR_LIFE_RE.search("https://admin.localhost.run/") is None


def test_fernet_vault_and_encrypted_migration_bundle(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_vault"
    dst_dir = tmp_path / "dst_vault"
    _write_fake_oauth_files(src_dir)

    src_vault = CredentialVault(src_dir, master_key="source-master-secret-key-12345")
    src_vault.save_grant("primary", _make_fake_creds("primary").to_json().encode("utf-8"))
    src_vault.save_grant("b" * 24, _make_fake_creds("second").to_json().encode("utf-8"))
    orig_key = src_vault.get_or_create_channel_key()

    # Ciphertext on disk must NOT contain plaintext token
    raw_disk = (src_dir / "colab-oauth.enc").read_bytes()
    assert b"refresh-primary" not in raw_disk

    # Wrong master key must fail decryption cleanly
    wrong_vault = CredentialVault(src_dir, master_key="wrong-master-key")
    with pytest.raises(ValueError, match="无法解密"):
        wrong_vault.load_grant("primary")

    # Export encrypted bundle and import into a fresh Linux/Docker Fernet vault
    bundle = src_vault.export_encrypted_bundle(
        "one-time-transfer-secret",
        [
            {"id": "primary", "label": "main@example.com", "subject": "a" * 24},
            {"id": "b" * 24, "label": "sec@example.com", "subject": "b" * 24},
        ],
    )
    assert b"refresh-primary" not in bundle

    dst_vault = CredentialVault(dst_dir, master_key="dest-master-secret-key-67890")
    imported = dst_vault.import_encrypted_bundle(bundle, "one-time-transfer-secret")
    assert imported["imported_grants"] == 2
    assert dst_vault.get_or_create_channel_key() == orig_key
    assert "refresh-primary" in (dst_vault.load_grant("primary") or b"").decode("utf-8")
    assert "refresh-second" in (dst_vault.load_grant("b" * 24) or b"").decode("utf-8")
    assert (dst_dir / "oauth-client.json").exists()
    assert (dst_dir / "oauth-scopes.json").exists()


def test_panel_access_key_auth_rate_limit_and_direct_gateway_mode(tmp_path: Path) -> None:
    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(
        data_root=tmp_path,
        gateway_port=0,
        access_key="super-secret-panel-key-xyz",
        master_key="fernet-test-master-key",
        auto_start_gateway=True,
        gateway_advertised_url="http://colab2api:38541",
        use_wsl=False,
    )
    svc = PanelServices(cfg)
    app = create_app(svc)

    with TestClient(app) as client:
        # 1. Health & auth status are accessible without leaking secrets
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.headers["x-frame-options"] == "DENY"
        assert r_health.headers["x-content-type-options"] == "nosniff"

        r_status = client.get("/api/auth/status")
        assert r_status.status_code == 200
        assert r_status.json() == {"auth_required": True, "authenticated": False}

        # 2. Protected APIs reject unauthenticated requests with 401
        assert client.get("/api/state").status_code == 401
        assert client.post("/api/channel/key/reveal").status_code == 401

        # 3. Header-based access works for AI scripts (X-Panel-Key & Bearer)
        r_hdr = client.get("/api/state", headers={"X-Panel-Key": "super-secret-panel-key-xyz"})
        assert r_hdr.status_code == 200
        assert r_hdr.json()["channel"]["direct_mode"] is True
        assert r_hdr.json()["channel"]["public_url"] == "http://colab2api:38541"
        assert client.get("/api/state", headers={"Authorization": "Bearer super-secret-panel-key-xyz"}).status_code == 200
        assert client.get("/api/state", headers={"X-Panel-Key": "wrong-key"}).status_code == 401

        # 4. Cookie login flow + logout
        assert client.post("/api/auth/login", json={"access_key": "wrong"}).status_code == 401
        r_login = client.post("/api/auth/login", json={"access_key": "super-secret-panel-key-xyz"})
        assert r_login.status_code == 200
        assert client.get("/api/state").status_code == 200

        # 5. Logout invalidates access
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/state").status_code == 401

        # 6. Brute-force protection triggers 429 after 10 failures
        for _ in range(10):
            r_fail = client.post("/api/auth/login", json={"access_key": "bad-attempt"})
            assert r_fail.status_code == 401
        assert client.post("/api/auth/login", json={"access_key": "bad-attempt"}).status_code == 429


def test_binary_cache_endpoints_security_and_fast_bootstrap(tmp_path: Path) -> None:
    import tarfile

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(
        data_root=tmp_path,
        gateway_port=0,
        access_key="panel-secret-key",
        master_key="cache-master-key",
        panel_public_url="http://203.0.113.10:38542",
        use_wsl=False,
    )
    svc = PanelServices(cfg)
    app = create_app(svc)

    # Build a valid tar.gz containing llama-server
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("llama-server")
        payload = b"#!/bin/sh\necho fake-llama\n"
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))
    valid_tgz = buf.getvalue()

    # Build an invalid tar.gz missing llama-server
    bad_buf = io.BytesIO()
    with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("readme.txt")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"hi"))
    missing_server_tgz = bad_buf.getvalue()

    token = svc.bin_cache.issue_token()
    with TestClient(app) as client:
        # 1. Missing/wrong token -> 401
        assert client.get("/api/internal/bin-cache/sm_80").status_code == 401
        assert client.put("/api/internal/bin-cache/sm_80", content=valid_tgz, headers={"X-Cache-Token": "bad"}).status_code == 401

        # 2. Cache miss -> 404; invalid arch -> 400
        hdrs = {"X-Cache-Token": token}
        assert client.get("/api/internal/bin-cache/sm_80", headers=hdrs).status_code == 404
        assert client.get("/api/internal/bin-cache/bad_arch", headers=hdrs).status_code == 400

        # 3. Missing llama-server tarball -> 400
        assert client.put("/api/internal/bin-cache/sm_80", content=missing_server_tgz, headers=hdrs).status_code == 400

        # 4. Upload valid tarball -> 200 & download returns exact bytes + SHA-256 header
        r_put = client.put("/api/internal/bin-cache/sm_80", content=valid_tgz, headers=hdrs)
        assert r_put.status_code == 200
        sha = r_put.json()["sha256"]

        r_get = client.get("/api/internal/bin-cache/sm_80", headers=hdrs)
        assert r_get.status_code == 200
        assert r_get.content == valid_tgz
        assert r_get.headers["x-artifact-sha256"] == sha

    # Verify fast bootstrap script includes parallel download/build, fast verify, cache URL & inline monitor
    boot = build_remote_bootstrap_script(
        requested_gpu="A100",
        idle_minutes=10,
        keep_alive=False,
        bin_cache_url="http://203.0.113.10:38542/api/internal/bin-cache",
        bin_cache_token=token,
        verify_mode="fast",
    )
    from colab_panel.notebook import DEPLOY_QWEN4_SH

    assert "download_model &" in DEPLOY_QWEN4_SH
    assert 'prepare_engine "$arch" &' in DEPLOY_QWEN4_SH
    assert '"QWEN_VERIFY_MODE": \'fast\'' in boot
    assert "COLABPANEL_MONITOR" in boot
    assert "time.sleep(0.5)" in boot


def test_bark_notifier_and_gpu_hunting_cancel_and_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from colab_panel.notify import BarkNotifier, normalize_bark_base_url

    assert (
        normalize_bark_base_url("https://api.day.app/FakeDeviceKey123/title/body?group=example&ttl=600")
        == "https://api.day.app/FakeDeviceKey123"
    )

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="hunt-test-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    db.upsert_account("a" * 24, "hunter@example.com", "a" * 24)
    notifier = BarkNotifier(cfg, db)
    notifier.set_config("https://api.day.app/FakeDeviceKey123/title/body?group=example&ttl=600")
    assert notifier.status()["configured"] is True

    sent_urls: list[tuple[str, dict[str, str]]] = []

    def fake_get(url: str, params: dict[str, str] | None = None, timeout: float = 10.0):
        sent_urls.append((url, params or {}))
        return SimpleNamespace(ok=True, status_code=200)

    monkeypatch.setattr("colab_panel.notify.requests.get", fake_get)
    ok, _ = notifier.send("抢卡成功 · A100", "测试推送内容")
    assert ok is True
    assert sent_urls[-1][0].startswith("https://api.day.app/FakeDeviceKey123/")
    assert sent_urls[-1][1]["ttl"] == "600"

    # Test hunting loop: attempt 1 -> 503, then user cancels cleanly before attempt 2
    svc = PanelServices(cfg, db=db)
    svc.notifier = notifier
    svc.runtime.notifier = notifier

    def fake_run(cmd: list[str], **kwargs: Any):
        return SimpleNamespace(returncode=1, stdout="Backend returned HTTP 503", stderr="")

    monkeypatch.setattr("colab_panel.runtime.subprocess.run", fake_run)
    app = create_app(svc)
    with TestClient(app) as client:
        r_h = client.post(
            f"/api/accounts/{'a' * 24}/hunt",
            json={"gpu": "A100", "interval_seconds": 30},
        )
        assert r_h.status_code == 200
        w_h = r_h.json()["worker"]
        assert w_h["hunt_max_attempts"] == 0
        assert w_h["idle_minutes"] == 10
        assert w_h["keep_alive"] is False
        wid = w_h["id"]
        time.sleep(0.15)
        r_c = client.post(f"/api/workers/{wid}/cancel-hunt")
        assert r_c.status_code == 200
        # Wait briefly for thread to exit cleanly
        for _ in range(20):
            st = svc.runtime.get_worker_status(wid)
            if not st["busy"]:
                break
            time.sleep(0.05)
        assert st["phase"] == "stopped"
        assert "取消抢卡" in st["message"]


def test_multi_account_alias_summary_refresh_all_and_stop_all(tmp_path: Path) -> None:
    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="ux-test-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    a1 = "1" * 24
    a2 = "2" * 24
    db.upsert_account(a1, "one@example.com", a1)
    db.upsert_account(a2, "two@example.com", a2)
    db.record_sample(a1, 2900.5, 0.0, 0, at=1000)
    db.record_sample(a2, 2500.25, 2.5, 1, at=1001)

    svc = PanelServices(cfg, db=db, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    app = create_app(svc)

    with TestClient(app) as client:
        # 1. Summary aggregates balances & hourly burn across all accounts
        st = client.get("/api/state").json()
        assert st["summary"]["total_accounts"] == 2
        assert st["summary"]["total_balance_cu"] == 5400.75
        assert st["summary"]["total_rate_hourly"] == 2.5

        # 2. Alias update & preservation across re-upsert
        r_alias = client.put(f"/api/accounts/{a1}/alias", json={"alias": "主力2900"})
        assert r_alias.status_code == 200
        assert r_alias.json()["account"]["display_name"] == "主力2900"
        db.upsert_account(a1, "one@example.com", a1)
        assert db.get_account(a1).alias == "主力2900"

        # 3. Stop-all endpoint responds cleanly
        r_stop = client.post("/api/workers/stop-all")
        assert r_stop.status_code == 200
        assert r_stop.json()["ok"] is True


def test_direct_websocket_tunnel_zero_subprocess_parallel_gateway_and_rpc(tmp_path: Path) -> None:
    import base64
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from starlette.websockets import WebSocketDisconnect

    from colab_panel.notebook import build_remote_bootstrap_script

    # Ensure generated Colab bootstrap script with embedded RFC 6455 client is valid Python.
    script = build_remote_bootstrap_script(
        requested_gpu="H100",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=2,
        tunnel_url="ws://203.0.113.10:38542/api/internal/worker-tunnel/w_ws1",
        tunnel_token="9999999999.deadbeef",
    )
    compile(script, "<colab-bootstrap>", "exec")
    assert "start_direct_tunnel_agent" in script

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="ws-test-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    acc_id = "a" * 24
    db.upsert_account(acc_id, "paid@example.com", acc_id)
    db.create_worker(
        worker_id="w_ws1",
        account_id=acc_id,
        session_name="qwen4-h100-ws1",
        requested_gpu="H100",
        max_concurrency=2,
        in_pool=True,
    )

    def forbidden_popen(*_args, **_kwargs):
        raise AssertionError("Direct WebSocket tunnel must not spawn CLI subprocess!")

    svc = PanelServices(cfg, db=db, vault=vault)
    svc.gateway = GatewayService(
        cfg,
        db,
        vault,
        svc.runtime,
        tunnel_hub=svc.tunnel_hub,
        popen_factory=forbidden_popen,
    )
    svc.runtime.mark_worker_ready_for_test("w_ws1")
    app = create_app(svc)

    with TestClient(app) as client:
        # 1. Invalid token must be rejected
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/api/internal/worker-tunnel/w_ws1?token=bad.token"):
                pass

        # 2. Valid token connects & services concurrent chat + monitor/policy RPCs
        tok = svc.tunnel_hub.issue_token("w_ws1")
        stop_agent = threading.Event()
        handled_reqs: list[str] = []

        with client.websocket_connect(f"/api/internal/worker-tunnel/w_ws1?token={tok}") as ws:
            ws.send_json({"type": "hello", "gpu": "NVIDIA H100 80GB", "parallel": 2})

            # Wait until hub registers connection
            for _ in range(40):
                if svc.tunnel_hub.is_connected("w_ws1"):
                    break
                time.sleep(0.02)
            assert svc.tunnel_hub.is_connected("w_ws1")

            def agent_loop() -> None:
                while not stop_agent.is_set():
                    try:
                        msg = ws.receive_json()
                    except Exception:
                        break
                    mtype = msg.get("type")
                    req_id = msg.get("id", "")
                    if mtype == "ping":
                        ws.send_json({"type": "pong", "ts": msg.get("ts")})
                    elif mtype == "monitor":
                        ws.send_json({
                            "type": "rpc_result",
                            "id": req_id,
                            "ok": True,
                            "data": {"gpu_name": "NVIDIA H100 80GB", "gpu_util_pct": 12, "vram_used_mb": 34000, "vram_total_mb": 81559, "temp_c": 42, "model_ready": True},
                        })
                    elif mtype == "policy":
                        ws.send_json({
                            "type": "rpc_result",
                            "id": req_id,
                            "ok": True,
                            "data": {"keep_alive": msg.get("keep_alive"), "idle_minutes": msg.get("idle_minutes")},
                        })
                    elif mtype == "chat":
                        handled_reqs.append(req_id)
                        body = msg.get("body") or {}
                        ws.send_json({"type": "status", "id": req_id, "code": 200})
                        if body.get("stream"):
                            chunk = b'data: {"choices":[{"delta":{"content":"fast-ws"}}]}'
                            ws.send_json({"type": "event", "id": req_id, "b64": base64.b64encode(chunk).decode()})
                            ws.send_json({"type": "event", "id": req_id, "b64": base64.b64encode(b"data: [DONE]").decode()})
                        else:
                            resp_bytes = json.dumps({"choices": [{"message": {"content": "ok-direct"}}]}).encode()
                            ws.send_json({"type": "body", "id": req_id, "b64": base64.b64encode(resp_bytes).decode()})
                        ws.send_json({"type": "done", "id": req_id})

            t = threading.Thread(target=agent_loop, daemon=True)
            t.start()

            svc.gateway.start()
            try:
                gw_url = f"http://127.0.0.1:{svc.gateway.bound_port}"
                key = vault.get_or_create_channel_key()
                headers = {"Authorization": f"Bearer {key}"}

                # Health reports direct worker & dynamic queue
                h = httpx.get(f"{gw_url}/health", timeout=5).json()
                assert h["ready_workers"] == 1
                assert h["direct_workers"] == 1
                assert h["total_capacity"] == 2

                # Two concurrent requests (1 non-stream + 1 SSE stream) over single WS with ZERO subprocesses
                def call_chat(stream: bool):
                    return httpx.post(
                        f"{gw_url}/v1/chat/completions",
                        headers=headers,
                        json={"model": cfg.model_alias, "messages": [{"role": "user", "content": "hi"}], "stream": stream},
                        timeout=10,
                    )

                with ThreadPoolExecutor(max_workers=2) as ex:
                    f1 = ex.submit(call_chat, False)
                    f2 = ex.submit(call_chat, True)
                    r1, r2 = f1.result(), f2.result()

                assert r1.status_code == 200
                assert r1.json()["choices"][0]["message"]["content"] == "ok-direct"
                assert r2.status_code == 200
                assert "fast-ws" in r2.text
                assert len(handled_reqs) == 2

                # Direct RPC monitor & policy sync (zero subprocess)
                mon = svc.runtime.probe_worker_telemetry("w_ws1")
                assert mon["telemetry"]["gpu_name"] == "NVIDIA H100 80GB"
                pol = svc.runtime.update_worker_policy("w_ws1", keep_alive=True)
                assert pol["synced_live"] is True
                assert "直连隧道" in pol["message"]
            finally:
                stop_agent.set()
                svc.gateway.stop()


def test_8gpu_cluster_orchestrator_spreading_and_account_proxy(tmp_path: Path) -> None:
    from unittest.mock import patch

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="cluster-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())

    # 4 paid accounts + 1 free account (0 CU)
    paid_ids = [f"{i}" * 24 for i in range(1, 5)]
    free_id = "9" * 24
    for idx, aid in enumerate(paid_ids):
        db.upsert_account(aid, f"paid{idx + 1}@example.com", aid)
        vault.save_grant(aid, b'{"token":"fake"}')
        db.record_sample(aid, 3000.0 - idx * 300.0, 0.0, 0, at=1000 + idx)
    db.upsert_account(free_id, "free@example.com", free_id)
    vault.save_grant(free_id, b'{"token":"fake"}')
    db.record_sample(free_id, 0.0, 0.0, 0, at=1005)

    svc = PanelServices(cfg, db=db, vault=vault)
    launched: list[dict[str, object]] = []

    def fake_hunt(account_id: str, **kwargs):
        wid = f"w_c{len(launched) + 1}"
        db.create_worker(
            worker_id=wid,
            account_id=account_id,
            session_name=f"qwen4-{kwargs['gpu'].lower()}-{wid}",
            requested_gpu=kwargs["gpu"],
            max_concurrency=kwargs.get("max_concurrency", 1),
            in_pool=True,
        )
        svc.runtime.mark_worker_ready_for_test(wid)
        launched.append({"account_id": account_id, **kwargs})
        return {"id": wid, "account_id": account_id, "phase": "ready"}

    app = create_app(svc)
    with patch.object(svc.runtime, "hunt_worker", side_effect=fake_hunt):
        with TestClient(app) as client:
            # 1. Enable 8-GPU cluster across 4 paid accounts (max_per_account=2)
            r = client.put(
                "/api/cluster",
                json={
                    "enabled": True,
                    "target_replicas": 8,
                    "max_per_account": 2,
                    "gpu_priority": ["A100", "H100"],
                    "max_concurrency": 2,
                },
            )
            assert r.status_code == 200
            body = r.json()
            assert body["cluster"]["enabled"] is True
            assert body["cluster"]["ready_replicas"] == 8
            assert body["cluster"]["eligible_accounts"] == 4
            assert body["pool"]["max_queue_size"] == 64  # 8 * 2 * 4 = 64 dynamic queue!

            # Verify even 2-per-account spreading & 0 launched on 0-CU free account
            assert len(launched) == 8
            counts: dict[str, int] = {}
            for item in launched:
                aid = str(item["account_id"])
                counts[aid] = counts.get(aid, 0) + 1
            assert free_id not in counts
            assert all(counts[aid] == 2 for aid in paid_ids)
            assert launched[0]["initial_delay_seconds"] == 0.0
            assert launched[1]["initial_delay_seconds"] == 2.5

            # 2. Stop cluster disables orchestrator cleanly
            r_stop = client.post("/api/cluster/stop", json={"cancel_hunts": True, "stop_workers": False})
            assert r_stop.status_code == 200
            assert r_stop.json()["cluster"]["enabled"] is False

            # 3. Per-account proxy validation & credential masking
            r_bad = client.put(f"/api/accounts/{paid_ids[0]}/proxy", json={"proxy_url": "ftp://bad"})
            assert r_bad.status_code == 400
            r_ok = client.put(
                f"/api/accounts/{paid_ids[0]}/proxy",
                json={"proxy_url": "http://user:supersecret@10.20.30.40:8080"},
            )
            assert r_ok.status_code == 200
            acc_info = r_ok.json()["account"]
            assert acc_info["has_proxy"] is True
            assert acc_info["proxy_masked"] == "http://***@10.20.30.40:8080"
            assert "supersecret" not in r_ok.text


def test_hot_reload_checkpoints_and_resumes_hunting_and_running_workers(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="hot-reload-key", use_wsl=False)
    db1 = PanelDatabase(cfg.db_path)
    vault1 = CredentialVault(tmp_path, store=MemorySecretStore())
    acc_id = "b" * 24
    db1.upsert_account(acc_id, "persist@example.com", acc_id)
    vault1.save_grant(acc_id, b'{"token":"fake"}')

    # Create 1 active hunting worker at attempt #7 and 1 ready running worker
    db1.create_worker(
        worker_id="w_hunt7",
        account_id=acc_id,
        session_name="qwen4-a100-hunt7",
        requested_gpu="A100",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=1,
        in_pool=True,
    )
    db1.update_worker_runtime_meta(
        "w_hunt7",
        desired_state="hunting",
        last_phase="hunting",
        hunt_interval_seconds=15,
        hunt_max_attempts=0,
        hunt_attempt=7,
    )
    db1.create_worker(
        worker_id="w_live1",
        account_id=acc_id,
        session_name="qwen4-h100-live1",
        requested_gpu="H100",
        idle_minutes=10,
        keep_alive=True,
        max_concurrency=2,
        in_pool=True,
    )

    svc1 = PanelServices(cfg, db=db1, vault=vault1)
    svc1.runtime.mark_worker_ready_for_test("w_live1")

    # 1. Trigger hot-reload endpoint & verify syntax check + checkpointing + no-cache headers
    app1 = create_app(svc1)
    with patch("colab_panel.runtime.subprocess.run") as mock_sub:
        mock_sub.return_value = MagicMock(returncode=1, stdout="HTTP 503")
        with TestClient(app1) as client1:
            r_idx = client1.get("/")
            assert r_idx.status_code == 200
            assert r_idx.headers.get("cache-control") == "no-cache"

            r_sys = client1.get("/api/system/status")
            assert r_sys.status_code == 200
            assert "persistent_tasks" in r_sys.json()

            r_rel = client1.post("/api/system/hot-reload", json={"drain_timeout_seconds": 1.0})
            assert r_rel.status_code == 200
            rel_data = r_rel.json()
            assert rel_data["ok"] is True
            assert rel_data["checked_files"] >= 10

    # Verify DB retained desired_state for both workers after reload checkpoint
    rec_hunt = db1.get_worker("w_hunt7")
    rec_live = db1.get_worker("w_live1")
    assert rec_hunt is not None and rec_hunt.desired_state == "hunting"
    assert rec_hunt.hunt_attempt >= 7
    assert rec_live is not None and rec_live.desired_state == "running"

    # 2. Simulate fresh process startup after os.execv against the SAME SQLite DB!
    db2 = PanelDatabase(cfg.db_path)
    svc2 = PanelServices(cfg, db=db2, vault=vault1)
    app2 = create_app(svc2)

    hunt_calls: list[int] = []

    def slow_503(*_args, **_kwargs):
        hunt_calls.append(1)
        time.sleep(0.05)
        return MagicMock(returncode=1, stdout="HTTP 503")

    with patch("colab_panel.runtime.subprocess.run", side_effect=slow_503):
        with TestClient(app2) as client2:
            # Wait briefly for resumed hunt loop to advance past saved attempt >= 7
            for _ in range(40):
                st_h = svc2.runtime.get_worker_status("w_hunt7")
                if st_h["hunt_attempt"] >= 8:
                    break
                time.sleep(0.05)
            st_h = svc2.runtime.get_worker_status("w_hunt7")
            assert st_h["hunting"] is True
            assert st_h["hunt_attempt"] >= 8  # Resumed right from checkpoint!

            # Running worker starts in "reconnecting", then instantly flips to "ready" on WS reconnect!
            tok = svc2.tunnel_hub.issue_token("w_live1")
            with client2.websocket_connect(f"/api/internal/worker-tunnel/w_live1?token={tok}") as ws:
                ws.send_json({"type": "hello", "gpu": "NVIDIA H100 80GB", "parallel": 2})
                for _ in range(40):
                    st_l = svc2.runtime.get_worker_status("w_live1")
                    if st_l["phase"] == "ready":
                        break
                    time.sleep(0.05)
                st_l = svc2.runtime.get_worker_status("w_live1")
                assert st_l["phase"] == "ready"
                assert st_l["actual_gpu"] == "NVIDIA H100 80GB"
                assert "无感续接" in st_l["message"]


def test_bootstrap_retries_transient_connection_lost_without_stopping_gpu(tmp_path: Path) -> None:
    import io
    from unittest.mock import MagicMock, patch

    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="retry-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    acc_id = "c" * 24
    db.upsert_account(acc_id, "a100@example.com", acc_id)
    rt = RuntimeManager(cfg, db)
    rt.FRESH_SESSION_WARMUP_SECONDS = 0.0
    rt.BOOTSTRAP_RETRY_BACKOFFS = (0.01, 0.01, 0.01, 0.01)

    stop_called: list[list[str]] = []
    exec_calls = 0

    def fake_run(cmd, **_kwargs):
        if "stop" in cmd:
            stop_called.append(list(cmd))
        return MagicMock(returncode=0, stdout="[colab] Session READY.\n")

    class FakeExecProc:
        def __init__(self, lines: list[str], rc: int) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("".join(lines))
            self._rc = rc

        def wait(self, timeout=None) -> int:
            return self._rc

    def fake_popen(cmd, **_kwargs):
        nonlocal exec_calls
        exec_calls += 1
        if exec_calls == 1:
            return FakeExecProc(["RuntimeError: Connection was lost.\n"], rc=1)
        return FakeExecProc(
            [
                "COLABPANEL_HARDWARE NVIDIA A100-SXM4-40GB, 40960 MiB\n",
                "COLABPANEL_STAGE preparing\n",
                "COLABPANEL_STAGE loading\n",
                'COLABPANEL_REPLY {"reply": "就绪"}\n',
                "COLABPANEL_STAGE ready\n",
                'COLABPANEL_MONITOR {"gpu_name": "NVIDIA A100-SXM4-40GB", "model_ready": true}\n',
            ],
            rc=0,
        )

    with (
        patch("colab_panel.runtime.subprocess.run", side_effect=fake_run),
        patch("colab_panel.runtime.subprocess.Popen", side_effect=fake_popen),
    ):
        w = rt.hunt_worker(acc_id, gpu="A100", interval_seconds=10, max_attempts=0)
        wid = w["id"]
        for _ in range(80):
            st = rt.get_worker_status(wid)
            if not st["busy"]:
                break
            time.sleep(0.02)

        st = rt.get_worker_status(wid)
        assert st["phase"] == "ready"
        assert "NVIDIA A100-SXM4-40GB" in (st["actual_gpu"] or "")
        assert exec_calls == 2
        assert stop_called == []
        assert any("自动重连继续部署" in line for line in st["logs"])


def test_tunnel_disconnect_auto_marks_idle_released_worker_stopped(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="disc-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    acc_id = "d" * 24
    db.upsert_account(acc_id, "idle@example.com", acc_id)
    db.create_worker(
        worker_id="w_idle1",
        account_id=acc_id,
        session_name="qwen4-a100-idle1",
        requested_gpu="A100",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=1,
        in_pool=True,
    )
    svc = PanelServices(cfg, db=db, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    svc.runtime.TUNNEL_DISCONNECT_GRACE_SECONDS = 0.05
    svc.runtime.mark_worker_ready_for_test("w_idle1")
    svc.runtime.record_tunnel_telemetry(
        "w_idle1",
        {"model_ready": True, "idle_status": {"keep_alive": False, "idle_minutes": 10.0, "remaining_seconds": 5.0}},
    )

    with patch(
        "colab_panel.runtime.subprocess.run",
        return_value=MagicMock(returncode=1, stdout="[colab] Session 'qwen4-a100-idle1' not found.\n"),
    ):
        svc.runtime.on_tunnel_disconnected("w_idle1")
        for _ in range(40):
            st = svc.runtime.get_worker_status("w_idle1")
            if st["phase"] == "stopped":
                break
            time.sleep(0.02)

    st = svc.runtime.get_worker_status("w_idle1")
    assert st["phase"] == "stopped"
    assert "自动释放" in st["message"]
    assert svc.runtime.get_ready_pool_workers() == []


def test_prefix_affinity_routing_kv_unified_and_default_model_config(tmp_path: Path) -> None:
    from colab_panel.gateway import WorkerPoolDispatcher, _compute_prefix_key
    from colab_panel.model_config import ModelConfigStore
    from colab_panel.notebook import build_remote_bootstrap_script

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="model-test-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    acc_id = "e" * 24
    db.upsert_account(acc_id, "multi@example.com", acc_id)
    db.create_worker(worker_id="w_p1", account_id=acc_id, session_name="qwen4-a100-p1", requested_gpu="A100", max_concurrency=1, in_pool=True)
    db.create_worker(worker_id="w_p2", account_id=acc_id, session_name="qwen4-a100-p2", requested_gpu="A100", max_concurrency=1, in_pool=True)

    svc = PanelServices(cfg, db=db, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    svc.runtime.mark_worker_ready_for_test("w_p1")
    svc.runtime.mark_worker_ready_for_test("w_p2")

    # 1. Multi-turn conversation sticks to the same GPU for KV prompt cache hits, spills over when busy
    disp = WorkerPoolDispatcher(svc.runtime)
    pkey = _compute_prefix_key([
        {"role": "system", "content": "You are a helpful assistant with a long persona."},
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Answer 1"},
        {"role": "user", "content": "Turn 2"},
    ])
    assert pkey is not None

    first = disp.acquire(prefix_key=pkey)
    disp.release(first.id, ok=True, status_code=200, latency_ms=100.0)
    second = disp.acquire(prefix_key=pkey)
    assert second.id == first.id  # Sticky hit instead of round-robin bounce!
    assert disp.snapshot_stats(db)["affinity_hits"] == 1

    # While `first` is busy (in_flight=1/1), another request with same prefix spills cleanly to the other GPU
    spill = disp.acquire(prefix_key=pkey)
    assert spill.id != first.id
    disp.release(second.id, ok=True, status_code=200, latency_ms=90.0)
    disp.release(spill.id, ok=True, status_code=200, latency_ms=110.0)

    # 2. Configurable default model API + validation + --kv-unified script generation
    app = create_app(svc)
    with TestClient(app) as client:
        r_bad = client.put("/api/model", json={"preset_id": "custom", "alias": "bad", "repo": "not-a-repo", "filename": "x.bin"})
        assert r_bad.status_code == 400

        r_ok = client.put(
            "/api/model",
            json={"preset_id": "qwen4-35b-a3b-official", "reasoning": "on", "reasoning_effort": "high"},
        )
        assert r_ok.status_code == 200
        active = r_ok.json()["model"]["active"]
        assert active["alias"] == "qwen4-35b-a3b"
        assert active["reasoning_effort"] == "high"
        assert client.get("/api/state").json()["model_alias"] == "qwen4-35b-a3b"

        boot = build_remote_bootstrap_script(
            requested_gpu="H100",
            idle_minutes=10,
            keep_alive=False,
            max_concurrency=2,
            model_profile=ModelConfigStore(db).get_profile(),
        )
        compile(boot, "<custom-model-boot>", "exec")
        assert '"QWEN_MODEL_ALIAS": \'qwen4-35b-a3b\'' in boot
        assert '"QWEN_REASONING_EFFORT": \'high\'' in boot
        assert "--kv-unified" in boot


def test_per_worker_heartbeat_catchup_on_reload_and_imminent_idle_skip(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="hb-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    acc_id = "f" * 24
    db.upsert_account(acc_id, "hb@example.com", acc_id)

    now = int(time.time())
    # Worker 1: stale kernel exec (400s ago), should immediately catch-up heartbeat on reconnect after reload!
    db.create_worker(
        worker_id="w_hb_stale",
        account_id=acc_id,
        session_name="qwen4-a100-hbstale",
        requested_gpu="A100",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=1,
        in_pool=True,
    )
    db.update_worker_runtime_meta(
        "w_hb_stale",
        desired_state="running",
        last_phase="ready",
        allocated_at=now - 500,
        ready_at=now - 420,
        last_kernel_exec_at=now - 400,
    )

    # Worker 2: stale kernel exec (400s ago), BUT remaining_seconds=40s -> must SKIP heartbeat to avoid racing idle release!
    db.create_worker(
        worker_id="w_hb_soon",
        account_id=acc_id,
        session_name="qwen4-a100-hbsoon",
        requested_gpu="A100",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=1,
        in_pool=True,
    )
    db.update_worker_runtime_meta(
        "w_hb_soon",
        desired_state="running",
        last_phase="ready",
        allocated_at=now - 500,
        ready_at=now - 420,
        last_kernel_exec_at=now - 400,
    )

    # Simulate fresh RuntimeManager hydrated after hot-reload
    rt = RuntimeManager(cfg, db)
    hb_calls: list[str] = []

    def fake_hb_run(cmd, **_kwargs):
        hb_calls.append(" ".join(cmd))
        return MagicMock(
            returncode=0,
            stdout='COLABPANEL_HEARTBEAT {"ready": true, "keep_alive": false, "deadline_in": 310.5}\n',
        )

    with patch("colab_panel.runtime.subprocess.run", side_effect=fake_hb_run):
        # 1. Reconnect on w_hb_stale triggers immediate catch-up heartbeat without waiting 6-8m!
        rt.on_tunnel_connected("w_hb_stale", gpu_name="NVIDIA A100-SXM4-40GB")
        for _ in range(50):
            st1 = rt.get_worker_status("w_hb_stale")
            if st1["last_heartbeat_at"] is not None:
                break
            time.sleep(0.02)

        st1 = rt.get_worker_status("w_hb_stale")
        assert st1["phase"] == "ready"
        assert st1["last_heartbeat_at"] is not None
        assert st1["last_kernel_exec_at"] >= now
        assert db.get_worker("w_hb_stale").last_kernel_exec_at >= now
        assert any("热更续接补发" in line and "310.5s" in line for line in st1["logs"])
        assert len(hb_calls) == 1

        # 2. w_hb_soon becomes ready with remaining_seconds=40s -> _run_heartbeat_tick MUST skip it
        rt.mark_worker_ready_for_test("w_hb_soon")
        with rt._lock:
            rt._states["w_hb_soon"].last_kernel_exec_at = now - 400
        rt.record_tunnel_telemetry(
            "w_hb_soon",
            {"model_ready": True, "idle_status": {"keep_alive": False, "idle_minutes": 10.0, "remaining_seconds": 40.0}},
        )
        dispatched = rt._run_heartbeat_tick(now=now)
        assert "w_hb_soon" not in dispatched
        assert len(hb_calls) == 1


def test_idle_release_silent_cell_does_not_reset_deadline_even_with_concurrent_activity() -> None:
    import types

    from colab_panel.notebook import IDLE_GUARD_PY

    # Compile & load IdleRelease in an isolated namespace with a stub google.colab.runtime
    stub_google = types.ModuleType("google")
    stub_colab = types.ModuleType("google.colab")
    stub_runtime = types.ModuleType("google.colab.runtime")
    stub_runtime.unassign = lambda: None
    stub_colab.runtime = stub_runtime
    stub_google.colab = stub_colab

    ns: dict[str, Any] = {}
    import sys

    prev = {k: sys.modules.get(k) for k in ("google", "google.colab", "google.colab.runtime")}
    sys.modules["google"] = stub_google
    sys.modules["google.colab"] = stub_colab
    sys.modules["google.colab.runtime"] = stub_runtime
    try:
        exec(compile(IDLE_GUARD_PY, "<idle-guard>", "exec"), ns)
    finally:
        for k, v in prev.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    IdleRelease = ns["IdleRelease"]
    guard = IdleRelease(600, lambda: None, keep_alive=False)
    try:
        # 1. Pure silent heartbeat cell must NOT extend deadline
        orig_deadline = time.monotonic() + 200.0
        with guard.lock:
            guard.deadline = orig_deadline
        guard.begin_cell()
        guard.mark_silent_cell()
        guard.end_cell()
        assert abs(guard.deadline - orig_deadline) < 0.05

        # 2. Overlapping direct-WS activity() finishing BEFORE silent cell ends must keep inference's reset & not leak flag
        with guard.lock:
            guard.deadline = time.monotonic() + 100.0
        guard.begin()  # direct-WS inference starts
        guard.begin_cell()  # heartbeat cell starts
        guard.mark_silent_cell()
        t_inf_end = time.monotonic()
        guard.end()  # direct-WS inference finishes -> resets deadline to ~t_inf_end + 600
        dl_after_inf = guard.deadline
        assert dl_after_inf >= t_inf_end + 599.0
        time.sleep(0.05)
        guard.end_cell()  # silent cell finishes -> must NOT move deadline further forward
        assert abs(guard.deadline - dl_after_inf) < 0.01

        # 3. colab-cli hidden os.chdir('/content') preamble cell must auto-mark silent and NOT reset deadline
        preamble_dl = time.monotonic() + 180.0
        with guard.lock:
            guard.deadline = preamble_dl
        guard.begin_cell(types.SimpleNamespace(raw_cell="import os, warnings; os.makedirs('/content', exist_ok=True); os.chdir('/content')"))
        guard.end_cell()
        assert abs(guard.deadline - preamble_dl) < 0.05

        # 4. Self-healing heartbeat script detaches legacy IPython cell hooks, restores active=0 & clamps deadline
        from colab_panel.notebook import build_heartbeat_script

        fake_events = types.SimpleNamespace(callbacks={"pre_run_cell": [guard.begin_cell], "post_run_cell": [guard.end_cell]})
        hb_ns = {"qwen_idle": guard, "get_ipython": lambda: types.SimpleNamespace(events=fake_events)}
        # Simulate colab-cli preamble having just bumped deadline to +600s and pre_run_cell having incremented active to 1
        with guard.lock:
            guard.deadline = time.monotonic() + 599.9
            guard.active = 1
        hb_code = build_heartbeat_script(restore_remaining_seconds=215.0)
        exec(compile(hb_code, "<hb-self-heal>", "exec"), hb_ns)
        assert fake_events.callbacks["pre_run_cell"] == []
        assert fake_events.callbacks["post_run_cell"] == []
        assert guard.active == 0
        rem_after = guard.deadline - time.monotonic()
        assert 210.0 <= rem_after <= 216.0
    finally:
        with guard.lock:
            guard.keep_alive = True
            guard.lock.notify_all()


def test_tunnel_disconnect_logs_diagnostic_status_rem_sec_and_hb_age(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="diag-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    acc_id = "9" * 24
    db.upsert_account(acc_id, "diag@example.com", acc_id)
    db.create_worker(
        worker_id="w_diag1",
        account_id=acc_id,
        session_name="qwen4-a100-diag1",
        requested_gpu="A100",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=1,
        in_pool=True,
    )
    rt = RuntimeManager(cfg, db)
    rt.TUNNEL_DISCONNECT_GRACE_SECONDS = 0.02
    rt.mark_worker_ready_for_test("w_diag1")
    with rt._lock:
        rt._states["w_diag1"].last_kernel_exec_at = int(time.time()) - 120
    rt.record_tunnel_telemetry(
        "w_diag1",
        {"model_ready": True, "idle_status": {"keep_alive": False, "idle_minutes": 10.0, "remaining_seconds": 480.0}},
    )

    with patch(
        "colab_panel.runtime.subprocess.run",
        return_value=MagicMock(returncode=1, stdout="[colab] Session 'qwen4-a100-diag1' not found.\n"),
    ):
        rt.on_tunnel_disconnected("w_diag1")
        for _ in range(50):
            st = rt.get_worker_status("w_diag1")
            if st["phase"] == "offline":
                break
            time.sleep(0.02)

    st = rt.get_worker_status("w_diag1")
    assert st["phase"] == "offline"
    diag_logs = [line for line in st["logs"] if "隧道断连核验" in line]
    assert len(diag_logs) == 1
    assert "rc=1" in diag_logs[0]
    assert "not found" in diag_logs[0]
    assert "rem_sec=480.0" in diag_logs[0]
    assert "hb_age=" in diag_logs[0]


def test_heterogeneous_qwen4_and_laya_pool_routing_and_new_api_adapter(tmp_path: Path) -> None:
    import base64
    from unittest.mock import patch

    import httpx

    from colab_panel.model_config import ModelConfigStore
    from colab_panel.notebook import build_remote_bootstrap_script

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="laya-pool-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    acc_id = "7" * 24
    db.upsert_account(acc_id, "multi-model@example.com", acc_id)
    vault.save_grant(acc_id, b'{"token":"fake"}')

    # 1. Verify Laya bootstrap script compiles cleanly & targets T4 CUDA laya-serve
    mstore = ModelConfigStore(db)
    laya_profile = mstore.resolve_profile_for_launch(model_preset="auto", gpu="T4")
    assert laya_profile.engine == "laya"
    assert laya_profile.alias == "laya"
    laya_boot = build_remote_bootstrap_script(
        requested_gpu="T4",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=2,
        tunnel_url="ws://203.0.113.10:38542/api/internal/worker-tunnel/w_laya1",
        tunnel_token="9999999999.deadbeef",
        model_profile=laya_profile,
    )
    compile(laya_boot, "<laya-bootstrap>", "exec")
    assert "laya-serve" in laya_boot
    assert "/v1/systemone" in laya_boot
    assert "begin_cell" in laya_boot
    assert "HTTPAdapter" in laya_boot

    # 2. Verify launch_worker snapshots model profile & smart concurrency (T4 Laya 2-replica=12) onto worker at launch/hunt time
    svc = PanelServices(cfg, db=db, vault=vault)
    with patch.object(svc.runtime, "_begin_start_worker", side_effect=lambda rec, **_kw: {"id": rec.id, "engine": rec.engine, "model_alias": rec.model_alias}):
        snap_t4 = svc.runtime.hunt_worker(acc_id, gpu="T4", model_preset="auto")
        assert snap_t4["engine"] == "laya"
        assert snap_t4["model_alias"] == "laya"
        rec_t4 = db.get_worker(snap_t4["id"])
        assert rec_t4 is not None and rec_t4.session_name.startswith("laya-t4-")
        assert rec_t4.engine == "laya" and rec_t4.model_alias == "laya"
        assert rec_t4.max_concurrency == 12
        # Changing global LLM default later must NOT affect already-snapshotted Laya worker!
        mstore.save_profile({"preset_id": "qwen4-35b-a3b-official"})
        assert mstore.profile_from_json(rec_t4.model_profile_json).engine == "laya"
        # Restore default alias for gateway test below
        mstore.save_profile({"preset_id": "qwen4-ja-fixed"})
        db.delete_worker(rec_t4.id)

    # 3. Create 1 A100 (qwen4-ja-fixed) + 1 T4 (laya) in the same pool with direct WS tunnels
    db.create_worker(
        worker_id="w_qwen1",
        account_id=acc_id,
        session_name="qwen4-a100-qwen1",
        requested_gpu="A100",
        max_concurrency=1,
        in_pool=True,
        engine="llama_cpp",
        model_alias="qwen4-ja-fixed",
    )
    db.create_worker(
        worker_id="w_laya1",
        account_id=acc_id,
        session_name="laya-t4-laya1",
        requested_gpu="T4",
        max_concurrency=2,
        in_pool=True,
        engine="laya",
        model_alias="laya",
    )
    svc = PanelServices(cfg, db=db, vault=vault)
    svc.runtime.mark_worker_ready_for_test("w_qwen1")
    svc.runtime.mark_worker_ready_for_test("w_laya1")
    app = create_app(svc)

    qwen_seen: list[dict[str, Any]] = []
    laya_seen: list[dict[str, Any]] = []

    with TestClient(app) as client:
        tok_q = svc.tunnel_hub.issue_token("w_qwen1")
        tok_l = svc.tunnel_hub.issue_token("w_laya1")
        stop_ev = threading.Event()

        with (
            client.websocket_connect(f"/api/internal/worker-tunnel/w_qwen1?token={tok_q}") as ws_q,
            client.websocket_connect(f"/api/internal/worker-tunnel/w_laya1?token={tok_l}") as ws_l,
        ):
            ws_q.send_json({"type": "hello", "gpu": "NVIDIA A100-SXM4-40GB", "parallel": 1})
            ws_l.send_json({"type": "hello", "gpu": "Tesla T4", "parallel": 2})
            for _ in range(40):
                if svc.tunnel_hub.is_connected("w_qwen1") and svc.tunnel_hub.is_connected("w_laya1"):
                    break
                time.sleep(0.02)
            assert svc.tunnel_hub.is_connected("w_qwen1") and svc.tunnel_hub.is_connected("w_laya1")

            def loop_qwen() -> None:
                while not stop_ev.is_set():
                    try:
                        msg = ws_q.receive_json()
                    except Exception:
                        break
                    if msg.get("type") == "chat":
                        qwen_seen.append(msg.get("body") or {})
                        rid = msg["id"]
                        ws_q.send_json({"type": "status", "id": rid, "code": 200})
                        raw = json.dumps({"choices": [{"message": {"content": "from-qwen4"}}]}).encode()
                        ws_q.send_json({"type": "body", "id": rid, "b64": base64.b64encode(raw).decode()})
                        ws_q.send_json({"type": "done", "id": rid})

            def loop_laya() -> None:
                while not stop_ev.is_set():
                    try:
                        msg = ws_l.receive_json()
                    except Exception:
                        break
                    if msg.get("type") == "systemone":
                        laya_seen.append(msg.get("body") or {})
                        rid = msg["id"]
                        ws_l.send_json({"type": "status", "id": rid, "code": 200})
                        raw = json.dumps({
                            "answers": {"department": {"choice": "billing", "noul": 0.98}},
                            "routing": {"model": "vega-u", "latency_ms": 28.5},
                        }).encode()
                        ws_l.send_json({"type": "body", "id": rid, "b64": base64.b64encode(raw).decode()})
                        ws_l.send_json({"type": "done", "id": rid})

            threading.Thread(target=loop_qwen, daemon=True).start()
            threading.Thread(target=loop_laya, daemon=True).start()

            svc.gateway.start()
            try:
                gw = f"http://127.0.0.1:{svc.gateway.bound_port}"
                hdr = {"Authorization": f"Bearer {vault.get_or_create_channel_key()}"}

                # /v1/models advertises BOTH qwen4-ja-fixed and laya
                models_resp = httpx.get(f"{gw}/v1/models", headers=hdr, timeout=5).json()
                model_ids = [m["id"] for m in models_resp["data"]]
                assert "qwen4-ja-fixed" in model_ids and "laya" in model_ids

                # /health reports per-model ready counts
                health = httpx.get(f"{gw}/health", timeout=5).json()
                assert health["ready_by_model"] == {"qwen4-ja-fixed": 1, "laya": 1}

                # A) Chat request for qwen4-ja-fixed hits ONLY A100 Qwen4
                r_q = httpx.post(
                    f"{gw}/v1/chat/completions",
                    headers=hdr,
                    json={"model": "qwen4-ja-fixed", "messages": [{"role": "user", "content": "hello"}]},
                    timeout=10,
                )
                assert r_q.status_code == 200
                assert r_q.json()["choices"][0]["message"]["content"] == "from-qwen4"
                assert len(qwen_seen) == 1 and len(laya_seen) == 0

                # B) new-api style structured JSON chat request for model="laya" routes ONLY to T4 Laya!
                sys1_payload = {
                    "state": {"ticket": "Charged twice, please refund"},
                    "questions": {"department": {"type": "choice", "criteria": {"billing": "refunds", "tech": "bugs"}}},
                }
                r_l_json = httpx.post(
                    f"{gw}/v1/chat/completions",
                    headers=hdr,
                    json={"model": "laya", "messages": [{"role": "user", "content": json.dumps(sys1_payload)}]},
                    timeout=10,
                )
                assert r_l_json.status_code == 200
                content_obj = json.loads(r_l_json.json()["choices"][0]["message"]["content"])
                assert content_obj["answers"]["department"]["choice"] == "billing"
                assert laya_seen[-1]["state"]["ticket"] == "Charged twice, please refund"

                # C) new-api plain-text channel test ("hi") with stream=True also succeeds cleanly!
                r_l_sse = httpx.post(
                    f"{gw}/v1/chat/completions",
                    headers=hdr,
                    json={"model": "laya", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    timeout=10,
                )
                assert r_l_sse.status_code == 200
                assert "billing" in r_l_sse.text and "data: [DONE]" in r_l_sse.text

                # D) Native POST /v1/systemone returns raw Laya JSON directly
                r_nat = httpx.post(f"{gw}/v1/systemone", headers=hdr, json=sys1_payload, timeout=10)
                assert r_nat.status_code == 200
                assert r_nat.json()["routing"]["model"] == "vega-u"
                assert len(qwen_seen) == 1 and len(laya_seen) == 3
            finally:
                stop_ev.set()
                svc.gateway.stop()


def test_binary_tunnel_tts_and_flashhead_avatar_streaming_gateway(tmp_path: Path) -> None:
    import base64

    import httpx

    from colab_panel.model_config import ModelConfigStore
    from colab_panel.notebook import build_remote_bootstrap_script

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="mm-pool-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    acc_id = "8" * 24
    db.upsert_account(acc_id, "multimodal@example.com", acc_id)
    vault.save_grant(acc_id, b'{"token":"fake"}')

    # 1. Compile-check both new Colab bootstrap scripts (VoxCPM2 TTS & SoulX-FlashHead Pro/Lite)
    mstore = ModelConfigStore(db)
    tts_prof = mstore.resolve_profile_for_launch(model_preset="voxcpm2-2b", gpu="L4")
    fh_pro_prof = mstore.resolve_profile_for_launch(model_preset="flashhead-pro", gpu="H100")
    fh_lite_prof = mstore.resolve_profile_for_launch(model_preset="flashhead-lite", gpu="H100")
    assert tts_prof.engine == "tts" and fh_pro_prof.engine == "flashhead" and fh_lite_prof.engine == "flashhead"

    for prof, gpu in ((tts_prof, "L4"), (fh_pro_prof, "H100"), (fh_lite_prof, "H100")):
        code = build_remote_bootstrap_script(
            requested_gpu=gpu,
            idle_minutes=10,
            keep_alive=False,
            max_concurrency=2,
            tunnel_url="ws://203.0.113.10:38542/api/internal/worker-tunnel/w_mm",
            tunnel_token="9999999999.deadbeef",
            model_profile=prof,
        )
        compile(code, f"<boot-{prof.preset_id}>", "exec")
    assert 'env["FLASHHEAD_LOSSY_ACCEL"] = "1"' in build_remote_bootstrap_script(
        requested_gpu="H100", idle_minutes=10, keep_alive=False, model_profile=fh_pro_prof
    )

    # 2. Spin up 1 TTS worker + 1 FlashHead H100 worker and stream pure binary opcode 0x2 frames end-to-end
    db.create_worker(
        worker_id="w_tts1",
        account_id=acc_id,
        session_name="tts-l4-tts1",
        requested_gpu="L4",
        max_concurrency=4,
        in_pool=True,
        engine="tts",
        model_alias="voxcpm2",
    )
    db.create_worker(
        worker_id="w_fh1",
        account_id=acc_id,
        session_name="avatar-h100-fh1",
        requested_gpu="H100",
        max_concurrency=2,
        in_pool=True,
        engine="flashhead",
        model_alias="flashhead-pro",
    )
    svc = PanelServices(cfg, db=db, vault=vault)
    svc.runtime.mark_worker_ready_for_test("w_tts1")
    svc.runtime.mark_worker_ready_for_test("w_fh1")
    app = create_app(svc)

    received_avatar_audio: list[bytes] = []

    with TestClient(app) as client:
        tok_tts = svc.tunnel_hub.issue_token("w_tts1")
        tok_fh = svc.tunnel_hub.issue_token("w_fh1")
        stop_ev = threading.Event()

        with (
            client.websocket_connect(f"/api/internal/worker-tunnel/w_tts1?token={tok_tts}") as ws_tts,
            client.websocket_connect(f"/api/internal/worker-tunnel/w_fh1?token={tok_fh}") as ws_fh,
        ):
            ws_tts.send_json({"type": "hello", "gpu": "NVIDIA L4", "parallel": 4})
            ws_fh.send_json({"type": "hello", "gpu": "NVIDIA H100 80GB HBM3", "parallel": 2})
            for _ in range(40):
                if svc.tunnel_hub.is_connected("w_tts1") and svc.tunnel_hub.is_connected("w_fh1"):
                    break
                time.sleep(0.02)

            def loop_tts() -> None:
                while not stop_ev.is_set():
                    try:
                        msg = ws_tts.receive_json()
                    except Exception:
                        break
                    if msg.get("type") == "tts":
                        rid = msg["id"]
                        hdr16 = rid.encode("ascii")[:16].ljust(16, b" ")
                        ws_tts.send_json({
                            "type": "status",
                            "id": rid,
                            "code": 200,
                            "headers": {"Content-Type": "audio/pcm", "X-Sample-Rate": "16000"},
                        })
                        ws_tts.send_bytes(hdr16 + b"\x01" + b"\x01\x02\x03\x04")
                        ws_tts.send_bytes(hdr16 + b"\x01" + b"\x05\x06\x07\x08")
                        ws_tts.send_json({"type": "done", "id": rid})

            def loop_fh() -> None:
                pending_meta: dict[str, dict[str, Any]] = {}
                while not stop_ev.is_set():
                    try:
                        ev = ws_fh.receive()
                    except Exception:
                        break
                    if ev.get("type") == "websocket.disconnect":
                        break
                    if ev.get("bytes") is not None:
                        raw = ev["bytes"]
                        rid = raw[:16].decode("ascii").strip()
                        audio = raw[17:]
                        received_avatar_audio.append(audio)
                        _meta = pending_meta.pop(rid, {})
                        hdr16 = rid.encode("ascii")[:16].ljust(16, b" ")
                        ws_fh.send_json({
                            "type": "status",
                            "id": rid,
                            "code": 200,
                            "headers": {"Content-Type": "video/mp4", "X-Avatar-FPS": "25", "X-Render-FPS": "29.4"},
                        })
                        ws_fh.send_bytes(hdr16 + b"\x01" + b"FAKE_FMP4_HEAD_")
                        ws_fh.send_bytes(hdr16 + b"\x01" + f"AVATAR={_meta.get('avatar_id')}".encode())
                        ws_fh.send_json({"type": "done", "id": rid})
                    elif ev.get("text") is not None:
                        msg = json.loads(ev["text"])
                        if msg.get("type") == "avatar":
                            rid = msg["id"]
                            if msg.get("has_binary"):
                                pending_meta[rid] = msg.get("body") or {}
                            else:
                                hdr16 = rid.encode("ascii")[:16].ljust(16, b" ")
                                ws_fh.send_json({"type": "status", "id": rid, "code": 200})
                                resp_b = json.dumps({"ok": True, "avatar_id": (msg.get("body") or {}).get("avatar_id")}).encode()
                                ws_fh.send_bytes(hdr16 + b"\x02" + resp_b)
                                ws_fh.send_json({"type": "done", "id": rid})

            threading.Thread(target=loop_tts, daemon=True).start()
            threading.Thread(target=loop_fh, daemon=True).start()

            svc.gateway.start()
            try:
                gw = f"http://127.0.0.1:{svc.gateway.bound_port}"
                hdr = {"Authorization": f"Bearer {vault.get_or_create_channel_key()}"}

                # A) Streaming binary TTS (/v1/audio/speech)
                r_tts = httpx.post(
                    f"{gw}/v1/audio/speech",
                    headers=hdr,
                    json={"model": "voxcpm2", "input": "晚上好，欢迎来到直播间！", "sample_rate": 16000},
                    timeout=10,
                )
                assert r_tts.status_code == 200
                assert r_tts.headers.get("x-sample-rate") == "16000"
                assert r_tts.content == b"\x01\x02\x03\x04\x05\x06\x07\x08"

                # B) Avatar portrait prepare (/v1/avatar/prepare)
                r_prep = httpx.post(
                    f"{gw}/v1/avatar/prepare",
                    headers={**hdr, "X-Session-Key": "room_douyin"},
                    json={"avatar_id": "kimono_01", "image_b64": base64.b64encode(b"PNG_BYTES").decode()},
                    timeout=10,
                )
                assert r_prep.status_code == 200
                assert r_prep.json()["avatar_id"] == "kimono_01"

                # C) Zero-copy binary audio -> streaming video (/v1/avatar/render)
                meta_hdr = base64.b64encode(json.dumps({"avatar_id": "kimono_01", "fps": 25}).encode()).decode()
                r_av = httpx.post(
                    f"{gw}/v1/avatar/render",
                    headers={**hdr, "Content-Type": "application/octet-stream", "X-Avatar-Meta": meta_hdr, "X-Session-Key": "room_douyin"},
                    content=r_tts.content,
                    timeout=10,
                )
                assert r_av.status_code == 200
                assert r_av.headers.get("x-render-fps") == "29.4"
                assert r_av.content == b"FAKE_FMP4_HEAD_AVATAR=kimono_01"
                assert received_avatar_audio == [b"\x01\x02\x03\x04\x05\x06\x07\x08"]

                # D) Verify panel-port /v1/* pass-through works identically for remote clients with Channel Key
                rp_health = client.get("/v1/health")
                assert rp_health.status_code == 200
                assert rp_health.json()["ready_workers"] == 2
                rp_tts = client.post(
                    "/v1/audio/speech",
                    headers=hdr,
                    json={"model": "voxcpm2", "input": "直连面板端口代理测试", "sample_rate": 16000},
                )
                assert rp_tts.status_code == 200
                assert rp_tts.content == b"\x01\x02\x03\x04\x05\x06\x07\x08"
            finally:
                stop_ev.set()
                svc.gateway.stop()


def test_multi_gpu_laya_defaults_multi_replica_script_and_burst_queue(tmp_path: Path) -> None:
    from colab_panel.gateway import WorkerPoolDispatcher
    from colab_panel.model_config import recommended_concurrency_for, recommended_laya_replicas_for
    from colab_panel.notebook import build_laya_bootstrap_script

    # 1. Per-GPU tuned defaults for Laya & LLM
    assert recommended_laya_replicas_for("T4") == 2
    assert recommended_laya_replicas_for("L4") == 3
    assert recommended_laya_replicas_for("G4") == 6
    assert recommended_laya_replicas_for("A100") == 4
    assert recommended_laya_replicas_for("A100", vram_mib=81920) == 6
    assert recommended_laya_replicas_for("H100") == 6

    assert recommended_concurrency_for("T4", "laya") == 12
    assert recommended_concurrency_for("L4", "laya") == 18
    assert recommended_concurrency_for("G4", "laya") == 32
    assert recommended_concurrency_for("A100", "laya") == 24
    assert recommended_concurrency_for("H100", "laya") == 32
    assert recommended_concurrency_for("L4", "llama_cpp") == 2
    assert recommended_concurrency_for("G4", "llama_cpp") == 6

    # 2. Generated Laya bootstrap script compiles cleanly with VRAM-adaptive multi-replica & multi-port tunnel
    script = build_laya_bootstrap_script(
        requested_gpu="T4",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=12,
        tunnel_url="ws://127.0.0.1:38542/api/internal/worker-tunnel/w_laya1",
        tunnel_token="9999999999.deadbeef",
    )
    compile(script, "<laya-multi-replica-boot>", "exec")
    assert "local_bases=local_bases" in script
    assert "_pick_target()" in script
    assert "laya_replicas = 6" in script
    assert "laya_replicas = 2" in script

    # 3. DB & gateway accept concurrency up to 32 and Laya uses deep burst queue (>=128) to avoid 96-burst 429s
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="laya-opt-key", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    acc_id = "e" * 24
    db.upsert_account(acc_id, "laya@example.com", acc_id)
    w = db.create_worker(
        worker_id="w_laya_h100",
        account_id=acc_id,
        session_name="laya-h100-opt",
        requested_gpu="H100",
        max_concurrency=32,
        in_pool=True,
        engine="laya",
        model_alias="laya",
    )
    assert w.max_concurrency == 32
    rt = RuntimeManager(cfg, db)
    disp = WorkerPoolDispatcher(rt)
    assert disp._effective_max_queue(12, engine="laya") == 192
    assert disp._effective_max_queue(6, engine="laya") == 128
    assert disp._effective_max_queue(6, engine="llama_cpp") == 32


def test_exclusive_worker_leases_api_isolation_zero_leakage_and_ssh_tcp_tunnel(tmp_path: Path) -> None:
    import socket
    from unittest.mock import patch

    import httpx

    from colab_panel.model_config import ModelConfigStore
    from colab_panel.notebook import build_remote_bootstrap_script

    _write_fake_oauth_files(tmp_path)
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, master_key="lease-test-key", access_key="admin-secret-123", use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    acc_id = "f" * 24
    db.upsert_account(acc_id, "secret-owner@gmail.com", acc_id)
    db.record_sample(acc_id, 2888.5, 11.2, 2, at=1000)

    # 1. Verify ssh-dev bootstrap script compiles cleanly
    ssh_profile = ModelConfigStore(db).resolve_profile_for_launch(model_preset="ssh-dev", gpu="H100")
    assert ssh_profile.engine == "ssh"
    ssh_boot = build_remote_bootstrap_script(
        requested_gpu="H100",
        idle_minutes=30,
        keep_alive=False,
        tunnel_url="ws://127.0.0.1:38542/api/internal/worker-tunnel/w_ssh1",
        tunnel_token="9999999999.deadbeef",
        model_profile=ssh_profile,
    )
    compile(ssh_boot, "<ssh-dev-boot>", "exec")
    assert "sshd" in ssh_boot and "tcp_open" in ssh_boot and "ssh_set_cred" in ssh_boot

    # Create 3 workers: w_pool (public), w_h100_a (to be API-leased), w_ssh1 (to be SSH-leased)
    db.create_worker(
        worker_id="w_pool",
        account_id=acc_id,
        session_name="qwen4-a100-pool",
        requested_gpu="A100",
        max_concurrency=2,
        in_pool=True,
        engine="llama_cpp",
        model_alias="qwen4-ja-fixed",
    )
    db.create_worker(
        worker_id="w_h100_a",
        account_id=acc_id,
        session_name="qwen4-h100-a",
        requested_gpu="H100",
        max_concurrency=4,
        in_pool=True,
        engine="llama_cpp",
        model_alias="qwen4-35b-a3b",
    )
    db.create_worker(
        worker_id="w_ssh1",
        account_id=acc_id,
        session_name="ssh-h100-1",
        requested_gpu="H100",
        max_concurrency=1,
        in_pool=False,
        engine="ssh",
        model_alias="ssh-dev",
    )

    svc = PanelServices(cfg, db=db, vault=vault)
    svc.runtime.mark_worker_ready_for_test("w_pool")
    svc.runtime.mark_worker_ready_for_test("w_h100_a")
    svc.runtime.mark_worker_ready_for_test("w_ssh1")
    app = create_app(svc)

    with TestClient(app) as client:
        # Admin logs in
        assert client.post("/api/auth/login", json={"access_key": "admin-secret-123"}).status_code == 200

        # 2. Create exclusive API lease for 组员A on w_h100_a
        r_lease = client.post(
            "/api/workers/w_h100_a/lease",
            json={"assignee_name": "组员A", "lease_type": "api", "duration_hours": 4, "exclusive": True, "allow_stop": False},
        )
        assert r_lease.status_code == 200
        ldata = r_lease.json()
        lease_id = ldata["lease"]["id"]
        share_key = ldata["credentials"]["api_key"]
        share_token = ldata["credentials"]["share_url"].rsplit("/", 1)[-1]
        assert share_key.startswith("sk-share-")
        assert db.get_worker("w_h100_a").in_pool is False  # Automatically removed from public pool!

        # 3. Public share page & status API require NO admin cookie and leak ZERO admin/account secrets
        anon = TestClient(app)
        assert anon.get(f"/s/{share_token}").status_code == 200
        r_sh = anon.get(f"/api/share/{share_token}")
        assert r_sh.status_code == 200
        sh_text = r_sh.text
        assert "组员A" in sh_text
        assert "secret-owner@gmail.com" not in sh_text
        assert "2888" not in sh_text
        assert "w_pool" not in sh_text
        assert acc_id not in sh_text
        # allow_stop=False must be enforced
        assert anon.post(f"/api/share/{share_token}/stop").status_code == 403

        # 4. Gateway strictly pins sk-share-... to w_h100_a (never hits w_pool, even when w_h100_a is offline!)
        tok_a = svc.tunnel_hub.issue_token("w_h100_a")
        stop_ev = threading.Event()
        seen_on_a: list[str] = []

        with client.websocket_connect(f"/api/internal/worker-tunnel/w_h100_a?token={tok_a}") as ws_a:
            ws_a.send_json({"type": "hello", "gpu": "NVIDIA H100 80GB", "parallel": 4})
            for _ in range(40):
                if svc.tunnel_hub.is_connected("w_h100_a"):
                    break
                time.sleep(0.02)

            def loop_a() -> None:
                while not stop_ev.is_set():
                    try:
                        msg = ws_a.receive_json()
                    except Exception:
                        break
                    if msg.get("type") == "chat":
                        seen_on_a.append(msg["id"])
                        ws_a.send_json({"type": "status", "id": msg["id"], "code": 200})
                        body = json.dumps({"choices": [{"message": {"content": "from-h100-a"}}]}).encode()
                        ws_a.send_json({"type": "body", "id": msg["id"], "b64": base64.b64encode(body).decode()})
                        ws_a.send_json({"type": "done", "id": msg["id"]})

            threading.Thread(target=loop_a, daemon=True).start()
            svc.gateway.start()
            try:
                gw = f"http://127.0.0.1:{svc.gateway.bound_port}"
                # /v1/models with share key only lists w_h100_a's model
                rm = httpx.get(f"{gw}/v1/models", headers={"Authorization": f"Bearer {share_key}"}, timeout=5)
                assert rm.status_code == 200
                assert [m["id"] for m in rm.json()["data"]] == ["qwen4-35b-a3b"]

                # Chat routes strictly to w_h100_a
                rc = httpx.post(
                    f"{gw}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {share_key}"},
                    json={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=10,
                )
                assert rc.status_code == 200
                assert rc.json()["choices"][0]["message"]["content"] == "from-h100-a"
                assert len(seen_on_a) == 1
                assert db.get_lease(lease_id).served_requests == 1

                # Revoking lease immediately invalidates both API key (401) and share page (404)
                assert client.delete(f"/api/leases/{lease_id}?return_to_pool=true").status_code == 200
                assert db.get_worker("w_h100_a").in_pool is True
                assert httpx.get(f"{gw}/v1/models", headers={"Authorization": f"Bearer {share_key}"}, timeout=5).status_code == 401
                assert anon.get(f"/api/share/{share_token}").status_code == 404
            finally:
                stop_ev.set()
                svc.gateway.stop()

        # 5. SSH dev-box lease opens real TCP forwarder, pushes ssh_set_cred RPC, and proxies raw TCP bytes over WS!
        tok_s = svc.tunnel_hub.issue_token("w_ssh1")
        stop_s = threading.Event()
        cred_rpcs: list[dict[str, Any]] = []

        with client.websocket_connect(f"/api/internal/worker-tunnel/w_ssh1?token={tok_s}") as ws_s:
            ws_s.send_json({"type": "hello", "gpu": "NVIDIA H100 80GB", "parallel": 4})
            for _ in range(40):
                if svc.tunnel_hub.is_connected("w_ssh1"):
                    break
                time.sleep(0.02)

            def loop_s() -> None:
                while not stop_s.is_set():
                    try:
                        ev = ws_s.receive()
                    except Exception:
                        break
                    if ev.get("bytes"):
                        raw = ev["bytes"]
                        sid = raw[:16].decode("ascii").strip()
                        # Echo SSH banner/payload back with kind=3
                        ws_s.send_bytes(sid.encode("ascii").ljust(16, b" ") + b"\x03ECHO:" + raw[17:])
                    elif ev.get("text"):
                        msg = json.loads(ev["text"])
                        if msg.get("type") == "tcp_open":
                            ws_s.send_json({"type": "tcp_opened", "id": msg["id"]})
                        elif msg.get("type") == "ssh_set_cred":
                            cred_rpcs.append(msg)
                            ws_s.send_json({"type": "rpc_result", "id": msg["id"], "ok": True, "data": {"ok": True}})

            threading.Thread(target=loop_s, daemon=True).start()
            try:
                r_ssh = client.post(
                    "/api/workers/w_ssh1/lease",
                    json={"assignee_name": "组员B", "lease_type": "ssh", "duration_hours": 2},
                )
                assert r_ssh.status_code == 200
                ssh_info = r_ssh.json()
                ssh_port = ssh_info["credentials"]["ssh_port"]
                assert 22100 <= ssh_port <= 22199
                assert ssh_info["credentials"]["ssh_password"]
                assert len(cred_rpcs) == 1 and cred_rpcs[0]["user"] == "dev"

                # Connect via raw TCP socket to the allocated SSH port and verify bidirectional WS tunnel!
                with socket.create_connection(("127.0.0.1", ssh_port), timeout=5.0) as cs:
                    cs.sendall(b"SSH-2.0-OpenSSH_test")
                    echoed = cs.recv(64)
                    assert echoed == b"ECHO:SSH-2.0-OpenSSH_test"

                # Expiry watchdog reaps expired lease, closes forwarder, and triggers stop_worker
                ssh_lid = ssh_info["lease"]["id"]
                with patch.object(svc.runtime, "stop_worker") as mock_stop:
                    reaped = svc.runtime.reap_expired_leases(now=int(time.time()) + 3 * 3600)
                    assert ssh_lid in reaped
                    assert svc.tunnel_hub.get_ssh_forwarder_port("w_ssh1") is None
                    mock_stop.assert_called_once_with("w_ssh1")
            finally:
                stop_s.set()
                svc.tunnel_hub.close_ssh_forwarder("w_ssh1")










