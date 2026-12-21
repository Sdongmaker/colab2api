"""Comprehensive P0/P1 regression tests covering Phase 2 security, reliability, and performance fixes."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.client
import importlib.util
import io
import json
import socket
import sqlite3
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from colab_panel.app import PanelServices, _client_ip, create_app
from colab_panel.bin_cache import BinaryCacheManager
from colab_panel.colab_api import ColabAPIClient, _redact_error
from colab_panel.config import AppConfig
from colab_panel.db import PanelDatabase
from colab_panel.gateway import GatewayService, PoolBusyError
from colab_panel.gateway_ui import model_availability
from colab_panel.live import PanelEvents
from colab_panel.notebook_common import DIRECT_TUNNEL_AGENT_PY
from colab_panel.notebook_tts import build_tts_bootstrap_script
from colab_panel.runtime import RuntimeManager
from colab_panel.storage import CredentialVault
from colab_panel.v2v_proxy import (
    _build_upstream_path,
    _read_http_response,
    _strip_token_query,
    _xor_mask,
)
from colab_panel.worker_tunnel import WorkerTunnelHub
from tests.test_panel import MemorySecretStore


def _make_svc(tmp_path: Path, *, access_key: str = "admin-key") -> PanelServices:
    cfg = AppConfig(data_root=tmp_path, access_key=access_key, use_wsl=False, gateway_port=0)
    svc = PanelServices(cfg, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    svc.db.upsert_account("primary", "Primary", "a" * 24)
    return svc


def _load_bridge_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "joyai_rtmp_bridge.py"
    spec = importlib.util.spec_from_file_location("joyai_rtmp_bridge_polish", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. V2V Proxy: CRLF, token stripping, HEAD non-hang, auth enforcement, XOR
# ---------------------------------------------------------------------------


def test_v2v_crlf_rejection_token_strip_xor_and_head_no_hang() -> None:
    with pytest.raises(HTTPException) as exc_info:
        _build_upstream_path("health\r\nX-Injected: yes", "")
    assert exc_info.value.status_code == 400

    with pytest.raises(HTTPException) as exc_info2:
        _build_upstream_path("bad\x00path", "")
    assert exc_info2.value.status_code == 400

    assert _strip_token_query("foo=1&token=sk-secret&bar=2&TOKEN=again") == "foo=1&bar=2"
    assert _build_upstream_path("health", "mode=live&token=sk-secret") == "/health?mode=live"
    assert _build_upstream_path("中文/file", "a=1") == "/%E4%B8%AD%E6%96%87/file?a=1"

    # Fast C-level XOR mask matches reference byte-by-byte XOR for arbitrary lengths.
    mask = b"\x37\xfa\x21\x3d"
    for length in (0, 1, 3, 4, 7, 1025, 8192):
        payload = bytes((i * 31) & 0xFF for i in range(length))
        expected = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        assert _xor_mask(payload, mask) == expected
        assert _xor_mask(expected, mask) == payload

    # HEAD response with Content-Length must return immediately without reading body bytes.
    async def check_head() -> tuple[int, list[tuple[str, str]], bytes]:
        reader = asyncio.StreamReader()
        reader.feed_data(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 999999\r\n\r\n")
        return await asyncio.wait_for(_read_http_response(reader, method="HEAD"), timeout=1.0)

    status, _hdrs, body = asyncio.run(check_head())
    assert status == 200 and body == b""


def test_v2v_auth_enforced_when_panel_access_key_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _make_svc(tmp_path, access_key="")
    channel_key = svc.vault.get_or_create_channel_key()
    svc.db.create_worker(
        worker_id="w_v2v",
        account_id="primary",
        session_name="v2v-h100",
        requested_gpu="H100",
        engine="joyai",
        model_alias="joyai-v2v-480p",
        in_pool=True,
    )
    svc.runtime.mark_worker_ready_for_test("w_v2v")
    monkeypatch.setattr(svc.tunnel_hub, "is_connected", lambda wid: wid == "w_v2v")

    seen_requests: list[bytes] = []

    async def fake_open(worker_id: str, target_port: int = 18080, *, timeout_seconds: float = 10.0):
        srv_box: list[asyncio.AbstractServer] = []

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                seen_requests.append(head)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n")
                if not head.startswith(b"HEAD "):
                    writer.write(b'{"ok":true}')
                await writer.drain()
            finally:
                writer.close()

        srv = await asyncio.start_server(handle, "127.0.0.1", 0)
        srv_box.append(srv)
        port = srv.sockets[0].getsockname()[1]
        r, w = await asyncio.open_connection("127.0.0.1", port)
        orig_close = w.close

        def _close_all():
            orig_close()
            srv.close()

        w.close = _close_all  # type: ignore[method-assign]
        return r, w

    monkeypatch.setattr(svc.tunnel_hub, "open_async_tcp_stream", fake_open)

    with TestClient(create_app(svc)) as client:
        # Must NOT bypass auth even though access_key == "".
        assert client.get("/v1/v2v/auto/health").status_code == 401
        assert client.get("/v1/v2v/auto/health", headers={"Authorization": "Bearer wrong"}).status_code == 401

        # Channel key via ?token= works and ?token= is stripped before hitting JoyAI upstream.
        resp = client.get(f"/v1/v2v/auto/health?keep=1&token={channel_key}")
        assert resp.status_code == 200 and resp.json() == {"ok": True}
        assert seen_requests
        req_line = seen_requests[-1].split(b"\r\n", 1)[0].decode("ascii")
        assert "keep=1" in req_line and "token=" not in req_line and channel_key not in req_line

        # HEAD request completes promptly without hanging.
        head_resp = client.head("/v1/v2v/auto/health", headers={"Authorization": f"Bearer {channel_key}"})
        assert head_resp.status_code == 200 and head_resp.content == b""

        # Exclusive lease blocks channel key and permits only the bound lease key.
        lease_token = "sk-share-v2v-only-123456"
        svc.db.create_lease(
            lease_id="lease_v2v",
            worker_id="w_v2v",
            assignee_name="alice",
            lease_type="api",
            exclusive=True,
            api_key_hash=hashlib.sha256(lease_token.encode()).hexdigest(),
        )
        assert client.get("/v1/v2v/w_v2v/health", headers={"Authorization": f"Bearer {channel_key}"}).status_code == 403
        assert client.get("/v1/v2v/w_v2v/health", headers={"Authorization": f"Bearer {lease_token}"}).status_code == 200


# ---------------------------------------------------------------------------
# 2. Tunnel Hub: Unicode digits & idempotent shutdown
# ---------------------------------------------------------------------------


def test_worker_tunnel_unicode_digit_rejection_and_idempotent_shutdown() -> None:
    hub = WorkerTunnelHub("test-secret")
    valid = hub.issue_token("w1")
    assert hub.verify_token("w1", valid)
    # Non-ASCII Unicode superscript digit '²' passes str.isdigit() in Python, must be rejected!
    assert hub.verify_token("w1", "²." + "0" * 64) is False
    assert hub.verify_token("w1", "9" * 20 + "." + "0" * 64) is False

    # Open a local SSH forwarder and ensure shutdown() closes it cleanly and is idempotent.
    port = hub.open_ssh_forwarder("w1", listen_host="127.0.0.1")
    assert port > 0 and "w1" in hub._ssh_forwarders
    hub.shutdown()
    assert not hub._ssh_forwarders
    hub.shutdown()  # idempotent second call


# ---------------------------------------------------------------------------
# 3. Embedded Colab scripts: TTS voice_id traversal & tcp_open allowlist
# ---------------------------------------------------------------------------


def test_notebook_tts_voice_id_traversal_and_tcp_open_allowlist(tmp_path: Path) -> None:
    # Verify generated TTS bootstrap script enforces strict voice_id regex & parent containment.
    tts_script = build_tts_bootstrap_script(
        requested_gpu="L4",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=4,
    )
    compile(tts_script, "tts-bootstrap", "exec")
    marker = "server_py_path.write_text("
    m_start = tts_script.index(marker) + len(marker)
    m_end = tts_script.index(', encoding="utf-8")', m_start)
    tts_server_py = json.loads(tts_script[m_start:m_end])
    assert '_SAFE_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")' in tts_server_py
    assert "vpath.parent != VOICES_DIR" in tts_server_py
    compile(tts_server_py, "tts_server.py", "exec")

    # Execute the exact voice_id regex / path containment logic extracted from tts_server.py.
    start = tts_server_py.index("def _resolve_ref_wav(")
    end = tts_server_py.index("\ndef _synthesize_wav_bytes(")
    resolver_src = tts_server_py[start:end]
    ns: dict[str, object] = {
        "re": __import__("re"),
        "base64": base64,
        "binascii": __import__("binascii"),
        "hashlib": hashlib,
        "Path": Path,
        "HTTPException": HTTPException,
        "VOICES_DIR": tmp_path.resolve(),
        "_SAFE_VOICE_ID_RE": __import__("re").compile(r"^[A-Za-z0-9_-]{1,64}$"),
    }
    exec(resolver_src, ns)  # noqa: S102
    resolve_ref = ns["_resolve_ref_wav"]
    for bad_id in ("../escape", "..\\win", "/etc/passwd", "a/b", "a..b", "x" * 65):
        with pytest.raises(HTTPException) as exc:
            resolve_ref({"voice_id": bad_id, "reference_audio_b64": base64.b64encode(b"RIFF").decode()})
        assert exc.value.status_code == 400
    good_path, _ = resolve_ref({"voice_id": "speaker_01", "reference_audio_b64": base64.b64encode(b"RIFF").decode()})
    assert good_path is not None and Path(good_path).parent == tmp_path.resolve()

    # Verify DIRECT_TUNNEL_AGENT_PY restricts tcp_open to loopback + {18080, 22222}.
    assert '_ALLOWED_TCP_HOSTS = frozenset(("127.0.0.1", "localhost"))' in DIRECT_TUNNEL_AGENT_PY
    assert "_ALLOWED_TCP_PORTS = frozenset((18080, 22222))" in DIRECT_TUNNEL_AGENT_PY
    assert "Disallowed TCP tunnel target" in DIRECT_TUNNEL_AGENT_PY


# ---------------------------------------------------------------------------
# 4. SQLite WAL, composite indexes, close/reopen & lease cascade cleanup
# ---------------------------------------------------------------------------


def test_db_wal_indexes_close_reopen_and_lease_cleanup(tmp_path: Path) -> None:
    db = PanelDatabase(tmp_path / "panel.sqlite3")
    with closing(sqlite3.connect(db.db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"worker_leases_active", "sample_at", "deployment_claims_created"}.issubset(indexes)

    db.upsert_account("primary", "Test", "a" * 24)
    db.create_worker(worker_id="w1", account_id="primary", session_name="s1", requested_gpu="A100")
    db.create_lease(lease_id="l1", worker_id="w1", assignee_name="u", lease_type="api")
    db.close()
    # Transparently re-opens on subsequent calls after close().
    assert db.get_account("primary") is not None
    assert db.get_lease("l1") is not None
    db.delete_worker("w1")
    assert db.get_lease("l1") is None


# ---------------------------------------------------------------------------
# 5. App security & API: delete_account 409, XFF spoof guard, UpdateModelRequest
# ---------------------------------------------------------------------------


def test_delete_account_409_guards_and_update_model_engine_laya_models(tmp_path: Path) -> None:
    svc = _make_svc(tmp_path)
    acct_b = "b" * 24
    svc.db.upsert_account(acct_b, "Account B", acct_b)
    svc.vault.save_grant(acct_b, b'{"token":"x"}')
    svc.db.create_worker(worker_id="wb1", account_id=acct_b, session_name="wb1", requested_gpu="A100")
    svc.runtime.mark_worker_ready_for_test("wb1")

    with TestClient(create_app(svc), headers={"X-Panel-Key": "admin-key"}) as client:
        # Blocked while worker is ready on an authorized account.
        assert client.delete(f"/api/accounts/{acct_b}").status_code == 409

        # Also blocked when active lease exists even after worker stops.
        svc.db.create_lease(lease_id="lb1", worker_id="wb1", assignee_name="u", lease_type="api")
        svc.runtime._states["wb1"].phase = "stopped"
        assert client.delete(f"/api/accounts/{acct_b}").status_code == 409

        # Once lease is revoked and worker stopped, deletion succeeds cleanly.
        svc.db.revoke_lease("lb1")
        assert client.delete(f"/api/accounts/{acct_b}").status_code == 200
        assert svc.db.get_account(acct_b) is None

        # UpdateModelRequest accepts engine and laya_models.
        res = client.put(
            "/api/model",
            json={
                "preset_id": "custom",
                "engine": "laya",
                "alias": "laya-custom",
                "repo": "convaiinnovations/laya",
                "laya_models": "multilingual,typed-decisions",
            },
        )
        assert res.status_code == 200, res.text
        active = res.json()["model"]["active"]
        assert active["engine"] == "laya" and active["laya_models"] == "multilingual,typed-decisions"


def test_xff_spoof_protection_and_trusted_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeClient:
        def __init__(self, host: str) -> None:
            self.host = host

    class _FakeReq:
        def __init__(self, host: str, xff: str = "") -> None:
            self.client = _FakeClient(host)
            self.headers = {"X-Forwarded-For": xff} if xff else {}

    monkeypatch.delenv("COLAB_TRUSTED_PROXIES", raising=False)
    # Untrusted remote peer CANNOT spoof X-Forwarded-For to evade login rate limiting.
    assert _client_ip(_FakeReq("203.0.113.9", "198.51.100.77")) == "203.0.113.9"
    # Loopback reverse proxy IS trusted; walks right-to-left past trusted hops.
    assert _client_ip(_FakeReq("127.0.0.1", "198.51.100.1, 198.51.100.2, 127.0.0.1")) == "198.51.100.2"
    # Explicit COLAB_TRUSTED_PROXIES extends trusted hop set.
    monkeypatch.setenv("COLAB_TRUSTED_PROXIES", "10.0.0.5")
    assert _client_ip(_FakeReq("10.0.0.5", "198.51.100.9, 10.0.0.5")) == "198.51.100.9"


# ---------------------------------------------------------------------------
# 6. PanelEvents 1 -> 0 -> 1 cancel/reconnect race & immediate shutdown()
# ---------------------------------------------------------------------------


def test_panel_events_reconnect_race_and_instant_shutdown() -> None:
    async def scenario() -> None:
        counter = 0

        def snapshot() -> dict:
            nonlocal counter
            counter += 1
            return {"workers": [{"id": "w1", "v": counter}]}

        hub = PanelEvents(snapshot, interval=0.05)

        # 1 -> 0 -> 1 rapid disconnect and immediate reconnect before cancelled producer finishes.
        s1 = hub.messages(lambda: True)
        first = await anext(s1)
        assert '"kind":"snapshot"' in first
        await s1.aclose()
        s2 = hub.messages(lambda: True)
        second = await asyncio.wait_for(anext(s2), timeout=2.0)
        assert '"kind":"snapshot"' in second

        # shutdown() unblocks an idle waiting subscriber promptly (well before 15s heartbeat).
        started = time.monotonic()
        pending_next = asyncio.create_task(anext(s2))
        await asyncio.sleep(0.02)
        hub.shutdown()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(pending_next, timeout=1.0)
        assert time.monotonic() - started < 1.0
        await s2.aclose()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))


# ---------------------------------------------------------------------------
# 7. Storage: channel_key cache + separate internal_secret
# ---------------------------------------------------------------------------


def test_vault_channel_key_cache_and_internal_secret_isolation(tmp_path: Path) -> None:
    store = Mock(wraps=MemorySecretStore())
    vault = CredentialVault(tmp_path, store=store)

    k1 = vault.get_or_create_channel_key()
    load_after_first = store.load_bytes.call_count
    assert vault.get_or_create_channel_key() == k1
    assert vault.get_or_create_channel_key() == k1
    assert store.load_bytes.call_count == load_after_first  # served from cache

    vault.set_channel_key("sk-rotated-key-999")
    assert vault.get_or_create_channel_key() == "sk-rotated-key-999"
    assert store.load_bytes.call_count == load_after_first

    internal = vault.get_or_create_internal_secret()
    assert internal and internal != "sk-rotated-key-999"
    # Fresh vault reloads the persisted internal secret independently from channel_key.
    vault2 = CredentialVault(tmp_path, store=store)
    assert vault2.get_or_create_internal_secret() == internal
    assert vault2.get_or_create_channel_key() == "sk-rotated-key-999"


# ---------------------------------------------------------------------------
# 8. Runtime / Bin Cache / Colab API: ssh-dev exclusion, tar links, redaction, busy reaper
# ---------------------------------------------------------------------------


def test_ssh_dev_excluded_from_v1_models_and_reaper_skips_busy_worker(tmp_path: Path) -> None:
    svc = _make_svc(tmp_path)
    svc.db.create_worker(
        worker_id="w_ssh", account_id="primary", session_name="ssh1", requested_gpu="T4", engine="ssh", model_alias="ssh-dev"
    )
    svc.db.create_worker(
        worker_id="w_chat", account_id="primary", session_name="chat1", requested_gpu="A100", engine="llama_cpp", model_alias="qwen4-ja-fixed"
    )
    svc.runtime.mark_worker_ready_for_test("w_ssh")
    svc.runtime.mark_worker_ready_for_test("w_chat")

    aliases = svc.runtime.get_available_model_aliases()
    assert "ssh-dev" not in aliases and "qwen4-ja-fixed" in aliases

    headers = {"Authorization": f"Bearer {svc.vault.get_or_create_channel_key()}"}
    with TestClient(create_app(svc)) as client:
        models = [item["id"] for item in client.get("/v1/models", headers=headers).json()["data"]]
        assert "ssh-dev" not in models and "qwen4-ja-fixed" in models

    # Reaper must NOT auto-stop a worker with an active in-flight request.
    now = int(time.time())
    svc.db.create_lease(
        lease_id="exp_busy",
        worker_id="w_chat",
        assignee_name="bob",
        lease_type="api",
        expires_at=now - 10,
        auto_stop_on_expire=True,
    )
    svc.gateway.dispatcher.acquire(only_worker_id="w_chat")
    try:
        with patch.object(svc.runtime, "stop_worker") as stop_mock:
            reaped = svc.runtime.reap_expired_leases(now=now)
            assert reaped == ["exp_busy"]
            stop_mock.assert_not_called()
    finally:
        svc.gateway.dispatcher.release("w_chat", ok=True, status_code=200, latency_ms=10)


def test_bin_cache_rejects_symlinks_traversal_and_unicode_digits(tmp_path: Path) -> None:
    cache = BinaryCacheManager(tmp_path, "secret")
    assert cache.verify_token("²." + "0" * 64) is False

    # Symlink tar entry rejected.
    sym_buf = io.BytesIO()
    with tarfile.open(fileobj=sym_buf, mode="w:gz") as tf:
        sym = tarfile.TarInfo("llama-server")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)
    with pytest.raises(ValueError, match="符号链接|硬链接"):
        cache.save_artifact("sm_80", sym_buf.getvalue())

    # Path traversal rejected.
    trav_buf = io.BytesIO()
    with tarfile.open(fileobj=trav_buf, mode="w:gz") as tf:
        bad = tarfile.TarInfo("../llama-server")
        bad.size = 3
        tf.addfile(bad, io.BytesIO(b"abc"))
    with pytest.raises(ValueError, match="非法路径"):
        cache.save_artifact("sm_80", trav_buf.getvalue())


def test_colab_api_redacts_proxy_and_bearer_secrets_on_failure(tmp_path: Path) -> None:
    raw_exc = RuntimeError("Failed via http://alice:supersecret@proxy.example:8080 with Authorization: Bearer ya29.secret_tok")
    redacted = _redact_error(raw_exc)
    assert "supersecret" not in redacted and "ya29.secret_tok" not in redacted
    assert "http://***@proxy.example:8080" in redacted and "Bearer ***" in redacted

    db = PanelDatabase(tmp_path / "panel.sqlite3")
    db.upsert_account("primary", "Test", "a" * 24)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    client = ColabAPIClient(AppConfig(data_root=tmp_path, use_wsl=False), db, vault)
    with patch.object(client, "open_session", side_effect=raw_exc):
        snap = client.fetch_snapshot("primary")
    assert snap["ok"] is False
    assert "supersecret" not in snap["error"] and "ya29.secret_tok" not in snap["error"]


# ---------------------------------------------------------------------------
# 9. Gateway: 411 missing Content-Length, mid-stream disconnect, waiter isolation
# ---------------------------------------------------------------------------


def test_gateway_411_client_disconnect_and_waiter_pool_isolation(tmp_path: Path) -> None:
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, use_wsl=False, gateway_queue_timeout=1.5, gateway_max_queue=2)
    db = PanelDatabase(cfg.db_path)
    db.upsert_account("primary", "Test", None)
    vault = Mock(spec=CredentialVault)
    vault.get_or_create_channel_key.return_value = "gw-key"
    hub = Mock(spec=WorkerTunnelHub)
    hub.is_connected.return_value = True
    hub.connected_worker_ids.return_value = set()
    hub.connection_info.return_value = None
    gw = GatewayService(cfg, db, vault, RuntimeManager(cfg, db), tunnel_hub=hub)
    gw.db.create_worker(worker_id="llm1", account_id="primary", session_name="llm1", requested_gpu="A100", engine="llama_cpp", model_alias="m-llm")
    gw.db.create_worker(worker_id="laya1", account_id="primary", session_name="laya1", requested_gpu="T4", engine="laya", model_alias="laya")
    gw.runtime.mark_worker_ready_for_test("llm1")
    gw.runtime.mark_worker_ready_for_test("laya1")

    gw.start()
    try:
        # 1. Missing Content-Length on POST returns 411.
        with socket.create_connection(("127.0.0.1", gw.bound_port), timeout=5) as sock:
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer gw-key\r\n"
                b"Connection: close\r\n\r\n"
            )
            raw_resp = sock.recv(4096)
        assert raw_resp.startswith(b"HTTP/1.1 411 ") or raw_resp.startswith(b"HTTP/1.0 411 ")

        # 2. Mid-stream client disconnect closes upstream generator and does NOT increment failed count.
        stream_closed = threading.Event()
        first_sent = threading.Event()

        def slow_sse(*_args, **_kwargs):
            try:
                yield "status", b"200"
                yield "event", b"data: chunk-1"
                first_sent.set()
                for i in range(60):
                    time.sleep(0.05)
                    yield "event", f"data: chunk-{i + 2}".encode()
            finally:
                stream_closed.set()

        hub.stream_chat.side_effect = slow_sse
        conn = http.client.HTTPConnection("127.0.0.1", gw.bound_port, timeout=5)
        body = json.dumps({"model": "m-llm", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Authorization": "Bearer gw-key", "Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        line = resp.readline()
        assert line == b"data: chunk-1\n"
        # Close both HTTPResponse.fp and HTTPConnection so the client TCP socket closes immediately.
        resp.close()
        conn.close()
        assert stream_closed.wait(3.0), "Upstream SSE stream was not closed on client disconnect"
        deadline = time.monotonic() + 2.0
        while gw.drain(0) != 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gw.drain(0) == 0
        assert gw.pool_stats()["per_worker"]["llm1"]["failed"] == 0
        assert gw.pool_stats()["total_failed"] == 0

        # 3. Cross-engine waiter queue isolation: saturating Laya queue must NOT 429 an LLM waiter.
        disp = gw.dispatcher
        disp.acquire(engine="laya")
        disp.acquire(engine="llama_cpp")
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                laya_q1 = pool.submit(disp.acquire, engine="laya")
                laya_q2 = pool.submit(disp.acquire, engine="laya")
                wait_deadline = time.monotonic() + 2.0
                while len(disp._waiters) < 2 and time.monotonic() < wait_deadline:
                    time.sleep(0.005)
                # 3rd Laya waiter overflows laya queue cap (2) -> PoolBusyError.
                with pytest.raises(PoolBusyError):
                    disp.acquire(engine="laya")
                # Unrelated LLM waiter is NOT rejected by Laya's full queue!
                llm_q = pool.submit(disp.acquire, engine="llama_cpp")
                wait_deadline = time.monotonic() + 2.0
                while len(disp._waiters) < 3 and time.monotonic() < wait_deadline:
                    time.sleep(0.005)
                disp.release("llm1", ok=True, status_code=200, latency_ms=5)
                assert llm_q.result(timeout=2.0).id == "llm1"
                disp.release("llm1", ok=True, status_code=200, latency_ms=5)
                disp.release("laya1", ok=True, status_code=200, latency_ms=5)
                assert laya_q1.result(timeout=2.0).id == "laya1"
                disp.release("laya1", ok=True, status_code=200, latency_ms=5)
                assert laya_q2.result(timeout=2.0).id == "laya1"
        finally:
            disp.release("laya1", ok=True, status_code=200, latency_ms=5)
            if disp.in_flight("llm1"):
                disp.release("llm1", ok=True, status_code=200, latency_ms=5)
    finally:
        gw.stop()


# ---------------------------------------------------------------------------
# 10. Gateway UI: actionable 400/409 & JoyAI guidance
# ---------------------------------------------------------------------------


def test_gateway_ui_actionable_400_409_and_joyai_reason(tmp_path: Path) -> None:
    svc = _make_svc(tmp_path)
    svc.db.create_worker(
        worker_id="w_joyai", account_id="primary", session_name="joy1", requested_gpu="H100", engine="joyai", model_alias="joyai-v2v-480p"
    )
    svc.runtime.mark_worker_ready_for_test("w_joyai")
    svc.gateway.start()
    try:
        rows = model_availability(
            svc,
            {
                "channel": {"models": ["joyai-v2v-480p", "ssh-dev"], "gateway": {"running": True}},
                "workers": [
                    {
                        "id": "w_joyai",
                        "account_id": "primary",
                        "engine": "joyai",
                        "model_alias": "joyai-v2v-480p",
                        "in_pool": True,
                        "phase": "ready",
                        "transport": "direct_ws",
                        "max_concurrency": 1,
                    }
                ],
                "pool": {"by_model": {"joyai-v2v-480p": 1}},
            },
        )
        assert len(rows) == 1
        assert rows[0]["name"] == "joyai-v2v-480p" and rows[0]["can_test"] is False
        assert "V2V 控制台" in rows[0]["reason"] or "/v1/v2v/" in rows[0]["reason"]

        with TestClient(create_app(svc), headers={"X-Panel-Key": "admin-key"}) as client:
            # Actionable 400 errors.
            r_json = client.post("/api/playground", content="{bad", headers={"Content-Type": "application/json"})
            assert r_json.status_code == 400 and "JSON" in r_json.json()["detail"]

            r_tts = client.post(
                "/api/playground",
                json={"operation": "tts", "model": "voxcpm2", "body": {"input": "字" * 1001}},
            )
            assert r_tts.status_code == 400 and "1001" in r_tts.json()["detail"]

            r_png = client.post(
                "/api/playground",
                json={
                    "operation": "prepare",
                    "model": "flashhead-lite",
                    "body": {"avatar_id": "preview-" + "a" * 24, "image_b64": base64.b64encode(b"NOT_PNG").decode()},
                },
            )
            assert r_png.status_code == 400 and "PNG" in r_png.json()["detail"]

            # Distinct 409 errors for ssh, joyai, and wrong operation.
            r_ssh = client.post(
                "/api/playground",
                json={"operation": "chat", "model": "ssh-dev", "body": {"messages": [{"role": "user", "content": "hi"}]}},
            )
            assert r_ssh.status_code == 409 and "SSH" in r_ssh.json()["detail"]

            r_joyai = client.post(
                "/api/playground",
                json={"operation": "chat", "model": "joyai-v2v-480p", "body": {"messages": [{"role": "user", "content": "hi"}]}},
            )
            assert r_joyai.status_code == 409 and "V2V" in r_joyai.json()["detail"]

            r_mismatch = client.post(
                "/api/playground",
                json={"operation": "tts", "model": "laya", "body": {"input": "hi"}},
            )
            assert r_mismatch.status_code == 409 and "不支持" in r_mismatch.json()["detail"]
    finally:
        svc.gateway.stop()


# ---------------------------------------------------------------------------
# 11. RTMP Bridge: extract_jpegs cap & no private IP in CLI help
# ---------------------------------------------------------------------------


def test_rtmp_bridge_buffer_cap_and_no_private_ip_in_help() -> None:
    mod = _load_bridge_module()
    buf = bytearray(b"\xff\xd8" + b"A" * 1024)
    assert mod.extract_jpegs(buf, max_buffer_bytes=512) == []
    assert len(buf) == 0  # Oversized partial frame without EOI cleared instead of growing unboundedly.

    src_text = (Path(__file__).resolve().parents[1] / "scripts" / "joyai_rtmp_bridge.py").read_text(encoding="utf-8")
    assert "192.99.35.111" not in src_text


# ---------------------------------------------------------------------------
# 12. G4 Blackwell 96GB tiers & JoyAI safe wheel tar extraction
# ---------------------------------------------------------------------------


def test_g4_high_vram_tiers_and_joyai_safe_tar_extract(tmp_path: Path) -> None:
    from colab_panel.model_config import recommended_concurrency_for, recommended_laya_replicas_for
    from colab_panel.notebook_joyai import build_joyai_bootstrap_script

    assert recommended_laya_replicas_for("G4") == 6
    assert recommended_concurrency_for("G4", "laya") == 32
    assert recommended_concurrency_for("G4", "llama_cpp") == 6
    assert recommended_concurrency_for("G4", "tts") == 6
    assert recommended_concurrency_for("G4", "flashhead") == 2
    assert recommended_concurrency_for("G4", "joyai") == 1
    assert recommended_concurrency_for("G4", "ssh") == 1

    script = build_joyai_bootstrap_script(
        requested_gpu="G4",
        idle_minutes=10,
        keep_alive=False,
        max_concurrency=1,
    )
    compile(script, "joyai-g4-boot", "exec")
    assert "joyomni_ops.nofp8" in script
    assert "if not compute_cap.isascii() or not compute_cap.isdigit():" in script

    start = script.index("def _safe_extract_tar(")
    end = script.index("\ndef _ensure_joyomni_ops(")
    ns: dict[str, object] = {"Path": Path, "tarfile": tarfile}
    exec(script[start:end], ns)  # noqa: S102
    safe_extract = ns["_safe_extract_tar"]

    # Valid wheel extracts cleanly.
    ok_tgz = tmp_path / "ok.tar.gz"
    with tarfile.open(ok_tgz, "w:gz") as tf:
        data = b"PK\x03\x04whl"
        info = tarfile.TarInfo("joyomni_ops-0.1.0-cp312-linux_x86_64.whl")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    dest_ok = tmp_path / "out_ok"
    safe_extract(ok_tgz, dest_ok)
    assert (dest_ok / "joyomni_ops-0.1.0-cp312-linux_x86_64.whl").read_bytes() == data

    # Path traversal rejected.
    trav_tgz = tmp_path / "trav.tar.gz"
    with tarfile.open(trav_tgz, "w:gz") as tf:
        bad = tarfile.TarInfo("../escape.whl")
        bad.size = 3
        tf.addfile(bad, io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="非法路径"):
        safe_extract(trav_tgz, tmp_path / "out_trav")

    # Symlink rejected.
    sym_tgz = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tgz, "w:gz") as tf:
        sym = tarfile.TarInfo("joyomni_ops.whl")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)
    with pytest.raises(ValueError, match="特殊文件"):
        safe_extract(sym_tgz, tmp_path / "out_sym")

    # Hardlink rejected.
    lnk_tgz = tmp_path / "lnk.tar.gz"
    with tarfile.open(lnk_tgz, "w:gz") as tf:
        lnk = tarfile.TarInfo("joyomni_ops.whl")
        lnk.type = tarfile.LNKTYPE
        lnk.linkname = "/etc/passwd"
        tf.addfile(lnk)
    with pytest.raises(ValueError, match="特殊文件"):
        safe_extract(lnk_tgz, tmp_path / "out_lnk")
