"""End-to-end regressions for the panel's polling, proxy and cache paths."""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import socket
import tarfile
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
import uvicorn
from fastapi.testclient import TestClient

from colab_panel.app import PanelServices, create_app
from colab_panel.config import AppConfig
from colab_panel.storage import CredentialVault
from tests.test_panel import MemorySecretStore


@pytest.fixture
def panel(tmp_path: Path) -> PanelServices:
    cfg = AppConfig(data_root=tmp_path, use_wsl=False, gateway_port=0, model_alias="env-model")
    svc = PanelServices(cfg, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    svc.db.upsert_account("primary", "Test", "a" * 24)
    svc.db.create_worker(worker_id="w1", account_id="primary", session_name="test", requested_gpu="A100")
    svc.runtime.mark_worker_ready_for_test("w1")
    svc.runtime._states["w1"].append_log("diagnostic")
    return svc


def test_panel_poll_reuses_rows_and_log_filter_is_opt_in(panel: PanelServices) -> None:
    db = panel.db
    db.record_sample("primary", 12, 3, 1, at=101)
    db.record_sample("primary", 8, 3, 1, at=100)
    original = db._connect
    queries: list[str] = []

    def traced_connection():
        conn = original()
        conn.set_trace_callback(queries.append)
        return conn

    with TestClient(create_app(panel)) as client:
        with patch.object(db, "_connect", side_effect=traced_connection):
            data = client.get("/api/workers?log_workers=").json()
        assert 0 < len(queries) <= 10, queries
        assert data["workers"][0]["logs"] == []
        assert data["accounts"][0]["last_balance"] == 12
        assert data["channel"]["model_alias"] == "env-model"
        assert data["pool"]["by_model"] == {"env-model": 1}
        db.set_account_alias("primary", "Renamed")
        db.record_sample("primary", 10, 3, 1, at=101)
        filtered = client.get("/api/workers?account_id=other").json()
        assert filtered["workers"] == []
        assert filtered["accounts"][0]["ready_workers"] == 1
        assert filtered["accounts"][0]["last_balance"] == 10
        assert filtered["accounts"][0]["display_name"] == "Renamed"
        for url in ("/api/workers", "/api/workers?log_workers=w1"):
            assert "diagnostic" in client.get(url).json()["workers"][0]["logs"][-1]


def test_model_alias_precedence_and_proxy_limits(panel: PanelServices) -> None:
    headers = {"Authorization": f"Bearer {panel.vault.get_or_create_channel_key()}"}
    with TestClient(create_app(panel)) as client:
        assert client.get("/v1/models", headers=headers).json()["data"][0]["id"] == "env-model"
        assert client.put("/api/model", json={"alias": "saved-alias"}).status_code == 200
        assert client.get("/api/state").json()["model_alias"] == "saved-alias"
        assert client.get("/v1/models", headers=headers).json()["data"][0]["id"] == "saved-alias"
        with patch("colab_panel.app.gateway_body_limit", return_value=4):
            for body in (b"abcd!", iter([b"ab", b"cd!"])):
                resp = client.post("/v1/chat/completions", content=body, headers=headers)
                assert resp.status_code == 413


def test_proxy_delivers_first_event_before_worker_finishes(panel: PanelServices) -> None:
    """Test over TCP because TestClient coalesces streamed data."""
    ack = threading.Event()
    received_early = threading.Event()

    def events(*args, **kwargs):
        yield "status", b"200"
        yield "event", b"data: first"
        if ack.wait(3):
            received_early.set()
        yield "event", b"data: [DONE]"

    headers = {"Authorization": f"Bearer {panel.vault.get_or_create_channel_key()}", "Content-Type": "application/json"}
    body = json.dumps({"model": "env-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    with (
        patch.object(panel.tunnel_hub, "is_connected", return_value=True),
        patch.object(panel.tunnel_hub, "stream_chat", side_effect=events),
        socket.socket() as sock,
    ):
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(create_app(panel), log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started
            with closing(http.client.HTTPConnection(*sock.getsockname(), timeout=5)) as conn:
                conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
                with conn.getresponse() as response:
                    assert response.status == 200
                    assert response.getheader("X-Accel-Buffering") == "no"
                    assert response.readline() == b"data: first\n"
                    ack.set()
                    assert response.read() == b"\ndata: [DONE]\n\n"
                    assert received_early.is_set()
        finally:
            ack.set()
            server.should_exit = True
            thread.join(timeout=5)
        assert not thread.is_alive()


def test_binary_cache_hash_is_reused_until_replaced(panel: PanelServices) -> None:
    url = "/api/internal/bin-cache/sm_80"
    headers = {"X-Cache-Token": panel.bin_cache.issue_token()}
    with TestClient(create_app(panel)) as client, patch("hashlib.file_digest", wraps=hashlib.file_digest) as digest:
        for n in (1, 2):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as archive:
                info = tarfile.TarInfo("llama-server")
                info.size = n
                archive.addfile(info, io.BytesIO(b"a" * n))
            raw = buf.getvalue()
            assert client.put(url, content=raw, headers=headers).status_code == 200
            assert client.head(url, headers=headers).status_code == 200
            assert digest.call_count == n - 1
            for _ in range(2):
                response = client.get(url, headers=headers)
                assert response.content == raw
                assert response.headers["x-artifact-sha256"] == hashlib.sha256(raw).hexdigest()
            assert digest.call_count == n
