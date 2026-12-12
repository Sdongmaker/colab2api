"""Verified routing metadata and local gateway tests. No provider credentials or remote workers."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from colab_panel.app import PanelServices, create_app
from colab_panel.config import AppConfig
from colab_panel.gateway import GatewayQuality, NoReadyWorkerError, _InferenceSample
from colab_panel.gateway_ui import model_availability
from colab_panel.storage import CredentialVault
from tests.test_panel import MemorySecretStore

AUTH = {"X-Panel-Key": "test-admin"}


@pytest.fixture
def svc(tmp_path: Path) -> PanelServices:
    config = AppConfig(data_root=tmp_path, access_key=AUTH["X-Panel-Key"], use_wsl=False, gateway_port=0)
    service = PanelServices(config, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    service.db.upsert_account("primary", "One", None)
    return service


def _add(svc: PanelServices, wid: str, alias: str, engine: str = "llama_cpp") -> None:
    svc.db.create_worker(
        worker_id=wid,
        account_id="primary",
        session_name=wid,
        requested_gpu="A100",
        engine=engine,
        model_alias=alias,
    )
    svc.runtime.mark_worker_ready_for_test(wid)


def test_snapshot_is_read_only_and_uses_global_routing(svc: PanelServices) -> None:
    _add(svc, "gpu", "laya", "laya")
    other = "b" * 24
    svc.db.upsert_account(other, "Two", None)
    svc.gateway.start()
    with TestClient(create_app(svc), headers=AUTH) as client:
        url = f"/api/workers?account_id={other}&log_workers="
        data = client.get(url).json()
        assert data["workers"] == []
        with patch.object(svc.db, "_connect", side_effect=AssertionError("unexpected SQL")):
            rows = model_availability(
                svc,
                data
                | {
                    "workers": [
                        {
                            "id": "gpu",
                            "account_id": "primary",
                            "phase": "ready",
                            "in_pool": True,
                            "engine": "laya",
                            "model_alias": "laya",
                            "max_concurrency": 1,
                        }
                    ]
                },
            )
        assert data["model_availability"] == rows
        assert [(m["name"], m["free_slots"]) for m in rows if m["can_test"]] == [("laya", 1)]
        disp = svc.gateway.dispatcher
        disp.acquire(engine="laya")
        busy = client.get(url).json()["model_availability"]
        assert [m["status"] for m in busy if m["name"] == "laya"] == ["busy"]
        disp.release("gpu", ok=True, status_code=200, latency_ms=1)
        svc.db.set_channel_account(other)
        svc.db.set_routing_mode("single_account")
        restricted = client.get("/api/state?log_workers=").json()["model_availability"]
        assert "账号" in next(m["reason"] for m in restricted if m["name"] == "laya")
        svc.gateway.stop()
        assert not any(m["can_test"] for m in client.get(url).json()["model_availability"])


def test_six_registered_services_with_one_callable_and_sidecar_fallback(svc: PanelServices) -> None:
    aliases = [
        ("llama_cpp", "default"),
        ("laya", "laya"),
        ("tts", "voxcpm2"),
        ("flashhead", "flashhead-pro"),
        ("llama_cpp", "custom"),
        ("llama_cpp", "legacy"),
        ("ssh", "ssh-dev"),
    ]
    workers = [
        {
            "id": str(i),
            "account_id": f"acc{i % 4}",
            "engine": engine,
            "model_alias": name,
            "in_pool": True,
            "phase": "ready" if engine == "laya" else "hunting" if engine == "ssh" else "stopped",
            "max_concurrency": 12,
        }
        for i, (engine, name) in enumerate(aliases)
    ]
    workers += [dict(workers[0], id=str(i)) for i in range(7, 26)]
    snapshot = {
        "channel": {"models": [name for _, name in aliases], "gateway": {"running": True}},
        "workers": workers,
        "pool": {"by_model": {"laya": 1}},
    }

    def states():
        return {row["name"]: row for row in model_availability(svc, snapshot)}

    rows = states()
    assert len(rows) == 6 and [k for k, v in rows.items() if v["can_test"]] == ["laya"]
    assert rows["default"]["status"] == "undeployed"
    workers[0].update(phase="loading")
    workers[1].update(active_leases=[{"exclusive": True}])
    workers[3].update(phase="ready", actual_gpu="NVIDIA H100")
    workers[4].update(phase="offline")
    workers[5].update(phase="other")
    rows = states()
    assert rows["default"]["status"] == "starting"
    assert "独占" in rows["laya"]["reason"]
    assert rows["flashhead-pro"]["status"] == "unroutable"
    assert "直连" in rows["voxcpm2"]["reason"]
    assert rows["custom"]["status"] == "unroutable"
    assert rows["legacy"]["status"] == "unknown"
    workers[3].update(transport="direct_ws")
    rows = states()
    assert rows["flashhead-pro"]["supports_tts"] and rows["voxcpm2"]["free_slots"] == 12
    snapshot.update(stale=True)
    assert not any(m["can_test"] for m in states().values())


def test_drain_blocks_stale_and_busy_slots(svc: PanelServices) -> None:
    _add(svc, "gpu", "model")
    disp = svc.gateway.dispatcher
    disp.acquire()
    assert not disp.begin_drain("gpu", allow_busy=False)
    assert disp.begin_drain("gpu", allow_busy=True)
    assert not disp.begin_drain("gpu", allow_busy=True)
    assert not disp.wait_worker_idle("gpu", 0)
    with ThreadPoolExecutor(1) as pool:
        wait = pool.submit(disp.wait_worker_idle, "gpu", 1)
        disp.release("gpu", ok=True, status_code=200, latency_ms=5)
        assert wait.result(timeout=1)
    with pytest.raises(NoReadyWorkerError):
        disp.acquire(only_worker_id="gpu")
    disp.end_drain("gpu")
    ready = svc.runtime.get_ready_pool_workers()

    def stale(*args):
        assert disp.begin_drain("gpu", allow_busy=False)
        disp.end_drain("gpu")
        return ready

    with patch.object(disp, "_ready_workers") as get:
        get.side_effect = lambda *args: stale() if get.call_count == 1 else []
        with pytest.raises(NoReadyWorkerError):
            disp.acquire()
        assert get.call_count == 2


def test_reload_blocks_new_and_queued_lease_calls_and_counts_out_of_pool_slots(svc: PanelServices) -> None:
    _add(svc, "gpu", "model")
    svc.db.create_lease(lease_id="test", worker_id="gpu", assignee_name="test", lease_type="api")
    disp = svc.gateway.dispatcher
    disp.acquire(only_worker_id="gpu")
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(disp.acquire, only_worker_id="gpu")
        deadline = time.monotonic() + 2
        while not disp._waiters and time.monotonic() < deadline:
            time.sleep(0.001)
        assert disp._waiters
        disp.set_reloading(True)
        with pytest.raises(NoReadyWorkerError):
            pending.result(timeout=1)
        with pytest.raises(NoReadyWorkerError):
            disp.acquire(only_worker_id="gpu")
        assert svc.gateway.drain(0) == 1
        metrics = svc.gateway.pool_stats()
        assert metrics["all_in_flight"] == 1 and metrics["active_in_flight"] == 0 and metrics["reloading"]
        disp.release("gpu", ok=True, status_code=200, latency_ms=10)
        assert svc.gateway.drain(1) == 0
        disp.set_reloading(False)
        assert disp.acquire(only_worker_id="gpu").id == "gpu"
        disp.release("gpu", ok=True, status_code=200, latency_ms=10)


def test_reload_timeout_restores_dispatch_and_preserves_active_lease(svc: PanelServices) -> None:
    _add(svc, "gpu", "chat-model")
    svc.db.create_lease(lease_id="lease", worker_id="gpu", assignee_name="sample", lease_type="api")
    disp = svc.gateway.dispatcher
    disp.acquire(only_worker_id="gpu")
    with (
        patch.object(svc.cluster, "start"),
        patch.object(svc.cluster, "shutdown") as shutdown,
        patch.object(svc.runtime, "checkpoint_for_reload") as checkpoint,
        patch.object(svc, "_reload_callback") as reload_callback,
    ):
        assert svc.trigger_hot_reload(drain_timeout_seconds=0.01)["reloading"]
        deadline = time.monotonic() + 2
        while svc._reload_in_progress and time.monotonic() < deadline:
            time.sleep(0.005)
        assert not svc._reload_in_progress and not svc.gateway.pool_stats()["reloading"]
        assert disp.in_flight("gpu") == 1
        shutdown.assert_not_called()
        checkpoint.assert_not_called()
        reload_callback.assert_not_called()
    disp.release("gpu", ok=True, status_code=200, latency_ms=10)
    assert disp.acquire(only_worker_id="gpu").id == "gpu"
    disp.release("gpu", ok=True, status_code=200, latency_ms=10)


def test_panel_session_and_exclusive_assignment_protect_dispatch(svc: PanelServices) -> None:
    _add(svc, "gpu", "chat-model")
    disp = svc.gateway.dispatcher
    with TestClient(create_app(svc)) as client:
        assert client.post("/api/auth/login", json={"access_key": AUTH["X-Panel-Key"]}).status_code == 200
        assert client.get("/api/quality").status_code == 200
        disp.acquire()
        url, assignment = "/api/workers/gpu/lease", {"assignee_name": "sample"}
        assert client.post(url, json=assignment).status_code == 409
        disp.release("gpu", ok=True, status_code=200, latency_ms=10)
        assert client.post(url, json=assignment).status_code == 200
        assert not disp.is_draining("gpu")
        with pytest.raises(NoReadyWorkerError):
            disp.acquire()
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/quality").status_code == 401
        assert client.post("/api/playground", json={}).status_code == 401


def test_debugger_never_uses_lease_or_cli_for_voice(svc: PanelServices) -> None:
    _add(svc, "gpu", "voxcpm2", "tts")
    svc.gateway.start()
    req = {"operation": "tts", "model": "voxcpm2", "body": {"input": "test"}}
    with TestClient(create_app(svc), headers=AUTH) as client, patch.object(svc.tunnel_hub, "stream_tts") as calls:
        assert client.post("/api/playground", json=req).status_code == 409
        with pytest.raises(NoReadyWorkerError):
            svc.gateway.dispatcher.acquire(engine="tts")
        with patch.object(svc.tunnel_hub, "is_connected", return_value=True):
            svc.db.create_lease(lease_id="test", worker_id="gpu", assignee_name="test", lease_type="api")
            assert client.post("/api/playground", json=req).status_code == 409
            assert svc.gateway.dispatcher.acquire(engine="tts", only_worker_id="gpu").id == "gpu"
            svc.gateway.dispatcher.release("gpu", ok=True, status_code=200, latency_ms=10)
        calls.assert_not_called()


def test_playground_auth_failover_and_quality(svc: PanelServices) -> None:
    for wid in ("one", "two"):
        _add(svc, wid, "chat-model")
    prompt = "private text"
    request = {
        "model": "chat-model",
        "operation": "chat",
        "body": {"messages": [{"role": "user", "content": prompt}], "stream": True},
    }
    stream = [("status", b"200"), ("event", b"data: first"), ("event", b"data: [DONE]")]
    with (
        TestClient(create_app(svc)) as client,
        patch.object(svc.tunnel_hub, "is_connected", return_value=True),
        patch.object(
            svc.tunnel_hub,
            "stream_chat",
            side_effect=[
                ConnectionError("disconnect"),
                iter(stream),
                iter([("status", b"422"), ("body", b'{"error":"test"}')]),
            ],
        ) as chat,
    ):
        assert client.post("/api/playground", json=request).status_code == 401
        assert client.get("/api/quality").status_code == 401
        client.headers.update(AUTH)
        assert client.post("/api/playground", json=request).status_code == 503
        assert not svc.gateway.is_running
        svc.gateway.start()
        assert client.post("/api/playground", json=request, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert client.post("/api/playground", json=request | {"path": "unexpected"}).status_code == 400
        assert client.post("/api/playground", json=request | {"model": "missing"}).status_code == 409
        chat.assert_not_called()
        event = client.post("/api/playground", json=request)
        assert event.headers["content-type"].startswith("text/event-stream")
        assert event.text == "data: first\n\ndata: [DONE]\n\n"
        error = client.post("/api/playground", json=request)
        assert error.status_code == 422 and error.json() == {"error": "test"}
        assert svc.gateway.drain(1) == 0
        stats = client.get("/api/quality?minutes=15")
        assert prompt not in stats.text
        assert svc.vault.get_or_create_channel_key() not in stats.text
        [row] = stats.json()["rows"]
        assert (row["requests"], row["attempts"], row["retries"], row["succeeded"], row["failed"]) == (2, 3, 1, 1, 1)
        assert row["streams"] == 1 and row["first_event_ms"] >= 0


def test_playground_laya_audio_and_avatar(svc: PanelServices) -> None:
    for kind, alias in (("laya", "laya"), ("tts", "voxcpm2"), ("flashhead", "flashhead-lite")):
        _add(svc, kind, alias, kind)
    svc.gateway.start()

    def reply(data: bytes, mime: str):
        return iter([("headers", json.dumps({"Content-Type": mime}).encode()), ("status", b"200"), ("body", data)])

    with (
        TestClient(create_app(svc), headers=AUTH) as client,
        patch.object(svc.tunnel_hub, "is_connected", return_value=True),
        patch.object(svc.tunnel_hub, "stream_systemone", return_value=reply(b'{"answer":1}', "application/json")),
        patch.object(svc.tunnel_hub, "stream_tts", return_value=reply(b"wave", "audio/wav")),
        patch.object(
            svc.tunnel_hub,
            "stream_avatar",
            side_effect=[reply(b"{}", "application/json"), reply(b"video", "video/mp4")],
        ),
    ):

        def call(operation, model, **body):
            return client.post("/api/playground", json={"operation": operation, "model": model, "body": body})

        assert call("laya", "laya", state={"text": "test"}, questions={}).json() == {"answer": 1}
        assert call("tts", "voxcpm2", input="hi").content == b"wave"
        aid = "preview-" + "0" * 24
        assert call("prepare", "flashhead-lite", avatar_id=aid, image_b64="iVBORw0KGgo=").json() == {}
        assert call("render", "flashhead-lite", avatar_id=aid, audio_b64="UklGRgAAAABXQVZF").content == b"video"
        assert svc.gateway.drain(1) == 0


def test_quality_window_uses_aggregates() -> None:
    with patch("colab_panel.gateway.time.time", return_value=600) as clock:
        metrics = GatewayQuality()
        metrics.record(_InferenceSample("llama_cpp", "model", ok=True, attempts=2, queue_ms=40, first_event_ms=65))
        clock.return_value = 1800
        metrics.record(_InferenceSample("llama_cpp", "model", ok=False, attempts=0, queue_ms=60))
        [recent] = metrics.snapshot(15)["rows"]
        [all_time] = metrics.snapshot(60)["rows"]
        assert recent["requests"] == 1 and recent["first_event_ms"] is None
        assert all_time["requests"] == 2 and all_time["first_event_ms"] == 65
        assert all_time["queue_ms"] == 50 and all_time["retries"] == 1
