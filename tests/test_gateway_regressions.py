"""Offline gateway dispatch, queue and accounting regressions."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from colab_panel.config import AppConfig
from colab_panel.db import PanelDatabase
from colab_panel.gateway import GatewayService, PoolBusyError, WorkerPoolDispatcher
from colab_panel.runtime import RuntimeManager
from colab_panel.storage import CredentialVault
from colab_panel.worker_tunnel import WorkerTunnelHub


@pytest.fixture
def gateway(tmp_path: Path) -> GatewayService:
    config = AppConfig(data_root=tmp_path, gateway_port=0, use_wsl=False, gateway_queue_timeout=3)
    db = PanelDatabase(config.db_path)
    db.upsert_account("primary", "Test", None)
    vault = Mock(spec=CredentialVault)
    vault.get_or_create_channel_key.return_value = "local-key"
    hub = Mock(spec=WorkerTunnelHub)
    hub.is_connected.return_value = True
    hub.connected_worker_ids.return_value = set()
    hub.connection_info.return_value = None
    return GatewayService(
        config,
        db,
        vault,
        RuntimeManager(config, db),
        tunnel_hub=hub,
        popen_factory=Mock(side_effect=FileNotFoundError("CLI unavailable")),
    )


@pytest.fixture
def client(gateway: GatewayService) -> Iterator[httpx.Client]:
    gateway.start()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{gateway.bound_port}",
            headers={"Authorization": "Bearer local-key"},
            trust_env=False,
        ) as session:
            yield session
    finally:
        gateway.stop()


def _ready(gateway: GatewayService, worker_id: str, engine: str = "llama_cpp", alias: str = "test-model") -> None:
    gateway.db.create_worker(
        worker_id=worker_id,
        account_id="primary",
        session_name=worker_id,
        requested_gpu="A100",
        engine=engine,
        model_alias=alias,
    )
    gateway.runtime.mark_worker_ready_for_test(worker_id)


def _lease(gateway: GatewayService, client: httpx.Client) -> None:
    token = "sk-share-example"
    gateway.db.create_lease(
        lease_id="lease",
        worker_id="gpu",
        lease_type="api",
        assignee_name="user",
        api_key_hash=hashlib.sha256(token.encode()).hexdigest(),
    )
    client.headers["Authorization"] = f"Bearer {token}"


CHAT = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
AVATAR = {"image_b64": "YQ=="}


@pytest.mark.parametrize(
    "engine,route,payload,stream",
    [
        ("llama_cpp", "/v1/chat/completions", CHAT, "stream_chat"),
        ("laya", "/v1/systemone", {}, "stream_systemone"),
        ("tts", "/v1/audio/speech", {"input": "hi"}, "stream_tts"),
        ("flashhead", "/v1/avatar/prepare", AVATAR, "stream_avatar"),
    ],
)
def test_exception_releases_slot_and_only_completed_calls_count(
    gateway: GatewayService, client: httpx.Client, engine: str, route: str, payload: dict, stream: str
) -> None:
    _ready(gateway, "gpu", engine)
    _lease(gateway, client)
    assert gateway.tunnel_hub is not None
    if engine in ("llama_cpp", "laya"):
        gateway.tunnel_hub.is_connected.return_value = False  # the fake CLI cannot start
    else:
        getattr(gateway.tunnel_hub, stream).side_effect = RuntimeError("upstream failed")
    assert client.post(route, json=payload).status_code == 503
    assert gateway.drain(0) == 0
    assert gateway.db.get_lease("lease").served_requests == 0
    assert gateway.runtime.get_worker_status("gpu")["phase"] == "ready"

    gateway.tunnel_hub.is_connected.return_value = True
    getattr(gateway.tunnel_hub, stream).side_effect = [
        iter([("status", b"500"), ("body", b"{}")]),
        iter([("status", b"200"), ("body", b"{}")]),
    ]
    assert client.post(route, json=payload).status_code == 500
    assert client.post(route, json=payload).status_code == 200
    assert gateway.db.get_lease("lease").served_requests == 1
    metrics = gateway.pool_stats()["per_worker"]["gpu"]
    assert (metrics["in_flight"], metrics["served"], metrics["failed"]) == (0, 1, 2)


def test_partial_response_is_never_replayed(gateway: GatewayService, client: httpx.Client) -> None:
    _ready(gateway, "a")
    _ready(gateway, "b")

    def partial(*args, **kwargs):
        yield "status", b"200"
        yield "event", b"data: first"
        raise ValueError("malformed upstream frame")

    gateway.tunnel_hub.stream_chat.side_effect = partial
    result = client.post("/v1/chat/completions", json={**CHAT, "stream": True})
    assert result.status_code == 200
    assert result.content == b"data: first\n\n"
    assert gateway.tunnel_hub.stream_chat.call_count == 1
    assert gateway.drain(0) == 0
    assert gateway.pool_stats()["total_failed"] == 1


def test_pre_header_exception_retries_on_another_worker(gateway: GatewayService, client: httpx.Client) -> None:
    _ready(gateway, "a", engine="tts")
    _ready(gateway, "b", engine="tts")
    # A non-Latin-1 value cannot be emitted by BaseHTTPRequestHandler.
    gateway.tunnel_hub.stream_tts.side_effect = [
        iter([("status", b"200"), ("headers", '{"X-Voice":"语音"}'.encode()), ("chunk", b"invalid")]),
        iter([("status", b"200"), ("chunk", b"second")]),
    ]
    result = client.post("/v1/audio/speech", json={"input": "hi"})
    assert result.status_code == 200
    assert result.content == b"second"
    assert {call.args[0] for call in gateway.tunnel_hub.stream_tts.call_args_list} == {"a", "b"}
    assert gateway.drain(0) == 0
    assert gateway.pool_stats()["total_failed"] == 1


def _wait_queued(dispatcher: WorkerPoolDispatcher, count: int) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        with dispatcher._cond:
            if len(dispatcher._waiters) == count:
                return
        time.sleep(0.001)
    pytest.fail(f"expected {count} waiting requests")


def _release(dispatcher: WorkerPoolDispatcher, worker_id: str, latency: float = 10) -> None:
    dispatcher.release(worker_id, ok=True, status_code=200, latency_ms=latency)


def test_revoked_queued_lease_cannot_reach_the_worker(gateway: GatewayService, client: httpx.Client) -> None:
    _ready(gateway, "gpu")
    _lease(gateway, client)
    disp = gateway.dispatcher
    slot = disp.acquire(only_worker_id="gpu")
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(client.post, "/v1/chat/completions", json=CHAT)
        _wait_queued(disp, 1)
        gateway.db.revoke_lease("lease")
        _release(disp, slot.id)
        assert result.result(timeout=3).status_code == 401
    gateway.tunnel_hub.stream_chat.assert_not_called()
    assert gateway.drain(0) == 0


def test_only_oldest_matching_waiter_requeries_and_acquires(
    gateway: GatewayService, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ready(gateway, "a")
    _ready(gateway, "b", alias="other")
    disp = gateway.dispatcher
    disp.acquire(model="test-model")
    disp.acquire(model="other")
    lookup = Mock(wraps=gateway.runtime.get_ready_pool_workers)
    monkeypatch.setattr(gateway.runtime, "get_ready_pool_workers", lookup)
    with ThreadPoolExecutor(max_workers=9) as pool:
        pinned = pool.submit(disp.acquire, only_worker_id="a")
        _wait_queued(disp, 1)
        requests = []
        for i in range(8):
            requests.append(pool.submit(disp.acquire, model="other"))
            _wait_queued(disp, i + 2)
        for future in requests:
            _release(disp, "b")
            assert future.result(timeout=1).id == "b"
        assert not pinned.done()
        _release(disp, "a")
        assert pinned.result(timeout=1).id == "a"
        _release(disp, "a")
        _release(disp, "b")
    # One initial lookup and one wake-up per request, with room for a periodic refresh on a slow CI host.
    assert lookup.call_count <= 24
    assert gateway.pool_stats()["queued_requests"] == 0
    assert gateway.drain(0) == 0


def test_timeout_removes_waiter(gateway: GatewayService) -> None:
    _ready(gateway, "a")
    disp = gateway.dispatcher
    disp.queue_timeout_seconds = 0.02
    disp.acquire()
    with pytest.raises(PoolBusyError):
        disp.acquire()
    assert gateway.pool_stats()["queued_requests"] == 0
    _release(disp, "a")
    assert disp.acquire().id == "a"
    _release(disp, "a")


def test_latency_bias_is_bounded_and_preserves_affinity(gateway: GatewayService) -> None:
    _ready(gateway, "slow")
    _ready(gateway, "fast")
    disp = gateway.dispatcher
    slow = disp.acquire(exclude_ids={"fast"}, prefix_key="repeat")
    _release(disp, slow.id, 1000)
    fast = disp.acquire(exclude_ids={"slow"})
    _release(disp, fast.id)
    choices = []
    for _ in range(5):
        worker = disp.acquire()
        choices.append(worker.id)
        _release(disp, worker.id, 1000 if worker.id == "slow" else 10)
    assert choices[0] == "fast"
    assert 0 < choices.count("slow") < choices.count("fast")
    assert disp.acquire(prefix_key="repeat").id == "slow"
    _release(disp, "slow")
