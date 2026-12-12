"""Exercise destructive panel actions with isolated workers and no Colab CLI."""

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from colab_panel import operations
from colab_panel.app import PanelServices, create_app
from colab_panel.config import AppConfig
from colab_panel.gateway import NoReadyWorkerError
from colab_panel.storage import CredentialVault
from tests.test_panel import MemorySecretStore

STOP = "/api/workers/stop-all"
ACCOUNT_A = "a" * 24
ACCOUNT_B = "b" * 24


def _ready(svc: PanelServices, wid: str, account: str = ACCOUNT_A) -> None:
    svc.db.create_worker(worker_id=wid, account_id=account, session_name=wid, requested_gpu="A100")
    svc.runtime.mark_worker_ready_for_test(wid)


@pytest.fixture
def svc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PanelServices:
    cfg = AppConfig(data_root=tmp_path, access_key="ops-test", use_wsl=False, gateway_port=0)
    services = PanelServices(cfg, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    services.db.upsert_account(ACCOUNT_A, "A", None)
    services.db.upsert_account(ACCOUNT_B, "B", None)
    _ready(services, "a")
    _ready(services, "b", ACCOUNT_B)
    services.cluster.update_config({"enabled": True}, reconcile_now=False)
    monkeypatch.setattr(services.runtime, "stop_worker", Mock(return_value={"phase": "stopping"}))
    return services


@pytest.fixture
def client(svc: PanelServices) -> TestClient:
    # Do not run lifespan. The real orchestrator must never act on these fake workers.
    c = TestClient(create_app(svc))
    assert c.post("/api/auth/login", json={"access_key": "ops-test"}).status_code == 200
    return c


def _preview(client: TestClient, **payload) -> dict:
    result = client.post(STOP + "/preview", json=payload)
    assert result.status_code == 200, result.text
    return result.json()


def _confirm(client: TestClient, plan: dict):
    return client.post(STOP, json={"confirmation_token": plan["confirmation_token"]})


def test_global_scope_includes_skips_hunts_paused_and_cluster(svc: PanelServices, client: TestClient) -> None:
    for wid in ("h", "p", "l", "s"):
        _ready(svc, wid)
    hunt = svc.runtime._states["h"]
    hunt.phase, hunt.hunting, hunt.busy = "hunting", True, True
    hunt.hunt_cancel_event = threading.Event()
    svc.runtime._states["p"].phase = "paused"
    svc.runtime._states["s"].phase = "loading"
    svc.db.create_lease(lease_id="lease", worker_id="l", assignee_name="demo", lease_type="api", api_key_hash="hidden")
    svc.gateway.dispatcher.acquire(only_worker_id="b")
    assert len(client.get(f"/api/workers?account_id={ACCOUNT_B}").json()["workers"]) == 1
    plan = _preview(client)
    assert plan["scope"] == "all" and plan["disable_cluster"]
    rows = {r["id"]: r for r in plan["items"]}
    assert {r["account_label"] for r in rows.values()} == {"A", "B"}
    assert {k: v["action"] for k, v in rows.items()} == {
        "a": "stop",
        "b": "skip",
        "s": "skip",
        "l": "skip",
        "p": "cancel",
        "h": "cancel",
    }
    assert rows["b"]["in_flight"] == 1 and rows["l"]["leases"][0]["assignee"] == "demo"
    assert "hidden" not in str(plan)
    assert svc.cluster.get_config().enabled and not hunt.hunt_cancel_event.is_set()
    svc.runtime.stop_worker.assert_not_called()
    result = _confirm(client, plan).json()
    assert not svc.cluster.get_config().enabled and hunt.hunt_cancel_event.is_set()
    assert result["stopping_workers"] == 1 and result["cancelled_hunts"] == 2
    status = {r["id"]: r["status"] for r in result["results"]}
    assert status["p"] == "completed" and status["a"] == status["h"] == "requested"
    assert status["l"] == status["b"] == status["s"] == "skipped"
    svc.runtime.stop_worker.assert_called_once_with("a")
    assert _confirm(client, plan).status_code == 409
    svc.runtime.stop_worker.assert_called_once()


@pytest.mark.parametrize("change", ["lease", "request", "worker", "cluster", "phase"])
def test_changed_state_has_no_side_effects(svc: PanelServices, client: TestClient, change: str) -> None:
    plan = _preview(client)
    if change == "lease":
        svc.db.create_lease(lease_id="new", worker_id="b", assignee_name="demo", lease_type="api")
    elif change == "request":
        svc.gateway.dispatcher.acquire(only_worker_id="b")
    elif change == "worker":
        _ready(svc, "late")
    elif change == "cluster":
        svc.cluster.update_config({"target_replicas": 2}, reconcile_now=False)
    else:
        svc.runtime._states["b"].phase = "offline"
    result = _confirm(client, plan)
    assert result.status_code == 409 and result.json()["detail"]["changes"]
    svc.runtime.stop_worker.assert_not_called()
    assert svc.cluster.get_config().enabled


def test_confirmation_expiry_session_binding_and_empty_scope(svc: PanelServices, client: TestClient) -> None:
    other = TestClient(client.app)
    assert other.post(STOP + "/preview").status_code == 401
    assert other.post("/api/auth/login", json={"access_key": "ops-test"}).status_code == 200
    assert _confirm(other, _preview(client)).status_code == 409
    with patch.object(operations, "PREVIEW_TTL", 0):
        assert _confirm(client, _preview(client)).status_code == 409
    assert client.post(STOP + "/preview", json={"worker_ids": []}).status_code == 422
    assert client.post(STOP + "/preview", json={"worker_ids": ["missing"]}).status_code == 409
    assert client.post(STOP + "/preview?worker_ids=a").status_code == 422
    assert client.post(STOP + "?confirmation_token=bad").status_code == 422
    assert client.post(STOP, json={}).status_code == 422
    assert client.post(STOP, content="null", headers={"Content-Type": "application/json"}).status_code == 409
    assert svc.cluster.get_config().enabled
    svc.runtime.stop_worker.assert_not_called()


def test_stop_retry_after_failed_pause_preserves_pause(svc: PanelServices, client: TestClient) -> None:
    state = svc.runtime._states["a"]
    state.phase, state.paused = "offline", True
    plan = _preview(client, worker_ids=["a"])
    assert plan["items"][0]["action"] == "stop"
    svc.runtime.stop_worker.return_value = {"phase": "paused", "busy": False}
    [item] = _confirm(client, plan).json()["results"]
    svc.runtime.stop_worker.assert_called_once_with("a")
    assert item["status"] == "completed" and "保持暂停" in item["reason"]


def test_concurrent_confirmation_claims_only_selected_once(svc: PanelServices, client: TestClient) -> None:
    plan = _preview(client, worker_ids=["b", "b"])
    assert len(plan["items"]) == 1 and not plan["disable_cluster"]
    _ready(svc, "unrelated")
    with ThreadPoolExecutor(2) as pool:
        statuses = list(pool.map(lambda _: _confirm(client, plan).status_code, range(2)))
    assert sorted(statuses) == [200, 409]
    svc.runtime.stop_worker.assert_called_once_with("b")
    assert svc.cluster.get_config().enabled


def test_late_activity_during_execution_does_not_expand_scope(svc: PanelServices, client: TestClient) -> None:
    _ready(svc, "c", ACCOUNT_B)
    plan = _preview(client)

    def late_events(wid):
        assert wid == "a"
        _ready(svc, "late")
        svc.db.create_lease(lease_id="new", worker_id="b", assignee_name="demo", lease_type="api")
        svc.gateway.dispatcher.acquire(only_worker_id="c")
        raise RuntimeError("simulated failure")

    svc.runtime.stop_worker.side_effect = late_events
    results = _confirm(client, plan).json()["results"]
    assert {r["id"]: r["status"] for r in results} == {"a": "failed", "b": "skipped", "c": "skipped"}
    svc.runtime.stop_worker.assert_called_once_with("a")
    assert not svc.gateway.pool_stats()["per_worker"]["a"]["draining"]


def test_direct_stop_protects_lease_in_flight_and_dispatch_cleanup(svc: PanelServices, client: TestClient) -> None:
    svc.db.create_lease(lease_id="key", worker_id="a", assignee_name="demo", lease_type="api", exclusive=False)
    with pytest.raises(RuntimeError, match="有效租约"):
        operations.request_stop(svc, "a")
    dispatcher = svc.gateway.dispatcher
    dispatcher.acquire(only_worker_id="b")
    with pytest.raises(RuntimeError, match="在途请求"):
        operations.request_stop(svc, "b")
    for wid in ("a", "b"):
        assert client.post(f"/api/workers/{wid}/stop").status_code == 409
    result = client.post("/api/cluster/stop", json={"cancel_hunts": False, "stop_workers": True})
    assert result.status_code == 200
    svc.runtime.stop_worker.assert_not_called()
    dispatcher.release("b", ok=True, status_code=200, latency_ms=5)
    svc.runtime.stop_worker.side_effect = RuntimeError("simulated failure")
    with pytest.raises(RuntimeError, match="simulated failure"):
        operations.request_stop(svc, "b")
    assert dispatcher.acquire(only_worker_id="b").id == "b"


def test_drains_all_selected_before_waiting_and_rechecks_lease(svc: PanelServices, client: TestClient) -> None:
    dispatcher = svc.gateway.dispatcher
    for wid in ("a", "b"):
        dispatcher.acquire(only_worker_id=wid)
    plan = _preview(client, worker_ids=["a", "b"], drain=True)
    wait = dispatcher.wait_worker_idle
    observed = threading.Event()

    def watch(wid, remaining):
        observed.set()
        return wait(wid, remaining)

    with patch.object(dispatcher, "wait_worker_idle", side_effect=watch), ThreadPoolExecutor(1) as pool:
        pending = pool.submit(_confirm, client, plan)
        assert observed.wait(2)
        assert all(dispatcher.is_draining(wid) for wid in ("a", "b"))
        svc.db.create_lease(lease_id="late", worker_id="a", assignee_name="demo", lease_type="api")
        for wid in ("b", "a"):
            dispatcher.release(wid, ok=True, status_code=200, latency_ms=10)
        results = pending.result(timeout=5).json()["results"]
    assert [r["status"] for r in results] == ["skipped", "requested"]
    svc.runtime.stop_worker.assert_called_once_with("b")
    assert not any(dispatcher.is_draining(wid) for wid in ("a", "b"))


@pytest.mark.parametrize("timeout", [True, False])
def test_scoped_drain_blocks_new_requests_and_restores_on_timeout(
    svc: PanelServices, client: TestClient, timeout: bool
) -> None:
    dispatcher = svc.gateway.dispatcher
    dispatcher.acquire(only_worker_id="a")
    plan = _preview(client, worker_ids=["a"], drain=True, drain_timeout_seconds=0.02 if timeout else 2)
    assert plan["items"][0]["action"] == "drain"
    waiting = threading.Event()
    wait = dispatcher.wait_worker_idle

    def observe(worker_id, remaining):
        waiting.set()
        return wait(worker_id, remaining)

    with patch.object(dispatcher, "wait_worker_idle", side_effect=observe), ThreadPoolExecutor(1) as pool:
        pending = pool.submit(_confirm, client, plan)
        assert waiting.wait(2)
        if not timeout:
            with pytest.raises(NoReadyWorkerError):
                dispatcher.acquire(only_worker_id="a")
            assert dispatcher.acquire(only_worker_id="b").id == "b"
            dispatcher.release("a", ok=True, status_code=200, latency_ms=10)
        [item] = pending.result(timeout=5).json()["results"]
    if timeout:
        assert item["status"] == "skipped" and "恢复路由" in item["reason"]
        svc.runtime.stop_worker.assert_not_called()
        dispatcher.release("a", ok=True, status_code=200, latency_ms=10)
        assert dispatcher.acquire(only_worker_id="a").id == "a"
    else:
        assert item["status"] == "requested"
        svc.runtime.stop_worker.assert_called_once_with("a")


def test_renewal_rechecks_deadline_and_stale_reaper_cannot_stop(svc: PanelServices, client: TestClient) -> None:
    now = int(time.time())
    lease = svc.db.create_lease(
        lease_id="key", worker_id="a", assignee_name="member", lease_type="api", expires_at=now + 60
    )
    path = "/api/leases/key/renew"
    data = {"hours": 3, "expected_expires_at": lease.expires_at}
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: client.post(path, json=data), range(2)))
    assert sorted(r.status_code for r in results) == [200, 409]
    extended = svc.db.get_lease("key")
    assert extended.expires_at == lease.expires_at + 10800
    with patch.object(svc.db, "list_expired_active_leases", return_value=[lease]):
        assert svc.runtime.reap_expired_leases(now=lease.expires_at) == []
    svc.runtime.stop_worker.assert_not_called()
    svc.db.revoke_lease("key")
    assert client.post(path, json={**data, "expected_expires_at": extended.expires_at}).status_code == 409
    svc.db.create_lease(lease_id="old", worker_id="a", assignee_name="other", lease_type="api", expires_at=now - 1)
    assert client.post("/api/leases/old/renew", json={**data, "expected_expires_at": now - 1}).status_code == 409


def test_database_transactions_close_after_commit_and_rollback(svc: PanelServices) -> None:
    with svc.db.transaction() as saved:
        saved.execute("INSERT INTO settings(key, value) VALUES ('test', 'saved')")
    with pytest.raises(sqlite3.ProgrammingError):
        saved.execute("SELECT 1")
    assert svc.db.get_setting("test") == "saved"
    with pytest.raises(RuntimeError), svc.db.transaction() as aborted:
        aborted.execute("UPDATE settings SET value='aborted' WHERE key='test'")
        raise RuntimeError("simulated failure")
    with pytest.raises(sqlite3.ProgrammingError):
        aborted.execute("SELECT 1")
    assert svc.db.get_setting("test") == "saved"
