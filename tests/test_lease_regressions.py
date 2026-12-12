"""Lease lifecycle regressions using temporary SQLite files and simulated workers."""

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from colab_panel.app import PanelServices, create_app
from colab_panel.config import AppConfig
from colab_panel.db import LeaseConflict, PanelDatabase
from colab_panel.storage import CredentialVault
from tests.test_panel import MemorySecretStore


@pytest.fixture
def svc(tmp_path: Path) -> PanelServices:
    cfg = AppConfig(data_root=tmp_path, gateway_port=0, use_wsl=False)
    services = PanelServices(cfg, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    services.db.upsert_account("primary", "demo", None)
    for wid, engine in (("api", "llama_cpp"), ("dev", "ssh")):
        services.db.create_worker(
            worker_id=wid, account_id="primary", session_name=wid, requested_gpu="A100", engine=engine
        )
        services.runtime.mark_worker_ready_for_test(wid)
    return services


def test_legacy_lease_migration_preserves_leases_and_is_repeatable(svc: PanelServices) -> None:
    svc.db.create_lease(lease_id="active", worker_id="api", lease_type="api", assignee_name="a", exclusive=False)
    svc.db.create_lease(lease_id="revoked", worker_id="dev", lease_type="ssh", assignee_name="b")
    svc.db.revoke_lease("revoked")
    with closing(sqlite3.connect(svc.config.db_path)) as conn, conn:
        conn.execute("UPDATE workers SET in_pool = 1")
        conn.execute("ALTER TABLE worker_leases DROP COLUMN exclusive")
    for _ in range(2):
        migrated = PanelDatabase(svc.config.db_path)
        assert len(migrated.list_leases()) == 2
        [active] = migrated.list_leases(active_only=True)
        assert active.id == "active" and active.exclusive
        assert not migrated.get_worker("api").in_pool
        assert migrated.get_worker("dev").in_pool


def test_exclusive_assignment_is_atomic_across_connections(svc: PanelServices) -> None:
    dbs = (svc.db, PanelDatabase(svc.config.db_path))
    barrier = threading.Barrier(2, timeout=5)

    def assign(index: int) -> bool:
        barrier.wait()
        try:
            dbs[index].create_lease(lease_id=str(index), worker_id="api", lease_type="api", assignee_name="demo")
        except LeaseConflict:
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(assign, range(2))) == [False, True]
    assert not svc.db.get_worker("api").in_pool
    [lease] = svc.db.list_leases(active_only=True)
    assert lease.exclusive
    svc.db.revoke_lease(lease.id, return_to_pool=True)

    # A failed INSERT must also roll back the earlier UPDATE of in_pool.
    with pytest.raises(sqlite3.IntegrityError):
        svc.db.create_lease(lease_id=lease.id, worker_id="api", lease_type="api", assignee_name="demo")
    assert svc.db.get_worker("api").in_pool
    assert not svc.db.list_leases(active_only=True)


def test_exclusive_blocks_sharing_pool_and_repeated_revocation(svc: PanelServices) -> None:
    with TestClient(create_app(svc)) as client, patch.object(svc.runtime, "stop_worker") as stop:
        url = "/api/workers/api/lease"
        first = client.post(url, json={"assignee_name": "a"}).json()["lease"]
        assert first["exclusive"] is True
        for exclusive in (True, False):
            assert client.post(url, json={"assignee_name": "b", "exclusive": exclusive}).status_code == 409
        assert client.put("/api/workers/api/policy", json={"in_pool": True}).status_code == 409
        assert client.put("/api/workers/api/policy", json={"max_concurrency": 2}).status_code == 200
        assert not svc.db.get_worker("api").in_pool
        endpoint = f"/api/leases/{first['id']}"
        assert client.delete(endpoint + "?return_to_pool=true").status_code == 200
        assert svc.db.get_worker("api").in_pool
        assert client.post(url, json={"assignee_name": "b"}).status_code == 200
        assert client.delete(endpoint + "?return_to_pool=true").status_code == 200
        assert client.delete(endpoint + "?stop_worker=true").status_code == 200
        stop.assert_not_called()
        assert not svc.db.get_worker("api").in_pool


def test_shared_leases_do_not_restore_or_stop_another_assignment(svc: PanelServices) -> None:
    svc.db.update_worker("api", in_pool=False)
    with TestClient(create_app(svc)) as client, patch.object(svc.runtime, "stop_worker") as stop:
        url = "/api/workers/api/lease"
        first = client.post(url, json={"assignee_name": "a", "exclusive": False, "allow_stop": True}).json()
        assert not first["lease"]["exclusive"]
        assert client.post(url, json={"assignee_name": "b", "exclusive": False}).status_code == 200
        assert client.post(url, json={"assignee_name": "c", "exclusive": True}).status_code == 409
        token = first["credentials"]["share_url"].rsplit("/", 1)[-1]
        assert client.post(f"/api/share/{token}/stop").status_code == 409
        assert client.delete(f"/api/leases/{first['lease']['id']}?return_to_pool=true").status_code == 200
        assert not svc.db.get_worker("api").in_pool
        assert len(svc.db.list_leases(active_only=True)) == 1
        stop.assert_not_called()


def test_reaper_skips_reassigned_and_already_revoked_lease(svc: PanelServices) -> None:
    now = int(time.time())
    old = svc.db.create_lease(
        lease_id="old", worker_id="api", lease_type="api", assignee_name="a", created_at=now - 2, expires_at=now
    )
    svc.db.create_lease(lease_id="new", worker_id="api", lease_type="api", assignee_name="b")
    with patch.object(svc.runtime, "stop_worker") as stop:
        assert svc.runtime.reap_expired_leases(now=now) == ["old"]
        with patch.object(svc.db, "list_expired_active_leases", return_value=[old]):
            assert svc.runtime.reap_expired_leases(now=now) == []
        stop.assert_not_called()
    assert [r.id for r in svc.db.list_leases(active_only=True)] == ["new"]


def test_ssh_requires_confirmation_and_rolls_back_failures(svc: PanelServices) -> None:
    hub = svc.tunnel_hub
    url = "/api/workers/dev/lease"
    body = {"assignee_name": "member", "lease_type": "ssh", "exclusive": False}
    with (
        TestClient(create_app(svc)) as client,
        patch.object(hub, "open_ssh_forwarder", return_value=22111) as start,
        patch.object(hub, "close_ssh_forwarder") as close,
        patch.object(hub, "rpc", return_value={"ok": False}) as rpc,
    ):
        assert client.post(url, json=body).status_code == 409
        start.assert_not_called()
        with patch.object(hub, "is_connected", return_value=True):
            assert client.post(url, json=body).status_code == 502
            close.assert_called_once_with("dev")
            assert rpc.call_args.args[2]["revoke"]
            assert svc.db.get_worker("dev").in_pool
            assert not svc.db.list_leases()
            rpc.return_value = {"ok": True}
            with patch.object(svc.db, "create_lease", side_effect=LeaseConflict("conflict")):
                assert client.post(url, json=body).status_code == 409
            assert close.call_count == 2
            assert rpc.call_args.args[2]["revoke"]
            assert svc.db.get_worker("dev").in_pool
            rpc.reset_mock()
            lease = client.post(url, json=body).json()["lease"]
            assert lease["exclusive"] is True
            assert client.post(url, json=body).status_code == 409
            rpc.assert_called_once()
            assert client.delete(f"/api/leases/{lease['id']}?return_to_pool=true").status_code == 200
            assert not svc.db.get_worker("dev").in_pool
