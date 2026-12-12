"""Offline checks for deployment choices, pause durability and in-flight allocation races."""
from __future__ import annotations

import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from colab_panel.app import PanelServices, create_app
from colab_panel.config import AppConfig
from colab_panel.runtime import RuntimeManager
from colab_panel.storage import CredentialVault
from tests.test_panel import MemorySecretStore


@pytest.fixture
def panel(tmp_path: Path) -> PanelServices:
    cfg = AppConfig(data_root=tmp_path, use_wsl=False, gateway_port=0)
    svc = PanelServices(cfg, vault=CredentialVault(tmp_path, store=MemorySecretStore()))
    svc.db.upsert_account("primary", "Test", "a" * 24)
    return svc


def wait_state(rt, wid, condition):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        state = rt.get_worker_status(wid)
        if condition(state):
            return state
        time.sleep(0.01)
    pytest.fail(f"Task did not converge: {state}")


def test_pause_resume_and_cluster_reservation(panel: PanelServices) -> None:
    rt = panel.runtime
    with (
        patch("colab_panel.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 1, "503 secret")) as cli,
        TestClient(create_app(panel)) as client,
    ):
        task = client.post("/api/accounts/primary/hunt", json={
            "gpu": "T4", "model_preset": "laya-vega-top", "interval_seconds": 300,
        }).json()["worker"]
        wid = task["id"]
        waiting = wait_state(rt, wid, lambda st: st["next_attempt_at"] is not None)
        assert waiting["last_attempt_at"] < waiting["next_attempt_at"]
        assert waiting["failure_category"] == "capacity"
        assert "secret" not in str(waiting["hunt_history"])
        assert client.post(f"/api/workers/{wid}/pause-hunt").status_code == 200
        st = wait_state(rt, wid, lambda row: not row["busy"])
        assert st["paused"] and not st["hunting"] and st["next_attempt_at"] is None
        assert client.post(f"/api/workers/{wid}/restart").status_code == 400
        assert rt.checkpoint_for_reload()["hunting_saved"] == 0
        restored = RuntimeManager(panel.config, panel.db)
        assert restored.resume_persistent_tasks()["resumed_hunts"] == 0
        assert restored.get_worker_status(wid)["hunt_history"] == waiting["hunt_history"]
        panel.model_store.save_profile({"preset_id": "laya-vega-top"})
        # Keep the background reconciler disabled, and drive a single tick in isolation.
        cluster = type(panel.cluster)(panel.db, panel.vault, restored)
        with patch.object(panel.vault, "has_grant", return_value=True):
            cluster.update_config({"enabled": True, "target_replicas": 1}, reconcile_now=False)
            assert cluster.reconcile_once() == []
            assert cluster.status()["paused_replicas"] == 1
            cluster.stop_cluster(cancel_hunts=False)
        cli.assert_called_once()
        restored.resume_hunt(wid)
        with pytest.raises(RuntimeError):
            restored.resume_hunt(wid)
        second = wait_state(restored, wid, lambda st: st["next_attempt_at"] is not None)
        assert second["hunt_attempt"] == 2
        restored.pause_hunt(wid)
        wait_state(restored, wid, lambda st: not st["busy"])
        assert restored.cancel_hunt(wid)["phase"] == "stopped"
        assert cli.call_count == 2


@pytest.mark.parametrize("result", ["allocated", "timeout", "release_failed", "no_stock"])
def test_pause_with_pending_allocation(panel: PanelServices, result: str) -> None:
    entered, proceed = threading.Event(), threading.Event()
    actions = []
    rt = panel.runtime

    def fake_cli(cmd, **kw):
        action = cmd[cmd.index("-s") - 1]
        actions.append(action)
        if action == "new":
            entered.set()
            assert proceed.wait(4)
            if result == "timeout":
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            if result == "no_stock":
                return subprocess.CompletedProcess(cmd, 1, "HTTP 503")
        elif result == "release_failed":
            return subprocess.CompletedProcess(cmd, 1, "Stop failed")
        return subprocess.CompletedProcess(cmd, 0, "OK")

    with (
        patch("colab_panel.runtime.subprocess.run", side_effect=fake_cli),
        patch("colab_panel.runtime.subprocess.Popen", side_effect=AssertionError("No bootstrap allowed")) as deploy,
    ):
        wid = rt.hunt_worker("primary", gpu="A100")["id"]
        try:
            assert entered.wait(4)
            assert rt.pause_hunt(wid)["busy"]
            with pytest.raises(RuntimeError):
                rt.resume_hunt(wid)
            rt.checkpoint_for_reload()
            assert panel.db.get_worker(wid).desired_state == "paused"
        finally:
            proceed.set()
        st = wait_state(rt, wid, lambda s: not s["busy"])
        assert st["paused"] and st["hunt_history"][-1]["interrupted"]
        assert st["phase"] == ("offline" if result == "release_failed" else "paused")
        restored = RuntimeManager(panel.config, panel.db)
        assert restored.resume_persistent_tasks()["resumed_hunts"] == 0
        assert restored.get_worker_status(wid)["phase"] == st["phase"]
        if result == "release_failed":
            with pytest.raises(RuntimeError):
                restored.resume_hunt(wid)
        assert actions == (["new"] if result == "no_stock" else ["new", "stop"])
        deploy.assert_not_called()


def test_deployment_templates_and_metadata(panel: PanelServices) -> None:
    panel.db.create_worker(worker_id="w1", account_id="primary", session_name="demo", requested_gpu="A100")
    with TestClient(create_app(panel)) as client:
        item = {"name": "T4 Laya", "config": {"gpu": "T4", "model_preset": "laya-vega-top", "idle_minutes": 12}}
        api = "/api/deployment-templates"
        model = client.get("/api/model").json()
        assert model["recommended_concurrency"]["laya"]["T4"] == 12
        assert model["default_presets"]["T4"] == "laya-vega-top"
        assert client.put(api, json=item).json()["templates"][0]["config"]["max_concurrency"] == 12
        assert client.put(api + "/last", json=item["config"]).status_code == 200
        assert client.get(api).json()["last"]["max_concurrency"] == 12
        assert client.delete(api, params={"name": item["name"]}).json()["templates"] == []
        assert client.put(api + "/last", json={**item["config"], "api_key": "unexpected"}).status_code == 422
        assert client.patch("/api/workers/w1/details", json={"name": "测试卡"}).status_code == 200
        assert client.patch("/api/workers/w1/details", json={"pinned": True}).status_code == 200
        assert client.patch("/api/workers/missing/details", json={"pinned": True}).status_code == 404
        worker = client.get("/api/workers?log_workers=").json()["workers"][0]
        assert worker["name"] == "测试卡" and worker["pinned"]
        assert worker["requested_gpu"] == "A100"
        assert panel.db.list_workers()[0].session_name == "demo"


@pytest.mark.parametrize("action", ["workers", "hunt"])
def test_deployment_id_claimed_once(panel: PanelServices, action: str) -> None:
    with (
        patch.object(panel.runtime, "_run_start_job"),
        TestClient(create_app(panel)) as client,
        ThreadPoolExecutor(4) as pool,
    ):
        def submit(_):
            return client.post(f"/api/accounts/primary/{action}", headers={"X-Deployment-Id": "abc123-hunt-once"},
                               json={"gpu": "T4", "model_preset": "laya-vega-top"}).status_code

        assert sorted(pool.map(submit, range(4))) == [200, 409, 409, 409]
        assert len(panel.db.list_workers()) == 1
        assert panel.db.list_workers()[0].max_concurrency == 12
