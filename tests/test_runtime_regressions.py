"""Offline regression tests for allocation cancellation and mixed-engine clusters."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from colab_panel.cluster import ClusterOrchestrator
from colab_panel.config import AppConfig
from colab_panel.db import PanelDatabase
from colab_panel.runtime import RuntimeManager
from colab_panel.storage import CredentialVault


@pytest.fixture
def runtime(tmp_path: Path) -> RuntimeManager:
    cfg = AppConfig(data_root=tmp_path, use_wsl=False)
    db = PanelDatabase(cfg.db_path)
    db.upsert_account("primary", "test@example.org", "primary")
    rt = RuntimeManager(cfg, db)
    rt.FRESH_SESSION_WARMUP_SECONDS = 0
    return rt


@pytest.mark.parametrize(
    ("outcome", "cancel", "reload", "expected_phase", "actions"),
    [
        ("allocated", True, False, "stopped", ["new", "stop"]),
        ("allocated", True, True, "stopped", ["new", "stop"]),
        ("timeout", True, False, "stopped", ["new", "stop"]),
        ("no_stock", True, False, "stopped", ["new"]),
        ("stop_failed", True, False, "offline", ["new", "stop"]),
        ("allocated", False, True, "preparing", ["new"]),
        ("no_stock", False, True, "hunting", ["new"]),
    ],
)
def test_hunt_inflight_cancel_or_reload(
    runtime: RuntimeManager, outcome: str, cancel: bool, reload: bool, expected_phase: str, actions: list[str]
) -> None:
    started, proceed, done = threading.Event(), threading.Event(), threading.Event()
    calls: list[tuple[str, str]] = []
    run_start_job = runtime._run_start_job

    def run_job(*args):
        try:
            run_start_job(*args)
        finally:
            done.set()

    def fake_cli(cmd: list[str], **kwargs):
        index = cmd.index("-s")
        action = cmd[index - 1]
        calls.append((action, cmd[index + 1]))
        if action == "new":
            started.set()
            assert proceed.wait(5)
            if outcome == "timeout":
                raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
            if outcome == "no_stock":
                return subprocess.CompletedProcess(cmd, 1, "HTTP 503")
        elif outcome == "stop_failed":
            return subprocess.CompletedProcess(cmd, 1, "CLI dependency not found")
        return subprocess.CompletedProcess(cmd, 0, "OK")

    with (
        patch.object(runtime, "_run_start_job", side_effect=run_job),
        patch.object(runtime, "_notify_bark") as notify,
        patch("colab_panel.runtime.subprocess.run", side_effect=fake_cli),
        patch("colab_panel.runtime.subprocess.Popen", side_effect=AssertionError("unexpected deployment")) as popen,
    ):
        worker = runtime.hunt_worker("primary", gpu="A100")
        wid = worker["id"]
        try:
            assert started.wait(5)
            if cancel:
                runtime.cancel_hunt(wid)
            if reload:
                runtime.checkpoint_for_reload()
        finally:
            proceed.set()
        assert done.wait(5)
        popen.assert_not_called()
        if cancel:
            notify.assert_not_called()

    assert calls == [(action, worker["session_name"]) for action in actions]
    status = runtime.get_worker_status(wid)
    assert status["phase"] == expected_phase and not status["busy"]
    record = runtime.db.get_worker(wid)
    assert record is not None
    if cancel:
        assert record.desired_state == "stopped"
        assert "取消" in status["message"]
        restored = RuntimeManager(runtime.config, runtime.db)
        assert restored.get_worker_status(wid)["phase"] == expected_phase
        if outcome == "stop_failed":
            assert "释放未确认" in status["message"]
            assert "CLI dependency not found" in status["error"]
            with patch("colab_panel.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "OK")):
                restored._run_stop_job(record)
            assert restored.get_worker_status(wid)["phase"] == "stopped"
    else:
        assert record.desired_state == ("running" if outcome == "allocated" else "hunting")


@pytest.mark.parametrize("preset", ["laya-vega-top", "voxcpm2-2b", "flashhead-pro", "qwen4-ja-fixed"])
def test_cluster_counts_only_default_engine_and_keeps_account_limit(runtime: RuntimeManager, preset: str) -> None:
    profile = runtime.model_store.save_profile({"preset_id": preset})
    vault = Mock(spec=CredentialVault)
    vault.has_grant.return_value = True
    cluster = ClusterOrchestrator(runtime.db, vault, runtime)
    other_engine = "llama_cpp" if profile.engine != "llama_cpp" else "laya"
    for wid, engine, pooled in [("other", other_engine, True), ("private", profile.engine, False)]:
        runtime.db.create_worker(
            worker_id=wid,
            account_id="primary",
            session_name=wid,
            requested_gpu="A100",
            engine=engine,
            in_pool=pooled,
        )
        runtime.mark_worker_ready_for_test(wid)
    cluster.update_config({"enabled": True, "target_replicas": 1, "max_per_account": 4}, reconcile_now=False)
    with patch("colab_panel.runtime.threading.Thread.start") as start:
        (worker,) = cluster.reconcile_once()
        assert worker["engine"] == profile.engine and worker["model_alias"] == profile.alias
        for _ in range(3):
            assert cluster.reconcile_once() == []
        status = cluster.status()
        assert status["active_replicas"] == status["hunting_replicas"] == 1
        assert status["ready_replicas"] == 0
        # Other engines and private workers still count against the account's GPU quota.
        cluster.update_config({"target_replicas": 3, "max_per_account": 3})
        start.assert_called_once()

    with patch.object(runtime, "cancel_hunt") as cancel_hunt, patch.object(runtime, "stop_worker") as stop_worker:
        cluster.stop_cluster(cancel_hunts=True, stop_workers=True)
        cancel_hunt.assert_called_once_with(worker["id"])
        stop_worker.assert_not_called()


def test_heartbeat_session_not_found_marks_zombie_worker_offline(runtime: RuntimeManager) -> None:
    runtime.db.create_worker(
        worker_id="w_zombie",
        account_id="primary",
        session_name="ssh-t4-zombie",
        requested_gpu="T4",
        engine="ssh",
    )
    runtime.mark_worker_ready_for_test("w_zombie")
    missing_out = "[colab] Session 'ssh-t4-zombie' not found.\n"

    # If direct WS tunnel is still alive, do not falsely evict on transient CLI error.
    tunnel_mock = Mock()
    tunnel_mock.is_connected.return_value = True
    runtime.tunnel_hub = tunnel_mock
    with patch("colab_panel.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 1, missing_out)):
        assert runtime._send_worker_heartbeat("w_zombie") is False
    assert runtime.get_worker_status("w_zombie")["phase"] == "ready"

    # Once direct WS tunnel is also disconnected, Session not found immediately evicts the zombie worker.
    tunnel_mock.is_connected.return_value = False
    with patch("colab_panel.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 1, missing_out)):
        assert runtime._send_worker_heartbeat("w_zombie") is False
    st = runtime.get_worker_status("w_zombie")
    assert st["phase"] == "offline"
    rec = runtime.db.get_worker("w_zombie")
    assert rec is not None and rec.desired_state == "stopped" and rec.last_phase == "offline"


def test_accelerator_entitlement_rejection_stops_hunt_and_cluster_skips_or_downgrades(
    runtime: RuntimeManager,
) -> None:
    runtime.db.upsert_account("limited", "limited@example.org", "limited")
    runtime.db.record_sample("primary", 2500.0, 0.0, 0)
    runtime.db.record_sample("limited", 160.0, 0.0, 0)

    rejected_msg = (
        "[colab] Backend rejected accelerator 'H100'. "
        "You may not have quota or entitlement for this accelerator on your account.\n"
    )
    done = threading.Event()
    orig_run = runtime._run_start_job

    def wrapped_run(*args):
        try:
            orig_run(*args)
        finally:
            done.set()

    calls = 0

    def fake_cli(cmd: list[str], **kwargs):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 1, rejected_msg)

    with (
        patch.object(runtime, "_run_start_job", side_effect=wrapped_run),
        patch("colab_panel.runtime.subprocess.run", side_effect=fake_cli),
    ):
        w = runtime.hunt_worker("limited", gpu="H100", interval_seconds=10)
        assert done.wait(5)

    # Stopped immediately after 1 attempt instead of infinite retries!
    assert calls == 1
    st = runtime.get_worker_status(w["id"])
    assert st["phase"] == "failed"
    assert "准入权限" in (st["error"] or "")
    assert runtime.is_gpu_rejected_for_account("limited", "H100") is True
    assert runtime.is_gpu_rejected_for_account("limited", "A100") is False

    # ClusterOrchestrator excludes 'limited' when gpu_priority is H100-only, and downgrades it to A100 when A100 is allowed.
    vault = Mock(spec=CredentialVault)
    vault.has_grant.return_value = True
    cluster = ClusterOrchestrator(runtime.db, vault, runtime)
    cluster.update_config(
        {"enabled": True, "target_replicas": 4, "gpu_priority": ["H100"], "max_per_account": 2},
        reconcile_now=False,
    )
    assert cluster.status()["eligible_accounts"] == 1
    with patch("colab_panel.runtime.threading.Thread.start"):
        launched_h100 = cluster.reconcile_once()
    assert len(launched_h100) == 2
    assert all(item["account_id"] == "primary" and item["requested_gpu"] == "H100" for item in launched_h100)

    cluster.update_config({"gpu_priority": ["H100", "A100"]}, reconcile_now=False)
    assert cluster.status()["eligible_accounts"] == 2
    with patch("colab_panel.runtime.threading.Thread.start"):
        launched_fallback = cluster.reconcile_once()
    assert len(launched_fallback) == 2
    assert all(item["account_id"] == "limited" and item["requested_gpu"] == "A100" for item in launched_fallback)

