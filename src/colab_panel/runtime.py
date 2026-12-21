"""Multi-account, multi-GPU async worker lifecycle manager with keep-alive heartbeats."""
from __future__ import annotations

import json
import logging
import os
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .bin_cache import BinaryCacheManager
from .config import ALLOWED_GPUS, AppConfig
from .db import PanelDatabase, WorkerRecord
from .model_config import ModelConfigStore, ModelProfile, recommended_concurrency_for
from .notebook import (
    build_heartbeat_script,
    build_monitor_script,
    build_policy_update_script,
    build_remote_bootstrap_script,
)
from .notify import BarkNotifier
from .worker_tunnel import WorkerTunnelHub
from .workflows import WorkerWorkflows

logger = logging.getLogger(__name__)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _kill_proc_quietly(proc: Any) -> None:
    poll = getattr(proc, "poll", None)
    kill = getattr(proc, "kill", None)
    if callable(kill) and (not callable(poll) or poll() is None):
        try:
            kill()
        except OSError:
            pass
HEARTBEAT_INTERVAL_SECONDS = 360  # 6 minutes (3 full heartbeats before Google Colab's ~20m headless idle kill)
HEARTBEAT_TICK_SECONDS = 30  # check per-worker heartbeat freshness every 30s so reloads never reset timers
HEARTBEAT_RETRY_COOLDOWN_SECONDS = 60  # short retry cooldown after a transient heartbeat failure
HEARTBEAT_RECONNECT_CATCHUP_SECONDS = 300  # immediately send catch-up heartbeat on reconnect if >=5m elapsed
HEARTBEAT_IDLE_SKIP_SECONDS = 75.0  # skip heartbeat right before natural 10m idle release to avoid racing unassign
DIRECT_TELEMETRY_INTERVAL_SECONDS = 20  # auto-refresh VRAM/load/temp over direct WS tunnel
ENTITLEMENT_REJECTION_SETTING_KEY = "rejected_account_gpus"
ENTITLEMENT_REJECTION_TTL_SECONDS = 12 * 3600  # cache hard accelerator entitlement rejections for 12h

FATAL_BOOTSTRAP_MARKERS = (
    "当前运行时没有 NVIDIA GPU",
    "与所选",
    "磁盘不足",
    "模型下载校验失败",
    "服务启动失败",
    "llama.cpp 版本校验未通过",
    "没有找到 nvcc",
    "8080 端口已被占用",
    "18080 端口已被占用",
    "not found",
)

TRANSIENT_EXEC_MARKERS = (
    "Connection was lost",
    "Connection closed",
    "WebSocket",
    "ConnectionReset",
    "RemoteDisconnected",
    "BrokenPipe",
    "EOFError",
    "timed out",
    "Timeout",
    "502",
    "503",
    "504",
    "Kernel died",
    "Kernel restarting",
    "connection_ready",
)


def _allocation_failure(output: str) -> str:
    text = output.lower()
    if "503" in text:
        return "capacity"
    if _is_accelerator_entitlement_rejection(output):
        return "entitlement"
    if "429" in text or "quota" in text:
        return "quota"
    if any(marker in text for marker in ("401", "403", "invalid_grant", "unauthorized")):
        return "auth"
    if any(marker in text for marker in ("timeout", "timed out", "超时")):
        return "timeout"
    if any(marker in text for marker in ("connection", "proxy", "network")):
        return "network"
    return "other"


def _is_accelerator_entitlement_rejection(output: str) -> bool:
    text = output.lower()
    return (
        "backend rejected accelerator" in text
        or "not have quota or entitlement for this accelerator" in text
    )


def _is_fatal_bootstrap_output(output: str) -> bool:
    return any(marker in output for marker in FATAL_BOOTSTRAP_MARKERS)


def _is_transient_exec_output(output: str) -> bool:
    if _is_fatal_bootstrap_output(output):
        return False
    if not output.strip():
        return True
    return any(marker in output for marker in TRANSIENT_EXEC_MARKERS)


@dataclass
class WorkerRuntimeState:
    worker_id: str
    account_id: str
    session_name: str
    phase: str = "idle"  # idle | allocating | preparing | loading | ready | stopping | stopped | offline | failed
    requested_gpu: str = "A100"
    actual_gpu: str | None = None
    engine: str = "llama_cpp"
    model_alias: str = ""
    high_mem: bool = False
    max_concurrency: int = 1
    message: str = "未启动"
    error: str | None = None
    reply_preview: str | None = None
    started_at: int | None = None
    allocated_at: int | None = None
    ready_at: int | None = None
    updated_at: int = field(default_factory=lambda: int(time.time()))
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=80))
    busy: bool = False
    hunting: bool = False
    paused: bool = False
    hunt_inflight: bool = False
    next_attempt_at: float | None = None
    last_attempt_at: int | None = None
    hunt_history: list[dict[str, Any]] = field(default_factory=list)
    hunt_attempt: int = 0
    hunt_max_attempts: int = 0
    hunt_interval_seconds: int = 30
    hunt_cancel_event: threading.Event | None = None
    telemetry: dict[str, Any] | None = None
    telemetry_at: int | None = None
    last_kernel_exec_at: int | None = None
    last_heartbeat_at: int | None = None
    last_heartbeat_attempt_at: int | None = None

    def append_log(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        self.logs.append(f"[{stamp}] {text}")
        self.updated_at = int(time.time())

    def to_dict(
        self, record: WorkerRecord | None = None, account_label: str | None = None, *, include_logs: bool = True
    ) -> dict[str, Any]:
        alloc_sec = (
            self.allocated_at - self.started_at
            if self.started_at and self.allocated_at and self.allocated_at >= self.started_at
            else None
        )
        load_sec = (
            self.ready_at - self.allocated_at
            if self.allocated_at and self.ready_at and self.ready_at >= self.allocated_at
            else None
        )
        total_sec = (
            self.ready_at - self.started_at
            if self.started_at and self.ready_at and self.ready_at >= self.started_at
            else None
        )
        return {
            "id": self.worker_id,
            "account_id": self.account_id,
            "account_label": account_label or self.account_id,
            "session_name": self.session_name,
            "phase": self.phase,
            "busy": self.busy,
            "hunting": self.hunting,
            "paused": self.paused,
            "next_attempt_at": self.next_attempt_at,
            "last_attempt_at": self.last_attempt_at,
            "failure_category": self.hunt_history[-1]["failure_category"] if self.hunt_history else None,
            "hunt_history": self.hunt_history.copy(),
            "hunt_attempt": self.hunt_attempt,
            "hunt_max_attempts": self.hunt_max_attempts,
            "hunt_interval_seconds": self.hunt_interval_seconds,
            "requested_gpu": record.requested_gpu if record else self.requested_gpu,
            "actual_gpu": self.actual_gpu or (record.actual_gpu if record else None),
            "engine": record.engine if record else self.engine,
            "model_alias": (record.model_alias if (record and record.model_alias) else self.model_alias),
            "high_mem": record.high_mem if record else self.high_mem,
            "idle_minutes": record.idle_minutes if record else 10,
            "keep_alive": record.keep_alive if record else False,
            "max_concurrency": record.max_concurrency if record else self.max_concurrency,
            "in_pool": record.in_pool if record else True,
            "created_at": record.created_at if record else (self.started_at or self.updated_at),
            "message": self.message,
            "error": self.error,
            "reply_preview": self.reply_preview,
            "started_at": self.started_at,
            "allocated_at": self.allocated_at,
            "ready_at": self.ready_at,
            "alloc_seconds": alloc_sec,
            "load_seconds": load_sec,
            "total_seconds": total_sec,
            "updated_at": self.updated_at,
            "logs": list(self.logs) if include_logs else [],
            "telemetry": self.telemetry,
            "telemetry_at": self.telemetry_at,
            "last_kernel_exec_at": self.last_kernel_exec_at,
            "last_heartbeat_at": self.last_heartbeat_at,
        }


class RuntimeManager:
    """Orchestrates parallel WSL google-colab-cli workers across multiple accounts & GPUs."""

    FRESH_SESSION_WARMUP_SECONDS: float = 3.0
    BOOTSTRAP_MAX_ATTEMPTS: int = 5
    BOOTSTRAP_RETRY_BACKOFFS: tuple[float, ...] = (4.0, 8.0, 12.0, 15.0)
    BOOTSTRAP_TIMEOUT_SECONDS: float = 1860.0
    TUNNEL_DISCONNECT_GRACE_SECONDS: float = 6.0

    def __init__(
        self,
        config: AppConfig,
        db: PanelDatabase,
        *,
        bin_cache: BinaryCacheManager | None = None,
        notifier: BarkNotifier | None = None,
        tunnel_hub: WorkerTunnelHub | None = None,
        model_store: ModelConfigStore | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.bin_cache = bin_cache
        self.notifier = notifier
        self.tunnel_hub = tunnel_hub
        self.model_store = model_store or ModelConfigStore(db, default_alias=config.model_alias)
        self.workflows = WorkerWorkflows(db)
        self._lock = threading.RLock()
        self._states: dict[str, WorkerRuntimeState] = {}
        self._stop_event = threading.Event()
        self._reloading = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._telemetry_thread: threading.Thread | None = None
        self._heartbeat_inflight: set[str] = set()
        self._on_worker_offline: Callable[[str], None] | None = None
        self._dispatcher: Any = None
        self._rejections_cache_raw: str | None = None
        self._rejections_cache_map: dict[str, dict[str, int]] = {}
        self._hydrate_existing_workers()

    def set_on_worker_offline(self, callback: Callable[[str], None] | None) -> None:
        self._on_worker_offline = callback

    def set_dispatcher(self, dispatcher: Any) -> None:
        self._dispatcher = dispatcher

    def _cleanup_worker_resources(
        self,
        worker_id: str,
        *,
        revoke_leases: bool = True,
        close_tunnel: bool = True,
    ) -> None:
        if close_tunnel and self.tunnel_hub is not None:
            try:
                self.tunnel_hub.close_ssh_forwarder(worker_id)
            except Exception:
                logger.warning("Failed to close SSH forwarder for %s", worker_id, exc_info=True)
            try:
                self.tunnel_hub.close_worker_tunnel(worker_id)
            except Exception:
                logger.warning("Failed to close worker tunnel for %s", worker_id, exc_info=True)
        if revoke_leases:
            try:
                self.db.revoke_leases_for_worker(worker_id)
            except Exception:
                logger.warning("Failed to revoke leases for %s", worker_id, exc_info=True)

    def _load_rejections_map(self) -> dict[str, dict[str, int]]:
        raw = self.db.get_setting(ENTITLEMENT_REJECTION_SETTING_KEY, "")
        with self._lock:
            if raw == self._rejections_cache_raw:
                return self._rejections_cache_map
            parsed_clean: dict[str, dict[str, int]] = {}
            if raw:
                try:
                    mapping = json.loads(raw)
                except Exception:
                    mapping = {}
                if isinstance(mapping, dict):
                    for aid, acct_map in mapping.items():
                        if not isinstance(acct_map, dict):
                            continue
                        clean_acct: dict[str, int] = {}
                        for gpu_k, ts_v in acct_map.items():
                            if isinstance(ts_v, int | float):
                                clean_acct[str(gpu_k).strip().upper()] = int(ts_v)
                        if clean_acct:
                            parsed_clean[str(aid)] = clean_acct
            self._rejections_cache_raw = raw
            self._rejections_cache_map = parsed_clean
            return parsed_clean

    def record_gpu_entitlement_rejection(self, account_id: str, gpu: str, *, now: int | None = None) -> None:
        """Persist a 12h cooldown for (account_id, gpu) when Colab backend hard-rejects the accelerator."""
        ts = int(time.time()) if now is None else int(now)
        gpu_key = str(gpu or "").strip().upper()
        if not account_id or not gpu_key:
            return
        with self._lock:
            raw = self.db.get_setting(ENTITLEMENT_REJECTION_SETTING_KEY, "{}")
            try:
                mapping = json.loads(raw) if raw else {}
            except Exception:
                mapping = {}
            if not isinstance(mapping, dict):
                mapping = {}
            acct_map = mapping.get(account_id)
            if not isinstance(acct_map, dict):
                acct_map = {}
            acct_map[gpu_key] = ts
            mapping[account_id] = acct_map
            encoded = json.dumps(mapping, ensure_ascii=False)
            self.db.set_setting(ENTITLEMENT_REJECTION_SETTING_KEY, encoded)
            self._rejections_cache_raw = None

    def get_rejected_account_gpus(self, *, now: int | None = None) -> dict[str, set[str]]:
        """Return currently active (unexpired) entitlement-rejected GPUs per account."""
        ts = int(time.time()) if now is None else int(now)
        mapping = self._load_rejections_map()
        active: dict[str, set[str]] = {}
        for aid, acct_map in mapping.items():
            gpus = {
                gpu_k
                for gpu_k, recorded_at in acct_map.items()
                if (ts - recorded_at) < ENTITLEMENT_REJECTION_TTL_SECONDS
            }
            if gpus:
                active[aid] = gpus
        return active

    def is_gpu_rejected_for_account(self, account_id: str, gpu: str, *, now: int | None = None) -> bool:
        ts = int(time.time()) if now is None else int(now)
        gpu_key = str(gpu or "").strip().upper()
        if not account_id or not gpu_key:
            return False
        acct_map = self._load_rejections_map().get(account_id)
        if not acct_map:
            return False
        recorded_at = acct_map.get(gpu_key)
        if recorded_at is None:
            return False
        return (ts - recorded_at) < ENTITLEMENT_REJECTION_TTL_SECONDS

    def _hydrate_existing_workers(self) -> None:
        """Load persisted workers from SQLite; durable hunting/running tasks are resumed on startup."""
        default_alias = self.model_store.get_profile().alias
        histories = self.workflows.history()
        with self._lock:
            for rec in self.db.list_workers():
                if rec.desired_state == "hunting":
                    phase = "hunting"
                    msg = f"等待热更新续跑抢卡 {rec.requested_gpu}（已尝试 {rec.hunt_attempt} 次）…"
                elif rec.desired_state == "running":
                    phase = "reconnecting"
                    msg = "服务重启完成，正在无感续接运行中的 GPU 实例…"
                elif rec.last_phase == "stopping":
                    phase = "offline"
                    msg = "上次释放 GPU 未确认，请再次停止并核对 CU 消耗。"
                elif rec.desired_state == "paused":
                    phase = "paused"
                    msg = "抢卡已暂停，恢复后继续申请。"
                else:
                    phase = "stopped"
                    msg = "已停止（可点击「重连/启动」或移除）"
                history = histories.get(rec.id, [])
                self._states[rec.id] = WorkerRuntimeState(
                    worker_id=rec.id,
                    account_id=rec.account_id,
                    session_name=rec.session_name,
                    phase=phase,
                    requested_gpu=rec.requested_gpu,
                    actual_gpu=rec.actual_gpu,
                    engine=rec.engine,
                    model_alias=rec.model_alias or default_alias,
                    high_mem=rec.high_mem,
                    max_concurrency=rec.max_concurrency,
                    allocated_at=rec.allocated_at,
                    ready_at=rec.ready_at,
                    last_kernel_exec_at=rec.last_kernel_exec_at or rec.ready_at or rec.allocated_at,
                    hunt_attempt=rec.hunt_attempt,
                    hunt_max_attempts=rec.hunt_max_attempts,
                    hunt_interval_seconds=rec.hunt_interval_seconds,
                    paused=rec.desired_state == "paused",
                    hunt_history=history,
                    last_attempt_at=history[-1]["at"] if history else None,
                    message=msg,
                )

    def resume_persistent_tasks(self) -> dict[str, int]:
        """Automatically resume persisted hunting tasks and reattach live GPU workers after restart/hot-reload."""
        resumed_hunts = 0
        reattaching_running = 0
        for rec in self.db.list_workers():
            with self._lock:
                st = self._states.get(rec.id)
                already_busy = st is not None and st.busy
                already_ready = st is not None and st.phase == "ready"
            if already_busy or already_ready:
                continue
            if rec.desired_state == "hunting":
                try:
                    self._begin_start_worker(
                        rec,
                        is_brand_new=True,
                        hunt=True,
                        hunt_interval=rec.hunt_interval_seconds,
                        hunt_max_attempts=rec.hunt_max_attempts,
                        initial_delay_seconds=resumed_hunts * 1.5,
                        initial_attempt=rec.hunt_attempt,
                        resumed=True,
                    )
                    resumed_hunts += 1
                except Exception:
                    pass
            elif rec.desired_state == "running":
                reattaching_running += 1
                with self._lock:
                    st = self._states.get(rec.id)
                    if st is not None:
                        st.phase = "reconnecting"
                        st.message = "热更新完成，正在无感续接 GPU 实例…"
                        st.append_log(st.message)
                t = threading.Thread(
                    target=self._reattach_running_worker,
                    args=(rec,),
                    name=f"colab-reattach-{rec.id}",
                    daemon=True,
                )
                t.start()
        return {"resumed_hunts": resumed_hunts, "reattaching_running": reattaching_running}

    def on_tunnel_connected(self, worker_id: str, gpu_name: str | None = None) -> None:
        """Instantly restore a reconnecting/offline worker to ready when its reverse WS tunnel reconnects."""
        rec = self.db.get_worker(worker_id)
        if rec is None:
            return
        now = int(time.time())
        need_probe = False
        need_catchup_hb = False
        with self._lock:
            st = self._states.get(worker_id)
            if st is None or st.busy or st.phase == "stopping" or st.paused:
                return
            if st.phase in ("reconnecting", "offline") or (st.phase == "stopped" and rec.desired_state == "running"):
                st.phase = "ready"
                st.error = None
                if gpu_name and not st.actual_gpu:
                    st.actual_gpu = gpu_name
                if st.ready_at is None:
                    st.ready_at = rec.ready_at or now
                if st.allocated_at is None:
                    st.allocated_at = rec.allocated_at or st.ready_at
                if st.last_kernel_exec_at is None:
                    st.last_kernel_exec_at = rec.last_kernel_exec_at or st.ready_at or st.allocated_at
                st.message = "直连隧道已无感续接，模型就绪。"
                st.append_log(st.message)
                self.db.update_worker_runtime_meta(
                    worker_id,
                    desired_state="running",
                    last_phase="ready",
                    allocated_at=st.allocated_at,
                    ready_at=st.ready_at,
                    last_kernel_exec_at=st.last_kernel_exec_at,
                )
            need_probe = st.phase == "ready" and st.telemetry is None
            if st.phase == "ready" and not self._should_skip_heartbeat_for_imminent_idle(rec, st):
                ref_ts = st.last_kernel_exec_at or st.ready_at or st.allocated_at or 0
                if (now - ref_ts) >= HEARTBEAT_RECONNECT_CATCHUP_SECONDS:
                    need_catchup_hb = True

        if need_probe and self.tunnel_hub is not None:
            threading.Thread(
                target=self._probe_direct_telemetry_silent,
                args=(worker_id,),
                name=f"colab-init-telemetry-{worker_id}",
                daemon=True,
            ).start()
        if need_catchup_hb:
            self._dispatch_worker_heartbeat(worker_id, reason="reconnect")

    def on_tunnel_disconnected(self, worker_id: str) -> None:
        """When a ready worker's direct tunnel drops, verify after a short grace window and evict if released."""
        if self._stop_event.is_set() or self._reloading.is_set():
            return
        with self._lock:
            st = self._states.get(worker_id)
            if st is None or st.busy or st.phase != "ready":
                return
        threading.Thread(
            target=self._verify_after_tunnel_disconnect,
            args=(worker_id,),
            name=f"colab-disc-check-{worker_id}",
            daemon=True,
        ).start()

    def _verify_after_tunnel_disconnect(self, worker_id: str) -> None:
        deadline = time.monotonic() + max(0.0, float(self.TUNNEL_DISCONNECT_GRACE_SECONDS))
        while time.monotonic() < deadline:
            if self._stop_event.is_set() or self._reloading.is_set():
                return
            if self.tunnel_hub is not None and self.tunnel_hub.is_connected(worker_id):
                return
            time.sleep(min(0.5, max(0.01, deadline - time.monotonic())))

        if self._stop_event.is_set() or self._reloading.is_set():
            return
        if self.tunnel_hub is not None and self.tunnel_hub.is_connected(worker_id):
            return

        rec = self.db.get_worker(worker_id)
        if rec is None:
            return
        now = int(time.time())
        with self._lock:
            st = self._states.get(worker_id)
            if st is None or st.busy or st.phase != "ready":
                return
            last_tel = st.telemetry or {}
            idle_st = last_tel.get("idle_status") if isinstance(last_tel, dict) else None
            rem_sec = idle_st.get("remaining_seconds") if isinstance(idle_st, dict) else None
            tel_age = (now - st.telemetry_at) if st.telemetry_at is not None else None
            hb_ref = st.last_kernel_exec_at or st.ready_at or st.allocated_at
            hb_age = (now - hb_ref) if hb_ref is not None else None

        cli, cli_env = self._cli_command_and_env(rec.account_id, assign_retries=0, request_timeout=20)
        try:
            proc = subprocess.run(
                [*cli, "status", "-s", rec.session_name],
                check=False,
                env=cli_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=NO_WINDOW,
                timeout=25,
            )
        except Exception as exc:
            with self._lock:
                st = self._states.get(worker_id)
                if st is not None:
                    st.append_log(
                        f"隧道断连核验异常：{type(exc).__name__}（keep_alive={rec.keep_alive} · rem_sec={rem_sec} · hb_age={hb_age}s）"
                    )
            return

        if self._stop_event.is_set() or self._reloading.is_set():
            return
        if self.tunnel_hub is not None and self.tunnel_hub.is_connected(worker_id):
            return

        out_text = proc.stdout or ""
        out_lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
        status_summary = out_lines[-1][:140] if out_lines else "(empty)"
        out_lower = out_text.lower()
        session_gone = proc.returncode != 0 or "not found" in out_lower or "stopped" in out_lower
        diag_line = (
            f"隧道断连核验：colab status rc={proc.returncode}（{status_summary}）"
            f" · keep_alive={rec.keep_alive} · rem_sec={rem_sec}"
            f" · tel_age={tel_age}s · hb_age={hb_age}s"
        )
        with self._lock:
            st = self._states.get(worker_id)
            if st is not None and st.phase == "ready":
                st.append_log(diag_line)
        if not session_gone:
            return

        is_idle_release = (not rec.keep_alive) and (rem_sec is not None and float(rem_sec) <= 60.0)
        if is_idle_release:
            with self._lock:
                st = self._states.get(worker_id)
                if st is None or st.phase != "ready":
                    return
                st.phase = "stopped"
                st.actual_gpu = None
                st.telemetry = None
                st.telemetry_at = None
                st.error = None
                st.message = f"空闲 {rec.idle_minutes} 分钟已自动释放 GPU，已移出并发池。"
                st.append_log(st.message)
                st.updated_at = int(time.time())
            self.db.update_worker_runtime_meta(worker_id, desired_state="stopped", last_phase="stopped")
            self._cleanup_worker_resources(worker_id, revoke_leases=True, close_tunnel=True)
        else:
            self.mark_worker_offline(worker_id, "Colab 运行时已断开或被回收")

    def _probe_direct_telemetry_silent(self, worker_id: str) -> None:
        if self.tunnel_hub is None or not self.tunnel_hub.is_connected(worker_id):
            return
        try:
            data = self.tunnel_hub.rpc(worker_id, "monitor", timeout_seconds=8.0)
            if data:
                self.record_tunnel_telemetry(worker_id, data)
        except Exception:
            pass

    def _telemetry_loop(self) -> None:
        """Periodically refresh GPU VRAM/load/temp/health over direct WebSocket tunnels (zero subprocess)."""
        while not self._stop_event.wait(DIRECT_TELEMETRY_INTERVAL_SECONDS):
            if self.tunnel_hub is None or self._reloading.is_set():
                continue
            connected_ids = self.tunnel_hub.connected_worker_ids()
            for wid in connected_ids:
                with self._lock:
                    st = self._states.get(wid)
                    if st is None or st.busy or st.phase != "ready":
                        continue
                self._probe_direct_telemetry_silent(wid)

    def _reattach_running_worker(self, rec: WorkerRecord) -> None:
        """Wait briefly for instant WS tunnel reconnect, otherwise probe or resume existing Colab session."""
        # 1. Fast path: wait up to 5s for Colab's reverse WebSocket agent to auto-reconnect (~1.5s typical).
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not self._stop_event.is_set() and not self._reloading.is_set():
            with self._lock:
                st = self._states.get(rec.id)
                if st is None or st.phase != "reconnecting":
                    return
            if self.tunnel_hub is not None and self.tunnel_hub.is_connected(rec.id):
                self.on_tunnel_connected(rec.id)
                return
            time.sleep(0.25)

        if self._stop_event.is_set() or self._reloading.is_set():
            return

        # 2. Fallback path: check if Colab session is still alive via CLI probe.
        cli, cli_env = self._cli_command_and_env(rec.account_id, assign_retries=1, request_timeout=25)
        try:
            proc = subprocess.run(
                [*cli, "exec", "-s", rec.session_name, "--timeout", "25"],
                check=False,
                env=cli_env,
                input=build_monitor_script(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=NO_WINDOW,
                timeout=30,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if line.startswith("COLABPANEL_MONITOR "):
                        parsed = json.loads(line[len("COLABPANEL_MONITOR ") :].strip())
                        if parsed.get("model_ready"):
                            now = int(time.time())
                            with self._lock:
                                st = self._states.get(rec.id)
                                if st is not None and st.phase == "reconnecting":
                                    st.phase = "ready"
                                    st.telemetry = parsed
                                    st.telemetry_at = now
                                    st.ready_at = st.ready_at or rec.ready_at or now
                                    st.allocated_at = st.allocated_at or rec.allocated_at or st.ready_at
                                    st.last_kernel_exec_at = now
                                    st.message = "已无感续接运行中的 Colab 实例。"
                                    st.append_log(st.message)
                            self.db.update_worker_runtime_meta(
                                rec.id,
                                desired_state="running",
                                last_phase="ready",
                                last_kernel_exec_at=now,
                            )
                            return
                        # Session exists on Colab, but model wasn't ready yet (mid-preparing/loading) -> resume!
                        with self._lock:
                            st = self._states.get(rec.id)
                            if st is None or st.phase != "reconnecting":
                                return
                        self._begin_start_worker(rec, is_brand_new=False)
                        return
        except Exception:
            pass

        # 2b. If kernel exec timed out because a bootstrap cell is actively compiling/loading, check `colab status`
        #     before falsely declaring the live Colab VM released/offline!
        if not self._stop_event.is_set() and not self._reloading.is_set():
            try:
                st_proc = subprocess.run(
                    [*cli, "status", "-s", rec.session_name],
                    check=False,
                    env=cli_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=NO_WINDOW,
                    timeout=20,
                )
                st_out = (st_proc.stdout or "").lower()
                if st_proc.returncode == 0 and "not found" not in st_out and "stopped" not in st_out:
                    with self._lock:
                        st = self._states.get(rec.id)
                        if st is None or st.phase != "reconnecting":
                            return
                        st.append_log("检测到远端会话仍在编译或加载中，继续接管部署进度…")
                    self._begin_start_worker(rec, is_brand_new=False)
                    return
            except Exception:
                pass

        # 3. Session genuinely gone -> mark offline and notify cluster orchestrator.
        with self._lock:
            st = self._states.get(rec.id)
            if st is None or st.phase != "reconnecting":
                return
            st.phase = "offline"
            st.error = "重启后续接检查发现 Colab 会话已释放"
            st.message = f"实例已离线：{st.error}"
            st.append_log(st.message)
        self.db.update_worker_runtime_meta(rec.id, desired_state="stopped", last_phase="offline")
        self._cleanup_worker_resources(rec.id, revoke_leases=True, close_tunnel=True)
        if self._on_worker_offline is not None:
            try:
                self._on_worker_offline(rec.id)
            except Exception:
                pass

    def checkpoint_for_reload(self) -> dict[str, int]:
        """Persist all active hunting/running states and pause local loops WITHOUT stopping remote Colab GPUs."""
        self._reloading.set()
        hunting_saved = 0
        running_saved = 0
        with self._lock:
            for wid, st in self._states.items():
                if st.hunting or st.phase == "hunting":
                    hunting_saved += 1
                    self.db.update_worker_runtime_meta(
                        wid,
                        desired_state="hunting",
                        last_phase="hunting",
                        hunt_interval_seconds=st.hunt_interval_seconds,
                        hunt_max_attempts=st.hunt_max_attempts,
                        hunt_attempt=st.hunt_attempt,
                    )
                    if st.hunt_cancel_event is not None:
                        st.hunt_cancel_event.set()
                elif st.phase in ("ready", "reconnecting", "allocating", "preparing", "loading"):
                    running_saved += 1
                    self.db.update_worker_runtime_meta(
                        wid,
                        desired_state="running",
                        last_phase=st.phase,
                        allocated_at=st.allocated_at,
                        ready_at=st.ready_at,
                        last_kernel_exec_at=st.last_kernel_exec_at,
                    )
        return {"hunting_saved": hunting_saved, "running_saved": running_saved}

    def persistent_task_counts(self) -> dict[str, int]:
        with self._lock:
            hunting = sum(1 for st in self._states.values() if st.hunting or st.phase == "hunting")
            ready = sum(1 for st in self._states.values() if st.phase == "ready")
            reconnecting = sum(1 for st in self._states.values() if st.phase == "reconnecting")
            starting = sum(1 for st in self._states.values() if st.phase in ("allocating", "preparing", "loading"))
        return {
            "hunting": hunting,
            "ready": ready,
            "reconnecting": reconnecting,
            "starting": starting,
        }

    def start_background_tasks(self) -> None:
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return
        self._stop_event.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="colab-keepalive-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()
        if self._telemetry_thread is None or not self._telemetry_thread.is_alive():
            self._telemetry_thread = threading.Thread(
                target=self._telemetry_loop,
                name="colab-direct-telemetry",
                daemon=True,
            )
            self._telemetry_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        for t in (self._heartbeat_thread, self._telemetry_thread):
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=2.0)

    def _cli_command_and_env(
        self,
        account_id: str,
        *,
        assign_retries: int = 3,
        request_timeout: int = 70,
    ) -> tuple[list[str], dict[str, str] | None]:
        if self.config.use_wsl:
            cmd = [
                "wsl.exe",
                "-d",
                self.config.wsl_distro,
                "--exec",
                "env",
                f"COLAB_CLI_REQUEST_TIMEOUT={request_timeout}",
                f"COLAB_CLI_ASSIGN_RETRIES={assign_retries}",
            ]
            if account_id != "primary":
                cmd.append(f"QWEN_COLAB_ACCOUNT={account_id}")
            cmd.append(self.config.wsl_cli_path)
            return cmd, None

        env = {
            **os.environ,
            "COLAB_CLI_REQUEST_TIMEOUT": str(request_timeout),
            "COLAB_CLI_ASSIGN_RETRIES": str(assign_retries),
            "COLAB_PANEL_ROOT": str(self.config.data_root),
            "QWEN_COLAB_ACCOUNT": account_id,
        }
        if self.config.master_key:
            env["COLAB_PANEL_MASTER_KEY"] = self.config.master_key
        acc = self.db.get_account(account_id)
        if acc and acc.proxy_url:
            env["HTTP_PROXY"] = acc.proxy_url
            env["HTTPS_PROXY"] = acc.proxy_url
        return [sys.executable, "-m", "colab_panel.cli_wrapper"], env

    def _account_labels(self) -> dict[str, str]:
        return {a.id: a.display_name for a in self.db.list_accounts()}

    def list_workers(
        self, account_id: str | None = None, *, log_workers: set[str] | None = None
    ) -> list[dict[str, Any]]:
        labels = self._account_labels()
        records = self.db.list_workers(account_id=account_id)
        result: list[dict[str, Any]] = []
        with self._lock:
            for rec in records:
                st = self._states.get(rec.id)
                if st is None:
                    st = WorkerRuntimeState(
                        worker_id=rec.id,
                        account_id=rec.account_id,
                        session_name=rec.session_name,
                        phase="stopped",
                        requested_gpu=rec.requested_gpu,
                        actual_gpu=rec.actual_gpu,
                        high_mem=rec.high_mem,
                        max_concurrency=rec.max_concurrency,
                    )
                    self._states[rec.id] = st
                include_logs = log_workers is None or rec.id in log_workers or st.busy or st.phase == "failed"
                result.append(
                    st.to_dict(
                        record=rec, account_label=labels.get(rec.account_id, rec.account_id), include_logs=include_logs
                    )
                )
        return result

    def get_worker_status(self, worker_id: str) -> dict[str, Any]:
        rec = self.db.get_worker(worker_id)
        if rec is None:
            raise KeyError(f"GPU 实例 {worker_id} 不存在。")
        labels = self._account_labels()
        with self._lock:
            st = self._states.get(worker_id)
            if st is None:
                st = WorkerRuntimeState(
                    worker_id=rec.id,
                    account_id=rec.account_id,
                    session_name=rec.session_name,
                    phase="stopped",
                    requested_gpu=rec.requested_gpu,
                    actual_gpu=rec.actual_gpu,
                    high_mem=rec.high_mem,
                    max_concurrency=rec.max_concurrency,
                )
                self._states[worker_id] = st
            return st.to_dict(record=rec, account_label=labels.get(rec.account_id, rec.account_id))

    def get_ready_worker_by_id(self, worker_id: str) -> WorkerRecord | None:
        """Return a specific ready worker by ID regardless of in_pool (used for exclusive leased GPUs)."""
        with self._lock:
            rec = self.db.get_worker(worker_id)
            if rec is None:
                return None
            st = self._states.get(worker_id)
            if st is None or st.phase != "ready":
                return None
            return rec

    def get_ready_pool_workers(
        self,
        *,
        model: str | None = None,
        engine: str | None = None,
    ) -> list[WorkerRecord]:
        """Return all ready, in-pool workers matching the active routing mode and optional model/engine filter."""
        routing_mode = self.db.get_routing_mode()
        channel_account = self.db.get_channel_account() if routing_mode == "single_account" else None
        default_alias = self.model_store.get_profile().alias if model is not None else None
        ready: list[WorkerRecord] = []
        with self._lock:
            for rec in self.db.list_workers():
                if not rec.in_pool:
                    continue
                if routing_mode == "single_account" and rec.account_id != channel_account:
                    continue
                st = self._states.get(rec.id)
                if st is None or st.phase != "ready":
                    continue
                eff_engine = rec.engine or "llama_cpp"
                eff_alias = rec.model_alias or default_alias
                if engine is not None and eff_engine != engine:
                    continue
                if model is not None and eff_alias != model:
                    continue
                ready.append(rec)
        return ready

    def get_available_model_aliases(self) -> list[str]:
        """Return deduplicated inference model aliases exposed by the gateway (excludes ssh dev-boxes)."""
        default_alias = self.model_store.get_profile().alias
        aliases: list[str] = [default_alias] if default_alias else []
        routing_mode = self.db.get_routing_mode()
        channel_account = self.db.get_channel_account() if routing_mode == "single_account" else None
        workers = self.db.list_workers()
        with self._lock:
            ready_ids = {wid for wid, st in self._states.items() if st.phase == "ready"}
        for rec in workers:
            if rec.engine == "ssh":
                continue
            if rec.in_pool and rec.id in ready_ids:
                if routing_mode == "single_account" and rec.account_id != channel_account:
                    continue
                alias = rec.model_alias or default_alias
                if alias and alias not in aliases:
                    aliases.append(alias)
        for rec in workers:
            if rec.engine not in ("llama_cpp", "ssh") and rec.model_alias and rec.model_alias not in aliases:
                aliases.append(rec.model_alias)
        return aliases

    def mark_worker_ready_for_test(self, worker_id: str) -> None:
        """Internal helper for unit tests to mark a worker ready without invoking WSL."""
        now = int(time.time())
        with self._lock:
            rec = self.db.get_worker(worker_id)
            if rec is None:
                raise KeyError(worker_id)
            st = self._states.get(worker_id) or WorkerRuntimeState(
                worker_id=rec.id,
                account_id=rec.account_id,
                session_name=rec.session_name,
                requested_gpu=rec.requested_gpu,
                max_concurrency=rec.max_concurrency,
            )
            st.phase = "ready"
            st.busy = False
            st.allocated_at = st.allocated_at or now
            st.ready_at = now
            st.last_kernel_exec_at = st.last_kernel_exec_at or now
            st.message = "模型已就绪"
            self._states[worker_id] = st
        self.db.update_worker_runtime_meta(
            worker_id,
            desired_state="running",
            last_phase="ready",
            allocated_at=st.allocated_at,
            ready_at=st.ready_at,
            last_kernel_exec_at=st.last_kernel_exec_at,
        )

    def mark_worker_offline(self, worker_id: str, reason: str) -> None:
        """Called by the gateway when a routed worker is found unreachable/unassigned."""
        became_offline = False
        with self._lock:
            st = self._states.get(worker_id)
            if st is None:
                return
            if st.phase == "ready":
                st.phase = "offline"
                st.telemetry = None
                st.telemetry_at = None
                st.error = reason
                st.message = f"实例已离线：{reason}"
                st.append_log(st.message)
                became_offline = True
        if became_offline:
            self.db.update_worker_runtime_meta(worker_id, desired_state="stopped", last_phase="offline")
            self._cleanup_worker_resources(worker_id, revoke_leases=True, close_tunnel=True)
        if became_offline and self._on_worker_offline is not None:
            try:
                self._on_worker_offline(worker_id)
            except Exception:
                pass

    def record_tunnel_telemetry(self, worker_id: str, data: dict[str, Any]) -> None:
        now = int(time.time())
        with self._lock:
            st = self._states.get(worker_id)
            if st is not None:
                st.telemetry = data
                st.telemetry_at = now
                st.updated_at = now

    def launch_worker(
        self,
        account_id: str,
        *,
        gpu: str,
        idle_minutes: int | None = None,
        keep_alive: bool | None = None,
        high_mem: bool = False,
        max_concurrency: int | None = None,
        in_pool: bool = True,
        model_preset: str | None = None,
    ) -> dict[str, Any]:
        """Create and asynchronously start a new GPU worker on the given account with a snapshotted model profile."""
        if gpu not in ALLOWED_GPUS:
            raise ValueError(f"不支持的 GPU 类型：{gpu}")
        account = self.db.get_account(account_id)
        if account is None:
            raise KeyError(f"账号 {account_id} 不存在。")

        profile = self.model_store.resolve_profile_for_launch(model_preset=model_preset, gpu=gpu)
        eff_idle = account.idle_minutes if idle_minutes is None else int(idle_minutes)
        eff_keep_alive = account.keep_alive if keep_alive is None else bool(keep_alive)
        eff_conc = (
            recommended_concurrency_for(gpu, profile.engine)
            if max_concurrency is None
            else int(max_concurrency)
        )
        self.db.update_account_prefs(
            account_id,
            idle_minutes=eff_idle,
            keep_alive=eff_keep_alive,
            preferred_gpu=gpu,
        )

        short = secrets.token_hex(4)
        worker_id = f"w_{short}"
        prefix_map = {"laya": "laya", "tts": "tts", "flashhead": "avatar", "joyai": "v2v", "ssh": "ssh"}
        prefix = prefix_map.get(profile.engine, "qwen4")
        session_name = f"{prefix}-{gpu.lower()}-{short}"

        rec = self.db.create_worker(
            worker_id=worker_id,
            account_id=account_id,
            session_name=session_name,
            requested_gpu=gpu,
            high_mem=high_mem,
            idle_minutes=eff_idle,
            keep_alive=eff_keep_alive,
            max_concurrency=eff_conc,
            in_pool=in_pool,
            engine=profile.engine,
            model_alias=profile.alias,
            model_profile_json=json.dumps(profile.to_dict(), ensure_ascii=False),
        )
        return self._begin_start_worker(rec, is_brand_new=True)

    def hunt_worker(
        self,
        account_id: str,
        *,
        gpu: str,
        interval_seconds: int = 30,
        max_attempts: int = 0,
        idle_minutes: int | None = None,
        keep_alive: bool | None = None,
        high_mem: bool = False,
        max_concurrency: int | None = None,
        in_pool: bool = True,
        initial_delay_seconds: float = 0.0,
        model_preset: str | None = None,
        model_profile: ModelProfile | None = None,
    ) -> dict[str, Any]:
        """Start an unlimited (default max_attempts=0) GPU sniping job with snapshotted model profile & Bark push."""
        if gpu not in ALLOWED_GPUS:
            raise ValueError(f"不支持的 GPU 类型：{gpu}")
        if not 10 <= int(interval_seconds) <= 600:
            raise ValueError("抢卡重试间隔须在 10 到 600 秒之间。")
        if not 0 <= int(max_attempts) <= 10000:
            raise ValueError("最大重试次数须在 0 到 10000 之间。")
        account = self.db.get_account(account_id)
        if account is None:
            raise KeyError(f"账号 {account_id} 不存在。")

        profile = model_profile or self.model_store.resolve_profile_for_launch(model_preset=model_preset, gpu=gpu)
        eff_idle = account.idle_minutes if idle_minutes is None else int(idle_minutes)
        if eff_idle <= 0:
            eff_idle = 10
        # Unless keep_alive is explicitly enabled, always enforce idle auto-release (default 10m) to prevent CU waste.
        eff_keep_alive = bool(keep_alive) if keep_alive is not None else bool(account.keep_alive)
        eff_conc = (
            recommended_concurrency_for(gpu, profile.engine)
            if max_concurrency is None
            else int(max_concurrency)
        )
        self.db.update_account_prefs(
            account_id,
            idle_minutes=eff_idle,
            keep_alive=eff_keep_alive,
            preferred_gpu=gpu,
        )

        short = secrets.token_hex(4)
        worker_id = f"w_{short}"
        prefix_map = {"laya": "laya", "tts": "tts", "flashhead": "avatar", "joyai": "v2v", "ssh": "ssh"}
        prefix = prefix_map.get(profile.engine, "qwen4")
        session_name = f"{prefix}-{gpu.lower()}-{short}"
        rec = self.db.create_worker(
            worker_id=worker_id,
            account_id=account_id,
            session_name=session_name,
            requested_gpu=gpu,
            high_mem=high_mem,
            idle_minutes=eff_idle,
            keep_alive=eff_keep_alive,
            max_concurrency=eff_conc,
            in_pool=in_pool,
            engine=profile.engine,
            model_alias=profile.alias,
            model_profile_json=json.dumps(profile.to_dict(), ensure_ascii=False),
        )
        return self._begin_start_worker(
            rec,
            is_brand_new=True,
            hunt=True,
            hunt_interval=int(interval_seconds),
            hunt_max_attempts=int(max_attempts),
            initial_delay_seconds=float(initial_delay_seconds),
        )

    def pause_hunt(self, worker_id: str) -> dict[str, Any]:
        """Persist manual intent before waking the timer or accepting a late allocation."""
        with self._lock:
            st = self._states.get(worker_id)
            if st is None:
                raise KeyError(worker_id)
            if not st.hunting or st.hunt_cancel_event is None or self._reloading.is_set():
                raise RuntimeError("当前任务无法暂停，请刷新状态。")
            self.db.update_worker_runtime_meta(
                worker_id, desired_state="paused", last_phase="stopping" if st.hunt_inflight else "paused",
                hunt_attempt=st.hunt_attempt,
            )
            st.hunting = False
            st.paused = True
            st.phase = "paused"
            st.next_attempt_at = None
            st.message = "正在暂停，当前申请若成功将立即释放。" if st.hunt_inflight else "抢卡已暂停。"
            st.append_log(st.message)
            st.hunt_cancel_event.set()
        return self.get_worker_status(worker_id)

    def resume_hunt(self, worker_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._states.get(worker_id)
            rec = self.db.get_worker(worker_id)
            if st is None or rec is None:
                raise KeyError(worker_id)
            if st.phase != "paused" or st.busy or rec.desired_state != "paused" or self._reloading.is_set():
                raise RuntimeError("请等待抢卡暂停完成，确认 GPU 已释放后继续。")
            if rec.hunt_max_attempts and rec.hunt_attempt >= rec.hunt_max_attempts:
                raise RuntimeError("已达到尝试上限，请取消后创建新任务。")
            return self._begin_start_worker(
                rec, is_brand_new=True, hunt=True, hunt_interval=rec.hunt_interval_seconds,
                hunt_max_attempts=rec.hunt_max_attempts, initial_attempt=rec.hunt_attempt, resumed=True,
            )

    def cancel_hunt(self, worker_id: str) -> dict[str, Any]:
        """Immediately cancel an active GPU sniping loop."""
        with self._lock:
            st = self._states.get(worker_id)
            if st is None:
                raise KeyError(f"GPU 实例 {worker_id} 不存在。")
            if st.phase == "paused" and not st.busy:
                self.db.update_worker_runtime_meta(worker_id, desired_state="stopped", last_phase="stopped")
                st.paused = False
                st.phase = "stopped"
                st.message = "已取消暂停中的抢卡任务。"
                st.append_log(st.message)
                return self.get_worker_status(worker_id)
            if not st.hunting or st.hunt_cancel_event is None:
                raise RuntimeError("该实例当前不在抢卡队列中。")
            # Share the transition lock with the allocator. A reload also signals the
            # event, but only an explicit cancellation requests remote cleanup.
            self.db.update_worker_runtime_meta(worker_id, desired_state="stopped", last_phase="stopping")
            st.hunting = False
            st.next_attempt_at = None
            st.phase = "stopping"
            st.hunt_cancel_event.set()
            st.message = "正在取消抢卡…"
            st.append_log("用户请求取消抢卡，将在当前探测结束后立即停止。")
        return self.get_worker_status(worker_id)

    def restart_worker(self, worker_id: str) -> dict[str, Any]:
        """Reconnect or re-allocate an existing stopped/failed/offline worker."""
        rec = self.db.get_worker(worker_id)
        if rec is None:
            raise KeyError(f"GPU 实例 {worker_id} 不存在。")
        return self._begin_start_worker(rec, is_brand_new=False)

    def _begin_start_worker(
        self,
        rec: WorkerRecord,
        *,
        is_brand_new: bool = False,
        hunt: bool = False,
        hunt_interval: int = 30,
        hunt_max_attempts: int = 60,
        initial_delay_seconds: float = 0.0,
        initial_attempt: int = 0,
        resumed: bool = False,
    ) -> dict[str, Any]:
        cancel_ev = threading.Event() if hunt else None
        with self._lock:
            st = self._states.get(rec.id)
            if st is not None and st.busy:
                raise RuntimeError(f"实例 {rec.id} 当前正在执行操作，请稍候。")
            if st is not None and st.paused and not (hunt and resumed and rec.desired_state == "paused"):
                raise RuntimeError("请从抢卡中心恢复或取消暂停中的任务。")
            history = st.hunt_history if st else []
            st = WorkerRuntimeState(
                worker_id=rec.id,
                account_id=rec.account_id,
                session_name=rec.session_name,
                phase="hunting" if hunt else "allocating",
                requested_gpu=rec.requested_gpu,
                actual_gpu=rec.actual_gpu if not is_brand_new else None,
                engine=rec.engine,
                model_alias=rec.model_alias or self.model_store.get_profile().alias,
                high_mem=rec.high_mem,
                max_concurrency=rec.max_concurrency,
                started_at=int(time.time()),
                busy=True,
                hunting=hunt,
                hunt_attempt=initial_attempt if hunt else 0,
                hunt_max_attempts=hunt_max_attempts if hunt else 0,
                hunt_interval_seconds=hunt_interval,
                hunt_cancel_event=cancel_ev,
                hunt_history=history,
                last_attempt_at=history[-1]["at"] if history else None,
                next_attempt_at=time.time() + initial_delay_seconds if hunt and initial_delay_seconds > 0 else None,
            )
            if hunt:
                st.message = (
                    f"继续抢卡 {rec.requested_gpu}（已尝试 {initial_attempt} 次）…"
                    if resumed
                    else f"正在抢卡 {rec.requested_gpu}…"
                )
            else:
                st.message = f"正在申请 {rec.requested_gpu}…"
            st.append_log(st.message)
            self.db.update_worker_runtime_meta(
                rec.id,
                desired_state="hunting" if hunt else "running",
                last_phase="hunting" if hunt else "allocating",
                hunt_interval_seconds=hunt_interval,
                hunt_max_attempts=hunt_max_attempts if hunt else 0,
                hunt_attempt=initial_attempt if hunt else 0,
            )
            self._states[rec.id] = st

        thread = threading.Thread(
            target=self._run_start_job,
            args=(rec, is_brand_new, hunt, hunt_interval, hunt_max_attempts, cancel_ev, initial_delay_seconds, initial_attempt),
            name=f"colab-start-{rec.id}",
            daemon=True,
        )
        thread.start()
        return self.get_worker_status(rec.id)

    def _notify_bark(self, st: WorkerRuntimeState, title: str, body: str) -> None:
        if self.notifier is None or not self.notifier.get_base_url():
            return
        ok, msg = self.notifier.send(title, body)
        st.append_log(f"通知推送：{msg}" if ok else f"通知推送未送达：{msg}")

    def _run_start_job(
        self,
        rec: WorkerRecord,
        is_brand_new: bool = False,
        hunt: bool = False,
        hunt_interval: int = 30,
        hunt_max_attempts: int = 60,
        cancel_ev: threading.Event | None = None,
        initial_delay_seconds: float = 0.0,
        initial_attempt: int = 0,
    ) -> None:
        st = self._states[rec.id]
        cli, cli_env = self._cli_command_and_env(rec.account_id, assign_retries=3)
        session = rec.session_name
        created = False
        account_label = self._account_labels().get(rec.account_id, rec.account_id)

        try:
            if hunt:
                assert cancel_ev is not None
                if initial_delay_seconds > 0:
                    st.append_log(f"错峰排队等待 {initial_delay_seconds:.1f}s 后开始抢卡…")
                # Auto-retry hunting loop using 0 internal retries per attempt for fast cancel/reporting.
                hunt_cli, hunt_env = self._cli_command_and_env(
                    rec.account_id,
                    assign_retries=0,
                    request_timeout=45,
                )
                alloc_cmd = [*hunt_cli, "new", "-s", session, "--gpu", rec.requested_gpu]
                if rec.high_mem:
                    alloc_cmd.append("--high-mem")

                attempt = max(0, int(initial_attempt))
                delay = initial_delay_seconds
                while True:
                    cancel_ev.wait(delay)
                    with self._lock:
                        if st.paused:
                            st.message = "抢卡已暂停。"
                            self.db.update_worker_runtime_meta(rec.id, desired_state="paused", last_phase="paused")
                            return
                        if st.phase == "stopping":
                            st.phase = "stopped"
                            st.message = f"已手动取消抢卡（共尝试 {attempt} 次）。"
                            st.error = None
                            st.append_log(st.message)
                            self.db.update_worker_runtime_meta(rec.id, desired_state="stopped", last_phase="stopped")
                            return
                        if self._reloading.is_set():
                            return
                        if hunt_max_attempts and attempt >= hunt_max_attempts:
                            st.hunting = False
                            st.phase = "stopped"
                            st.message = "已达到抢卡尝试上限。"
                            self.db.update_worker_runtime_meta(rec.id, desired_state="stopped", last_phase="stopped")
                            return

                        attempt += 1
                        cap_str = f"/{hunt_max_attempts}" if hunt_max_attempts > 0 else ""
                        st.hunt_attempt = attempt
                        st.hunt_inflight = True
                        st.next_attempt_at = None
                        st.last_attempt_at = int(time.time())
                        st.message = f"抢卡中：第 {attempt}{cap_str} 次申请 {rec.requested_gpu}…"
                        st.append_log(st.message)
                    self.db.update_worker_runtime_meta(rec.id, hunt_attempt=attempt)

                    timed_out = False
                    try:
                        alloc_proc = subprocess.run(
                            alloc_cmd,
                            check=False,
                            env=hunt_env,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            creationflags=NO_WINDOW,
                            timeout=75,
                        )
                        alloc_rc = alloc_proc.returncode
                        alloc_out = alloc_proc.stdout or ""
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        alloc_rc = -1
                        alloc_out = "申请请求响应超时"

                    # A user can cancel while 'new' is blocked. Claim successful
                    # allocations under the same lock as cancel_hunt before notifying
                    # or deploying anything. A timeout leaves the allocation uncertain.
                    with self._lock:
                        st.hunt_inflight = False
                        cancelled = st.phase == "stopping" or st.paused
                        st.hunt_history = [*st.hunt_history[-7:], {
                            "attempt": attempt,
                            "at": st.last_attempt_at,
                            "failure_category": _allocation_failure(alloc_out) if alloc_rc else None,
                            "interrupted": cancelled,
                        }]
                        try:
                            self.workflows.record(rec.id, st.hunt_history)
                        except sqlite3.Error:
                            st.append_log("抢卡历史未写入，当前结果仍保留在面板内存中。")
                        if cancelled and (alloc_rc == 0 or timed_out):
                            st.message = "抢卡已暂停，正在释放可能已分配的 GPU…" if st.paused else "抢卡已取消，正在释放可能已分配的 GPU…"
                            st.append_log(st.message)
                        elif cancelled:
                            continue
                        elif alloc_rc == 0:
                            st.hunting = False
                            st.phase = "preparing"
                        elif self._reloading.is_set():
                            return
                    if cancelled:
                        self._run_stop_job(rec, cancelled_hunt=True)
                        return

                    if alloc_rc == 0:
                        created = True
                        st.append_log(f"第 {attempt} 次抢卡成功：会话 {session} 已分配 {rec.requested_gpu}。")
                        self._notify_bark(
                            st,
                            f"抢卡成功 · {rec.requested_gpu}",
                            f"账号 {account_label} 第 {attempt} 次已分配 {rec.requested_gpu}，正在自动加载模型。",
                        )
                        break

                    reason = "HTTP 503 暂无可用卡" if "503" in alloc_out else (
                        alloc_out.strip().splitlines()[-1] if alloc_out.strip() else f"exit={alloc_rc}"
                    )
                    st.append_log(f"第 {attempt}{cap_str} 次未抢到（{reason[:120]}）。")

                    if _is_accelerator_entitlement_rejection(alloc_out):
                        if not rec.high_mem:
                            self.record_gpu_entitlement_rejection(rec.account_id, rec.requested_gpu)
                        err_msg = (
                            f"Colab 后端拒绝 {rec.requested_gpu} 的高内存规格（high_mem=True），请改用 Standard 规格重试。"
                            if rec.high_mem
                            else f"当前账号无 {rec.requested_gpu} 机型准入权限（Colab 后端拒绝该加速器），已停止无效重试。"
                        )
                        with self._lock:
                            st.hunting = False
                            st.phase = "failed"
                            st.error = err_msg
                            st.message = err_msg
                            st.append_log(err_msg)
                        self.db.update_worker_runtime_meta(rec.id, desired_state="stopped", last_phase="failed")
                        if self._on_worker_offline is not None:
                            try:
                                self._on_worker_offline(rec.id)
                            except Exception:
                                pass
                        return

                    with self._lock:
                        if st.paused or st.phase == "stopping":
                            continue
                        if hunt_max_attempts > 0 and attempt >= hunt_max_attempts:
                            st.hunting = False
                            st.phase = "stopped"
                            st.error = None
                            st.message = f"暂未抢到 {rec.requested_gpu}（已尝试 {attempt} 次，达到上限）。"
                            st.append_log(st.message)
                            self.db.update_worker_runtime_meta(rec.id, desired_state="stopped", last_phase="stopped")
                            return
                        st.next_attempt_at = time.time() + hunt_interval
                        st.message = f"抢卡中（第 {attempt}{cap_str} 次未抢到），{hunt_interval} 秒后重试…"
                    delay = hunt_interval
            else:
                if is_brand_new:
                    session_missing = True
                else:
                    status_proc = subprocess.run(
                        [*cli, "status", "-s", session],
                        check=False,
                        env=cli_env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=NO_WINDOW,
                        timeout=90,
                    )
                    missing_marker = f"[colab] Session '{session}' not found."
                    session_missing = status_proc.returncode == 1 and missing_marker in status_proc.stdout.splitlines()

                    if status_proc.returncode != 0 and not session_missing:
                        raise RuntimeError(status_proc.stdout.strip() or "无法确认当前 Colab 会话状态。")

                if session_missing:
                    alloc_cmd = [*cli, "new", "-s", session, "--gpu", rec.requested_gpu]
                    if rec.high_mem:
                        alloc_cmd.append("--high-mem")
                    st.append_log(f"开始向 Google 申请 {rec.requested_gpu}（会话 {session}，最多重试 3 次）…")
                    alloc_proc = subprocess.run(
                        alloc_cmd,
                        check=False,
                        env=cli_env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=NO_WINDOW,
                        timeout=320,
                    )
                    for line in alloc_proc.stdout.splitlines():
                        st.append_log(line)
                    if alloc_proc.returncode != 0:
                        if "503" in alloc_proc.stdout:
                            with self._lock:
                                st.phase = "stopped"
                                st.error = None
                                st.message = f"暂未分配到 {rec.requested_gpu}（Google 当前暂无库存，可使用「自动抢卡」持续轮询）。"
                                st.append_log(st.message)
                            self.db.update_worker_runtime_meta(rec.id, desired_state="stopped", last_phase="stopped")
                            return
                        if _is_accelerator_entitlement_rejection(alloc_proc.stdout or "") and not rec.high_mem:
                            self.record_gpu_entitlement_rejection(rec.account_id, rec.requested_gpu)
                        raise RuntimeError(
                            alloc_proc.stdout.strip() or f"申请 {rec.requested_gpu} 失败（退出码 {alloc_proc.returncode}）。"
                        )
                    created = True
                    st.append_log(f"会话 {session} 分配成功。")
                else:
                    st.append_log(f"复用已存在的会话 {session}。")

            with self._lock:
                st.allocated_at = int(time.time())
                st.phase = "preparing"
                st.message = "已连接到 GPU 运行时，正在检查硬件并准备模型…"
            self.db.update_worker_runtime_meta(
                rec.id,
                desired_state="running",
                last_phase="preparing",
                allocated_at=st.allocated_at,
            )
            if self._reloading.is_set():
                return

            # Re-read latest worker prefs in case user toggled keep_alive during allocation.
            latest = self.db.get_worker(rec.id) or rec
            cache_url = ""
            cache_token = ""
            if self.bin_cache is not None and self.config.panel_public_url:
                cache_url = f"{self.config.panel_public_url}/api/internal/bin-cache"
                cache_token = self.bin_cache.issue_token()

            tunnel_url = ""
            tunnel_token = ""
            if self.tunnel_hub is not None and self.config.panel_public_url:
                ws_base = self.config.panel_public_url
                if ws_base.startswith("https://"):
                    ws_base = "wss://" + ws_base[len("https://") :]
                elif ws_base.startswith("http://"):
                    ws_base = "ws://" + ws_base[len("http://") :]
                tunnel_url = f"{ws_base}/api/internal/worker-tunnel/{rec.id}"
                tunnel_token = self.tunnel_hub.issue_token(rec.id)

            worker_profile = self.model_store.profile_from_json(latest.model_profile_json)
            bootstrap_code = build_remote_bootstrap_script(
                requested_gpu=latest.requested_gpu,
                idle_minutes=latest.idle_minutes,
                keep_alive=latest.keep_alive,
                max_concurrency=latest.max_concurrency,
                bin_cache_url=cache_url,
                bin_cache_token=cache_token,
                tunnel_url=tunnel_url,
                tunnel_token=tunnel_token,
                verify_mode="fast",
                model_profile=worker_profile,
            )

            if created and self.FRESH_SESSION_WARMUP_SECONDS > 0:
                st.append_log(f"会话已分配，等待 Colab 内核初始化（{self.FRESH_SESSION_WARMUP_SECONDS:.0f}s）…")
                time.sleep(self.FRESH_SESSION_WARMUP_SECONDS)

            last_ret = 1
            for exec_attempt in range(1, max(1, int(self.BOOTSTRAP_MAX_ATTEMPTS)) + 1):
                if self._reloading.is_set():
                    return
                reached_ready = False
                attempt_lines: list[str] = []
                proc = subprocess.Popen(
                    [*cli, "exec", "-s", session, "--timeout", "1800"],
                    env=cli_env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=NO_WINDOW,
                )
                assert proc.stdin is not None and proc.stdout is not None
                timed_out_ev = threading.Event()

                def _on_bootstrap_timeout(target_proc: Any = proc, flag: threading.Event = timed_out_ev) -> None:
                    flag.set()
                    _kill_proc_quietly(target_proc)

                watchdog = threading.Timer(self.BOOTSTRAP_TIMEOUT_SECONDS, _on_bootstrap_timeout)
                watchdog.daemon = True
                watchdog.start()
                try:
                    try:
                        proc.stdin.write(bootstrap_code)
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass

                    for raw_line in proc.stdout:
                        line = raw_line.rstrip("\r\n")
                        attempt_lines.append(line)
                        if line.startswith("COLABPANEL_HARDWARE "):
                            hw = line[len("COLABPANEL_HARDWARE ") :].strip()
                            with self._lock:
                                st.actual_gpu = hw
                                st.append_log(f"实际分配硬件：{hw}")
                            try:
                                self.db.update_worker(rec.id, actual_gpu=hw)
                            except KeyError:
                                pass
                        elif line.startswith("COLABPANEL_STAGE "):
                            stage = line[len("COLABPANEL_STAGE ") :].strip()
                            with self._lock:
                                if stage == "preparing":
                                    st.phase = "preparing"
                                    stage_msgs = {
                                        "laya": "正在安装并初始化 Laya 决策引擎…",
                                        "tts": "正在安装并初始化 VoxCPM2 语音克隆引擎…",
                                        "flashhead": "正在拉取并初始化 SoulX-FlashHead 实时口型渲染引擎…",
                                        "joyai": "正在拉取并初始化 JoyAI-Video-Edit 实时换装/换背景引擎（编译 FP8 算子与权重下载）…",
                                    }
                                    st.message = stage_msgs.get(worker_profile.engine, "正在编译 llama.cpp 并下载/校验模型权重…")
                                    st.append_log(st.message)
                                elif stage == "loading":
                                    st.phase = "loading"
                                    st.message = "正在将模型加载到 GPU 显存…"
                                    st.append_log(st.message)
                                elif stage == "ready":
                                    reached_ready = True
                                    st.phase = "ready"
                                    st.ready_at = int(time.time())
                                    st.message = "模型已就绪，已自动加入并发推理池。" if latest.in_pool else "模型已就绪（未加入并发池）。"
                                    st.append_log(st.message)
                        elif line.startswith("COLABPANEL_REPLY "):
                            payload_str = line[len("COLABPANEL_REPLY ") :].strip()
                            try:
                                payload = json.loads(payload_str)
                                reply_text = str(payload.get("reply", "")).strip()
                                with self._lock:
                                    st.reply_preview = reply_text
                                    st.append_log(f"模型自检回答：{reply_text[:120]}")
                            except ValueError:
                                st.append_log(line)
                        elif line.startswith("COLABPANEL_POLICY "):
                            st.append_log(f"空闲策略已生效：{line[len('COLABPANEL_POLICY ') :].strip()}")
                        elif line.startswith("COLABPANEL_TUNNEL "):
                            tstate = line[len("COLABPANEL_TUNNEL ") :].strip()
                            st.append_log("高速直连隧道已建立（零子进程并行转发）。" if tstate == "connected" else "直连隧道连接中，暂由标准链路兜底。")
                        elif line.startswith("COLABPANEL_MONITOR "):
                            try:
                                mon = json.loads(line[len("COLABPANEL_MONITOR ") :].strip())
                                now_ts = int(time.time())
                                with self._lock:
                                    st.telemetry = mon
                                    st.telemetry_at = now_ts
                            except ValueError:
                                pass
                        else:
                            st.append_log(line)

                    try:
                        last_ret = proc.wait(timeout=self.BOOTSTRAP_TIMEOUT_SECONDS)
                    except subprocess.TimeoutExpired:
                        timed_out_ev.set()
                        _kill_proc_quietly(proc)
                        try:
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                        last_ret = -1
                finally:
                    watchdog.cancel()
                    _kill_proc_quietly(proc)
                    poll_fn = getattr(proc, "poll", None)
                    if callable(poll_fn) and poll_fn() is None:
                        try:
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass

                if timed_out_ev.is_set():
                    last_ret = -1
                    attempt_lines.append("远端部署执行超时，已强制终止子进程。")
                    st.append_log("远端部署执行超时，已强制终止子进程。")
                if (
                    last_ret == 0
                    or reached_ready
                    or (self.tunnel_hub is not None and self.tunnel_hub.is_connected(rec.id))
                ):
                    last_ret = 0
                    break

                if self._reloading.is_set():
                    return

                joined = "\n".join(attempt_lines)
                if exec_attempt < self.BOOTSTRAP_MAX_ATTEMPTS and _is_transient_exec_output(joined):
                    delay = self.BOOTSTRAP_RETRY_BACKOFFS[
                        min(exec_attempt - 1, len(self.BOOTSTRAP_RETRY_BACKOFFS) - 1)
                    ]
                    msg = (
                        f"Colab 内核连接临时中断，保留已分配的 {rec.requested_gpu}，"
                        f"{delay:.0f}s 后自动重连继续部署（第 {exec_attempt + 1}/{self.BOOTSTRAP_MAX_ATTEMPTS} 次）…"
                    )
                    with self._lock:
                        st.message = msg
                        st.append_log(msg)
                    time.sleep(delay)
                    continue
                break

            if last_ret != 0:
                raise RuntimeError(f"远端准备或模型加载失败（退出码 {last_ret}），请查看下方日志。")

            now_ready = int(time.time())
            with self._lock:
                st.phase = "ready"
                if st.ready_at is None:
                    st.ready_at = now_ready
                st.last_kernel_exec_at = now_ready
                st.message = "模型已就绪并完成首次回答验证。"
                st.error = None
                st.busy = False
                need_probe = st.telemetry is None
                ready_hw = st.actual_gpu or rec.requested_gpu
                ready_secs = (st.ready_at - st.allocated_at) if st.allocated_at else None
            self.db.update_worker_runtime_meta(
                rec.id,
                desired_state="running",
                last_phase="ready",
                allocated_at=st.allocated_at,
                ready_at=st.ready_at,
                last_kernel_exec_at=now_ready,
            )

            if hunt:
                dur = f"，加载耗时 {ready_secs}s" if ready_secs is not None else ""
                latest_w = self.db.get_worker(rec.id) or rec
                policy_note = (
                    "已开启持续在线，用完请手动停止。"
                    if latest_w.keep_alive
                    else f"{latest_w.idle_minutes} 分钟未使用将自动释放。"
                )
                self._notify_bark(
                    st,
                    f"模型已就绪 · {rec.requested_gpu}",
                    f"账号 {account_label} · {ready_hw} 已就绪{dur}，可直接调用。{policy_note}",
                )

            # Only run fallback probe if inline telemetry wasn't emitted during bootstrap.
            if need_probe:
                try:
                    self.probe_worker_telemetry(rec.id)
                except Exception:
                    pass

        except Exception as exc:
            if self._reloading.is_set():
                return
            release_unconfirmed = False
            if created:
                st.append_log("首次启动未完成，正在自动释放刚申请的专用会话以防持续扣费…")
                self._cleanup_worker_resources(rec.id, revoke_leases=True, close_tunnel=True)
                try:
                    stop_proc = subprocess.run(
                        [*cli, "stop", "-s", session],
                        check=False,
                        env=cli_env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=NO_WINDOW,
                        timeout=60,
                    )
                    stop_out = stop_proc.stdout or ""
                    if stop_proc.returncode == 0 or f"Session '{session}' not found" in stop_out:
                        st.append_log("已自动释放刚申请的专用会话。")
                    else:
                        release_unconfirmed = True
                        tail = stop_out.strip().splitlines()[-1][:140] if stop_out.strip() else f"rc={stop_proc.returncode}"
                        st.append_log(f"自动释放未确认（{tail}），请在面板重试停止并核对 CU 消耗。")
                except Exception as stop_exc:
                    release_unconfirmed = True
                    st.append_log(f"自动释放异常（{type(stop_exc).__name__}），请在面板核对实例状态与 CU 消耗。")
            with self._lock:
                if st.paused:
                    st.phase = "offline"
                    st.error = str(exc)
                    st.message = "暂停期间未确认释放，请重试停止并核对 CU 消耗。"
                    st.append_log(st.message)
                    self.db.update_worker_runtime_meta(rec.id, desired_state="paused", last_phase="stopping")
                    return
                st.phase = "failed"
                st.error = str(exc)
                st.message = (
                    f"{exc}（自动释放未确认，请手动停止并核对 CU 消耗）" if release_unconfirmed else str(exc)
                )
                st.append_log(f"失败：{exc}")
            self.db.update_worker_runtime_meta(
                rec.id,
                desired_state="stopped",
                last_phase="stopping" if release_unconfirmed else "failed",
            )
        finally:
            with self._lock:
                st.hunting = False
                st.hunt_cancel_event = None
                st.busy = False
                st.updated_at = int(time.time())

    def stop_worker(self, worker_id: str) -> dict[str, Any]:
        rec = self.db.get_worker(worker_id)
        if rec is None:
            raise KeyError(f"GPU 实例 {worker_id} 不存在。")

        with self._lock:
            st = self._states.get(worker_id)
            if st is None:
                st = WorkerRuntimeState(
                    worker_id=rec.id,
                    account_id=rec.account_id,
                    session_name=rec.session_name,
                    requested_gpu=rec.requested_gpu,
                    max_concurrency=rec.max_concurrency,
                )
                self._states[worker_id] = st
            if st.busy:
                raise RuntimeError(f"实例 {worker_id} 当前正在执行操作，请稍后再试。")
            if st.phase == "paused":
                return self.cancel_hunt(worker_id)
            st.busy = True
            st.phase = "stopping"
            st.error = None
            st.message = f"正在释放会话 {rec.session_name}…"
            st.append_log(st.message)
            # Persist stopping intent immediately so a crash or hot-reload never resurrects this GPU.
            self.db.update_worker_runtime_meta(
                worker_id,
                desired_state="paused" if st.paused else "stopped",
                last_phase="stopping",
            )

        thread = threading.Thread(
            target=self._run_stop_job,
            args=(rec,),
            name=f"colab-stop-{rec.id}",
            daemon=True,
        )
        thread.start()
        return self.get_worker_status(worker_id)

    def _run_stop_job(self, rec: WorkerRecord, *, cancelled_hunt: bool = False) -> None:
        st = self._states[rec.id]
        try:
            self._cleanup_worker_resources(rec.id, revoke_leases=True, close_tunnel=True)
            cli, cli_env = self._cli_command_and_env(rec.account_id)
            proc = subprocess.run(
                [*cli, "stop", "-s", rec.session_name],
                check=False,
                env=cli_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=NO_WINDOW,
                timeout=90,
            )
            output = proc.stdout or ""
            for line in output.splitlines():
                st.append_log(line)
            if proc.returncode != 0 and f"Session '{rec.session_name}' not found" not in output:
                raise RuntimeError(output.strip() or f"停止失败（退出码 {proc.returncode}）。")
            with self._lock:
                st.phase = "paused" if st.paused else "stopped"
                st.actual_gpu = None
                st.telemetry = None
                st.telemetry_at = None
                st.reply_preview = None
                prefix = "已暂停抢卡。" if st.paused else "已取消抢卡。" if cancelled_hunt else ""
                st.message = prefix + "已释放此 GPU 运行时，请刷新核对 CU 消耗变化。"
                st.error = None
                self.db.update_worker_runtime_meta(rec.id, desired_state=st.phase, last_phase=st.phase)
        except Exception as exc:
            with self._lock:
                # Remain stoppable if the session may still be consuming CU; keep last_phase='stopping' in DB.
                st.phase = "offline" if cancelled_hunt or st.paused else "failed"
                st.error = str(exc)
                st.message = (
                    f"抢卡已{'暂停' if st.paused else '取消'}，释放未确认，请重试停止并核对 CU 消耗：{exc}"
                    if cancelled_hunt or st.paused
                    else f"停止失败：{exc}"
                )
                st.append_log(st.message)
                self.db.update_worker_runtime_meta(
                    rec.id,
                    desired_state="paused" if st.paused else "stopped",
                    last_phase="stopping",
                )
        finally:
            with self._lock:
                st.hunting = False
                st.hunt_cancel_event = None
                st.busy = False
                st.updated_at = int(time.time())

    def remove_worker_record(self, worker_id: str) -> None:
        with self._lock:
            st = self._states.get(worker_id)
            if st is not None and (st.busy or st.phase == "ready" or st.paused):
                raise RuntimeError("请先停止运行中的 GPU 实例，再移除记录。")
            self._states.pop(worker_id, None)
        self._cleanup_worker_resources(worker_id, revoke_leases=True, close_tunnel=True)
        if self._dispatcher is not None:
            forget = getattr(self._dispatcher, "forget_worker", None)
            if callable(forget):
                forget(worker_id)
        self.db.delete_worker(worker_id)

    def update_worker_policy(
        self,
        worker_id: str,
        *,
        idle_minutes: int | None = None,
        keep_alive: bool | None = None,
        in_pool: bool | None = None,
        max_concurrency: int | None = None,
    ) -> dict[str, Any]:
        """Update per-worker idle/keep-alive/pool/concurrency settings and live-sync if running."""
        updated = self.db.update_worker(
            worker_id,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            in_pool=in_pool,
            max_concurrency=max_concurrency,
        )
        synced_live = False
        sync_note = "已保存实例策略。"

        with self._lock:
            st = self._states.get(worker_id)
            if st is not None:
                st.max_concurrency = updated.max_concurrency
            can_sync = st is not None and not st.busy and st.phase == "ready"

        if can_sync and (idle_minutes is not None or keep_alive is not None):
            mode = (
                "持续在线（已禁用自动释放）"
                if updated.keep_alive
                else f"空闲 {updated.idle_minutes} 分钟后自动释放"
            )
            if self.tunnel_hub is not None and self.tunnel_hub.is_connected(worker_id):
                try:
                    self.tunnel_hub.rpc(
                        worker_id,
                        "policy",
                        {"idle_minutes": updated.idle_minutes, "keep_alive": updated.keep_alive},
                        timeout_seconds=8.0,
                    )
                    synced_live = True
                    sync_note = f"已通过直连隧道实时同步：{mode}。"
                    if st is not None:
                        st.append_log(sync_note)
                except Exception:
                    pass
            if not synced_live:
                cli, cli_env = self._cli_command_and_env(updated.account_id)
                try:
                    code = build_policy_update_script(
                        idle_minutes=updated.idle_minutes,
                        keep_alive=updated.keep_alive,
                    )
                    res = subprocess.run(
                        [*cli, "exec", "-s", updated.session_name, "--timeout", "30"],
                        check=False,
                        env=cli_env,
                        input=code,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=NO_WINDOW,
                        timeout=35,
                    )
                    if res.returncode == 0 and "COLABPANEL_POLICY" in res.stdout:
                        synced_live = True
                        sync_note = f"已实时同步到运行中的 Colab 内核：{mode}。"
                        self._record_kernel_exec(worker_id)
                        if st is not None:
                            st.append_log(sync_note)
                except Exception:
                    pass

        return {
            "worker": self.get_worker_status(worker_id),
            "synced_live": synced_live,
            "message": sync_note,
        }

    def update_account_policy(
        self,
        account_id: str,
        *,
        idle_minutes: int | None = None,
        keep_alive: bool | None = None,
        preferred_gpu: str | None = None,
    ) -> dict[str, Any]:
        """Update default per-account preferences (applied to newly launched workers)."""
        updated = self.db.update_account_prefs(
            account_id,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            preferred_gpu=preferred_gpu,
        )
        mode = "持续在线" if updated.keep_alive else f"空闲 {updated.idle_minutes} 分钟释放"
        return {
            "account_id": updated.id,
            "idle_minutes": updated.idle_minutes,
            "keep_alive": updated.keep_alive,
            "preferred_gpu": updated.preferred_gpu,
            "message": f"已保存账号默认策略（{mode}）。",
        }

    def probe_worker_telemetry(self, worker_id: str) -> dict[str, Any]:
        """Collect non-intrusive GPU telemetry (VRAM, util%, temp, health, idle countdown)."""
        rec = self.db.get_worker(worker_id)
        if rec is None:
            raise KeyError(f"GPU 实例 {worker_id} 不存在。")
        with self._lock:
            st = self._states.get(worker_id)
            if st is None or st.phase != "ready":
                raise RuntimeError("仅已就绪的 GPU 实例支持采集硬件监控。")
            if st.busy:
                raise RuntimeError("该实例当前正忙，请稍后刷新监控。")

        parsed: dict[str, Any] | None = None
        used_cli_exec = False
        if self.tunnel_hub is not None and self.tunnel_hub.is_connected(worker_id):
            try:
                parsed = self.tunnel_hub.rpc(worker_id, "monitor", timeout_seconds=10.0)
            except Exception:
                parsed = None

        if parsed is None:
            used_cli_exec = True
            cli, cli_env = self._cli_command_and_env(rec.account_id)
            proc = subprocess.run(
                [*cli, "exec", "-s", rec.session_name, "--timeout", "25"],
                check=False,
                env=cli_env,
                input=build_monitor_script(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=NO_WINDOW,
                timeout=30,
            )
            if proc.returncode != 0:
                if "not found" in proc.stdout.lower():
                    self.mark_worker_offline(worker_id, "Colab 会话已释放或断开")
                raise RuntimeError(proc.stdout.strip() or f"监控采集失败（退出码 {proc.returncode}）。")

            for line in proc.stdout.splitlines():
                if line.startswith("COLABPANEL_MONITOR "):
                    parsed = json.loads(line[len("COLABPANEL_MONITOR ") :].strip())
                    break
            if parsed is None:
                raise RuntimeError("未收到监控数据，请检查内核状态。")

        now = int(time.time())
        with self._lock:
            st.telemetry = parsed
            st.telemetry_at = now
            st.updated_at = now
        if used_cli_exec:
            self._record_kernel_exec(worker_id, now)
        return {"worker": self.get_worker_status(worker_id), "telemetry": parsed, "sampled_at": now}

    def _record_kernel_exec(self, worker_id: str, ts: int | None = None, *, is_heartbeat: bool = False) -> int:
        now = int(time.time()) if ts is None else int(ts)
        with self._lock:
            st = self._states.get(worker_id)
            if st is not None:
                st.last_kernel_exec_at = now
                if is_heartbeat:
                    st.last_heartbeat_at = now
                st.updated_at = now
        self.db.update_worker_runtime_meta(worker_id, last_kernel_exec_at=now)
        return now

    @staticmethod
    def _should_skip_heartbeat_for_imminent_idle(rec: WorkerRecord, st: WorkerRuntimeState) -> bool:
        if rec.keep_alive:
            return False
        tel = st.telemetry
        if not isinstance(tel, dict):
            return False
        idle_st = tel.get("idle_status")
        if not isinstance(idle_st, dict):
            return False
        rem_sec = idle_st.get("remaining_seconds")
        if rem_sec is None:
            return False
        try:
            return float(rem_sec) <= HEARTBEAT_IDLE_SKIP_SECONDS
        except (TypeError, ValueError):
            return False

    def _dispatch_worker_heartbeat(self, worker_id: str, *, reason: str = "scheduled") -> bool:
        with self._lock:
            st = self._states.get(worker_id)
            if st is None or st.busy or st.phase != "ready":
                return False
            if worker_id in self._heartbeat_inflight:
                return False
            self._heartbeat_inflight.add(worker_id)
            st.last_heartbeat_attempt_at = int(time.time())
        t = threading.Thread(
            target=self._send_worker_heartbeat,
            args=(worker_id, reason),
            name=f"colab-hb-{worker_id}",
            daemon=True,
        )
        t.start()
        return True

    def _send_worker_heartbeat(self, worker_id: str, reason: str = "scheduled") -> bool:
        try:
            if self._stop_event.is_set() or self._reloading.is_set():
                return False
            rec = self.db.get_worker(worker_id)
            if rec is None:
                return False
            now_start = int(time.time())
            with self._lock:
                st = self._states.get(worker_id)
                if st is None or st.busy or st.phase != "ready":
                    return False
                if self._should_skip_heartbeat_for_imminent_idle(rec, st):
                    return False
                prev_exec = st.last_kernel_exec_at or st.ready_at or st.allocated_at
                elapsed_sec = max(0, now_start - prev_exec) if prev_exec else None
                restore_rem: float | None = None
                if not rec.keep_alive and isinstance(st.telemetry, dict):
                    idle_st = st.telemetry.get("idle_status")
                    if isinstance(idle_st, dict) and idle_st.get("remaining_seconds") is not None:
                        try:
                            tel_age = max(0, now_start - int(st.telemetry_at or now_start))
                            restore_rem = max(15.0, float(idle_st["remaining_seconds"]) - tel_age)
                        except (TypeError, ValueError):
                            restore_rem = None

            cli, cli_env = self._cli_command_and_env(rec.account_id, assign_retries=1, request_timeout=25)
            res = subprocess.run(
                [*cli, "exec", "-s", rec.session_name, "--timeout", "25"],
                check=False,
                env=cli_env,
                input=build_heartbeat_script(restore_remaining_seconds=restore_rem),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=NO_WINDOW,
                timeout=30,
            )
            out_text = res.stdout or ""
            if res.returncode == 0:
                hb_payload: dict[str, Any] = {}
                for line in out_text.splitlines():
                    if line.startswith("COLABPANEL_HEARTBEAT "):
                        try:
                            hb_payload = json.loads(line[len("COLABPANEL_HEARTBEAT ") :].strip())
                        except ValueError:
                            hb_payload = {}
                        break
                self._record_kernel_exec(worker_id, is_heartbeat=True)
                details: list[str] = []
                if reason == "reconnect":
                    details.append("热更续接补发")
                if elapsed_sec is not None:
                    details.append(f"距上次内核交互 {elapsed_sec}s")
                if hb_payload.get("keep_alive") is True:
                    details.append("持续在线")
                elif hb_payload.get("deadline_in") is not None:
                    details.append(f"空闲剩余约 {hb_payload['deadline_in']}s")
                suffix = f"（{' · '.join(details)}）" if details else ""
                with self._lock:
                    st = self._states.get(worker_id)
                    if st is not None:
                        st.append_log(f"内核防断连静默心跳已确认{suffix}。")
                return True

            out_lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
            summary = out_lines[-1][:140] if out_lines else "(empty)"
            tunnel_live = self.tunnel_hub is not None and self.tunnel_hub.is_connected(worker_id)
            out_lower = out_text.lower()
            if not tunnel_live and (
                f"session '{rec.session_name.lower()}' not found" in out_lower
                or "not found" in summary.lower()
            ):
                self.mark_worker_offline(worker_id, f"Colab 会话已释放或断开（{summary}）")
                return False
            with self._lock:
                st = self._states.get(worker_id)
                if st is not None and st.phase == "ready":
                    st.append_log(
                        f"内核静默心跳失败（rc={res.returncode}：{summary}），{HEARTBEAT_RETRY_COOLDOWN_SECONDS}s 后重试。"
                    )
            return False
        except Exception as exc:
            with self._lock:
                st = self._states.get(worker_id)
                if st is not None and st.phase == "ready":
                    st.append_log(
                        f"内核静默心跳异常（{type(exc).__name__}），{HEARTBEAT_RETRY_COOLDOWN_SECONDS}s 后重试。"
                    )
            return False
        finally:
            with self._lock:
                self._heartbeat_inflight.discard(worker_id)

    def _run_heartbeat_tick(self, now: int | None = None) -> list[str]:
        """Inspect all ready workers and dispatch concurrent silent heartbeats for any due worker."""
        if self._stop_event.is_set() or self._reloading.is_set():
            return []
        ts = int(time.time()) if now is None else int(now)
        dispatched: list[str] = []
        for rec in self.db.list_workers():
            with self._lock:
                st = self._states.get(rec.id)
                if st is None or st.busy or st.phase != "ready":
                    continue
                if rec.id in self._heartbeat_inflight:
                    continue
                if self._should_skip_heartbeat_for_imminent_idle(rec, st):
                    continue
                last_exec = st.last_kernel_exec_at or rec.last_kernel_exec_at or st.ready_at or st.allocated_at or 0
                if (ts - last_exec) < HEARTBEAT_INTERVAL_SECONDS:
                    continue
                if st.last_heartbeat_attempt_at is not None and (ts - st.last_heartbeat_attempt_at) < HEARTBEAT_RETRY_COOLDOWN_SECONDS:
                    continue
            if self._dispatch_worker_heartbeat(rec.id, reason="scheduled"):
                dispatched.append(rec.id)
        return dispatched

    def _notify_bark_async(self, title: str, body: str) -> None:
        if self.notifier is None or not self.notifier.get_base_url():
            return

        def _send() -> None:
            try:
                assert self.notifier is not None
                self.notifier.send(title, body)
            except Exception:
                logger.warning("Async Bark notification failed", exc_info=True)

        threading.Thread(target=_send, name="colab-bark-notify", daemon=True).start()

    def reap_expired_leases(self, now: int | None = None) -> list[str]:
        """Revoke expired exclusive worker leases, close SSH forwarders, and auto-stop GPUs if configured."""
        expired = self.db.list_expired_active_leases(now=now)
        reaped: list[str] = []
        for lease in expired:
            with self.db.lease_lock(lease.worker_id):
                if self.db.revoke_lease(lease.id, now=now, expired_only=True) is None:
                    continue
                reaped.append(lease.id)
                # A new lease may have started between expiry and this background tick.
                has_others = bool(self.db.list_leases(worker_id=lease.worker_id, active_only=True, now=now))
                if not has_others and lease.lease_type == "ssh" and self.tunnel_hub is not None:
                    self.tunnel_hub.close_ssh_forwarder(lease.worker_id)
                    try:
                        if self.tunnel_hub.is_connected(lease.worker_id):
                            self.tunnel_hub.rpc(lease.worker_id, "ssh_set_cred", {"user": lease.ssh_user, "revoke": True}, timeout_seconds=5.0)
                    except Exception:
                        pass
                stop_hint = "（卡保留运行）"
                if lease.auto_stop_on_expire and not has_others:
                    disp = self._dispatcher
                    if disp is not None:
                        if not disp.begin_drain(lease.worker_id, allow_busy=False):
                            stop_hint = "，但实例仍有在途请求，暂未停卡，请稍后检查"
                        else:
                            try:
                                self.stop_worker(lease.worker_id)
                                stop_hint = "并已请求自动停卡"
                            except (KeyError, RuntimeError):
                                stop_hint = "，但未能停卡，请检查实例"
                            finally:
                                disp.end_drain(lease.worker_id)
                    else:
                        try:
                            self.stop_worker(lease.worker_id)
                            stop_hint = "并已请求自动停卡"
                        except (KeyError, RuntimeError):
                            stop_hint = "，但未能停卡，请检查实例"
            with self._lock:
                st = self._states.get(lease.worker_id)
                if st is not None:
                    st.append_log(f"成员「{lease.assignee_name}」的租约 {lease.id} 已到期并自动收回{stop_hint}。")
            self._notify_bark_async(
                "GPU 租约到期自动回收",
                f"「{lease.assignee_name}」的 {lease.lease_type.upper()} 租约（{lease.worker_id}）已到期{stop_hint}。",
            )
        return reaped

    def _heartbeat_loop(self) -> None:
        """Per-worker silent Jupyter kernel heartbeat scheduler (survives hot-reloads without resetting timers)."""
        while not self._stop_event.wait(HEARTBEAT_TICK_SECONDS):
            self._run_heartbeat_tick()
            self.reap_expired_leases()
