"""Cross-account multi-GPU cluster orchestrator for maintaining target pool replicas."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import ALLOWED_GPUS
from .db import PanelDatabase
from .runtime import RuntimeManager
from .storage import CredentialVault

logger = logging.getLogger(__name__)

CLUSTER_SETTING_KEY = "cluster_config"
RECONCILE_INTERVAL_SECONDS = 10.0
ACTIVE_PHASES = frozenset({"ready", "reconnecting", "allocating", "preparing", "loading", "hunting"})
PAID_GPUS = frozenset({"H100", "A100", "G4", "L4"})


def _is_cluster_worker(worker: dict[str, Any], engine: str) -> bool:
    """The cluster manages pooled workers of the default engine only."""
    return bool(worker.get("in_pool", True)) and (worker.get("engine") or "llama_cpp") == engine


def _occupies_slot(worker: dict[str, Any]) -> bool:
    # Keep a paused hunt's place, including while a late allocation is being released.
    return worker.get("phase") in ACTIVE_PHASES or bool(worker.get("paused"))


@dataclass
class ClusterConfig:
    enabled: bool = False
    target_replicas: int = 8
    gpu_priority: list[str] = field(default_factory=lambda: ["A100", "H100"])
    max_per_account: int = 2
    max_concurrency: int = 4
    idle_minutes: int = 10
    keep_alive: bool = False
    high_mem: bool = False
    interval_seconds: int = 30
    min_balance_cu: float = 5.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClusterConfig:
        raw_gpus = data.get("gpu_priority") or ["A100", "H100"]
        if isinstance(raw_gpus, str):
            raw_gpus = [g.strip().upper() for g in raw_gpus.split(",") if g.strip()]
        gpus = [g for g in raw_gpus if g in ALLOWED_GPUS]
        if not gpus:
            gpus = ["A100"]
        # Deduplicate while preserving priority order.
        seen: set[str] = set()
        deduped = []
        for g in gpus:
            if g not in seen:
                seen.add(g)
                deduped.append(g)

        return cls(
            enabled=bool(data.get("enabled", False)),
            target_replicas=max(1, min(16, int(data.get("target_replicas", 8)))),
            gpu_priority=deduped,
            max_per_account=max(1, min(5, int(data.get("max_per_account", 2)))),
            max_concurrency=max(1, min(32, int(data.get("max_concurrency", 4)))),
            idle_minutes=max(1, min(1440, int(data.get("idle_minutes", 10)))),
            keep_alive=bool(data.get("keep_alive", False)),
            high_mem=bool(data.get("high_mem", False)),
            interval_seconds=max(10, min(600, int(data.get("interval_seconds", 30)))),
            min_balance_cu=max(0.0, min(10000.0, float(data.get("min_balance_cu", 5.0)))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClusterOrchestrator:
    """Maintains a desired count of in-pool GPU workers spread evenly across accounts."""

    def __init__(
        self,
        db: PanelDatabase,
        vault: CredentialVault,
        runtime: RuntimeManager,
    ) -> None:
        self.db = db
        self.vault = vault
        self.runtime = runtime
        self._lock = threading.RLock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_reconcile_at: int | None = None
        self._last_action: str = ""
        self._config = self._load_config()

    def _load_config(self) -> ClusterConfig:
        raw = self.db.get_setting(CLUSTER_SETTING_KEY, "")
        if not raw:
            return ClusterConfig()
        try:
            return ClusterConfig.from_dict(json.loads(raw))
        except Exception:
            return ClusterConfig()

    def _save_config(self, cfg: ClusterConfig) -> None:
        self.db.set_setting(CLUSTER_SETTING_KEY, json.dumps(cfg.to_dict(), ensure_ascii=False))

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                name="colab-cluster-orchestrator",
                daemon=True,
            )
            self._thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        # Ensure any in-progress reconcile_once() has completed before reload checkpointing.
        with self._lock:
            pass

    def trigger_reconcile(self) -> None:
        """Wake the background reconciler immediately (e.g. after a worker drops offline)."""
        self._wake_event.set()

    def get_config(self) -> ClusterConfig:
        with self._lock:
            return ClusterConfig.from_dict(self._config.to_dict())

    def update_config(self, patch: dict[str, Any], *, reconcile_now: bool = True) -> dict[str, Any]:
        with self._lock:
            merged = self._config.to_dict()
            for key, value in patch.items():
                if value is not None:
                    merged[key] = value
            cfg = ClusterConfig.from_dict(merged)
            self._config = cfg
            self._save_config(cfg)
        if cfg.enabled:
            if reconcile_now:
                self.reconcile_once()
            else:
                self.trigger_reconcile()
        return self.status()

    def stop_cluster(
        self, *, cancel_hunts: bool = True, stop_workers: bool = False, stop_worker: Callable[[str], Any] | None = None
    ) -> dict[str, Any]:
        with self._lock:
            cfg = self.get_config()
            cfg.enabled = False
            self._config = cfg
            self._save_config(cfg)
            self._last_action = "已关闭集群自动补位"

        cancelled = 0
        stopped = 0
        if cancel_hunts or stop_workers:
            engine = self.runtime.model_store.get_profile().engine
            for w in self.runtime.list_workers():
                if not _is_cluster_worker(w, engine):
                    continue
                if cancel_hunts and (w.get("hunting") or w.get("phase") == "paused"):
                    try:
                        self.runtime.cancel_hunt(w["id"])
                        cancelled += 1
                    except Exception:
                        pass
                elif stop_workers and not w.get("busy") and w.get("phase") in ("ready", "offline"):
                    try:
                        (stop_worker or self.runtime.stop_worker)(w["id"])
                        stopped += 1
                    except Exception:
                        pass
        result = self.status()
        result["cancelled_hunts"] = cancelled
        result["stopping_workers"] = stopped
        return result

    def _allowed_gpus_for_account(
        self,
        cfg: ClusterConfig,
        balance: float | None,
        account_id: str = "",
        *,
        rejected_gpus: dict[str, set[str]] | None = None,
    ) -> list[str]:
        low_balance = balance is not None and balance < cfg.min_balance_cu
        acct_rejected = rejected_gpus.get(account_id, ()) if (rejected_gpus is not None and account_id) else None
        allowed: list[str] = []
        for g in cfg.gpu_priority:
            if low_balance and g in PAID_GPUS:
                continue
            if account_id:
                if acct_rejected is not None:
                    if g.upper() in acct_rejected:
                        continue
                elif self.runtime.is_gpu_rejected_for_account(account_id, g):
                    continue
            allowed.append(g)
        return allowed

    def _pick_gpu_for_account(
        self,
        cfg: ClusterConfig,
        balance: float | None,
        account_id: str = "",
        *,
        rejected_gpus: dict[str, set[str]] | None = None,
    ) -> str | None:
        allowed = self._allowed_gpus_for_account(cfg, balance, account_id, rejected_gpus=rejected_gpus)
        return allowed[0] if allowed else None

    def reconcile_once(self) -> list[dict[str, Any]]:
        """Run one reconcile cycle: launch staggered cross-account hunts up to target_replicas."""
        with self._lock:
            cfg = self.get_config()
            if not cfg.enabled:
                return []

            # Freeze the default for the whole tick, including all new hunts.
            profile = self.runtime.model_store.get_profile()
            workers = self.runtime.list_workers()
            active_in_pool = [
                w for w in workers if _is_cluster_worker(w, profile.engine) and _occupies_slot(w)
            ]
            deficit = cfg.target_replicas - len(active_in_pool)
            self._last_reconcile_at = int(time.time())
            if deficit <= 0:
                return []

            active_by_account: dict[str, int] = {}
            for w in workers:
                if _occupies_slot(w):
                    aid = w["account_id"]
                    active_by_account[aid] = active_by_account.get(aid, 0) + 1

            latest_samples = self.db.latest_samples_by_account()
            accounts = self.db.list_accounts()
            rejected_gpus = self.runtime.get_rejected_account_gpus()

            # Build candidate list with balance & capacity.
            candidates: list[tuple[str, float | None, str]] = []
            bal_by_account: dict[str, float | None] = {}
            for acc in accounts:
                sample = latest_samples.get(acc.id)
                bal = float(sample.balance) if sample is not None else None
                gpu = self._pick_gpu_for_account(cfg, bal, acc.id, rejected_gpus=rejected_gpus)
                if gpu is None:
                    continue
                if not self.vault.has_grant(acc.id):
                    continue
                bal_by_account[acc.id] = bal
                candidates.append((acc.id, bal, gpu))

            launched: list[dict[str, Any]] = []
            for idx in range(deficit):
                # Pick account with fewest active workers first, then highest known balance.
                eligible = [
                    (active_by_account.get(aid, 0), -(bal if bal is not None else 999999.0), aid, gpu)
                    for aid, bal, gpu in candidates
                    if active_by_account.get(aid, 0) < cfg.max_per_account
                ]
                if not eligible:
                    break
                eligible.sort()
                _, _, chosen_aid, chosen_gpu = eligible[0]

                # Rotate through account-allowed paid GPUs if multiple are listed and we launch several slots.
                acct_gpus = self._allowed_gpus_for_account(
                    cfg, bal_by_account.get(chosen_aid), chosen_aid, rejected_gpus=rejected_gpus
                )
                if len(acct_gpus) > 1 and chosen_gpu != "T4":
                    paid_choices = [g for g in acct_gpus if g in PAID_GPUS]
                    if paid_choices:
                        chosen_gpu = paid_choices[(len(active_in_pool) + idx) % len(paid_choices)]

                try:
                    st = self.runtime.hunt_worker(
                        chosen_aid,
                        gpu=chosen_gpu,
                        model_profile=profile,
                        interval_seconds=cfg.interval_seconds,
                        max_attempts=0,
                        idle_minutes=cfg.idle_minutes,
                        keep_alive=cfg.keep_alive,
                        high_mem=cfg.high_mem,
                        max_concurrency=cfg.max_concurrency,
                        in_pool=True,
                        initial_delay_seconds=idx * 2.5,
                    )
                    launched.append(st)
                    active_by_account[chosen_aid] = active_by_account.get(chosen_aid, 0) + 1
                except Exception as exc:
                    logger.warning("Cluster hunt launch failed for account %s (%s): %s", chosen_aid, chosen_gpu, exc)
                    # Exclude this account for the rest of this tick if it failed immediately.
                    active_by_account[chosen_aid] = cfg.max_per_account

            if launched:
                self._last_action = f"自动补位发起 {len(launched)} 路抢卡"
            elif deficit > 0:
                self._last_action = f"尚缺 {deficit} 卡（当前可用账号配额已满或余额不足）"
            return launched

    def status(self, *, workers: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        with self._lock:
            cfg = self.get_config()
            engine = self.runtime.model_store.get_profile().engine
            if workers is None:
                workers = self.runtime.list_workers(log_workers=set())
            workers = [w for w in workers if _is_cluster_worker(w, engine)]
            ready_in_pool = sum(1 for w in workers if w.get("phase") == "ready")
            active_in_pool = sum(1 for w in workers if _occupies_slot(w))
            hunting_count = sum(1 for w in workers if w.get("phase") == "hunting")
            paused_count = sum(1 for w in workers if w.get("paused"))
            starting_count = max(0, active_in_pool - ready_in_pool - hunting_count - paused_count)

            latest_samples = self.db.latest_samples_by_account()
            rejected_gpus = self.runtime.get_rejected_account_gpus()
            eligible_accounts = 0
            for acc in self.db.list_accounts():
                sample = latest_samples.get(acc.id)
                bal = float(sample.balance) if sample is not None else None
                if self._pick_gpu_for_account(cfg, bal, acc.id, rejected_gpus=rejected_gpus) is None:
                    continue
                if self.vault.has_grant(acc.id):
                    eligible_accounts += 1

            return {
                **cfg.to_dict(),
                "ready_replicas": ready_in_pool,
                "active_replicas": active_in_pool,
                "hunting_replicas": hunting_count,
                "paused_replicas": paused_count,
                "starting_replicas": starting_count,
                "eligible_accounts": eligible_accounts,
                "max_cluster_capacity": eligible_accounts * cfg.max_per_account,
                "last_reconcile_at": self._last_reconcile_at,
                "last_action": self._last_action,
            }

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.reconcile_once()
            except Exception:
                logger.exception("Cluster orchestrator reconcile tick failed")
            self._wake_event.wait(timeout=RECONCILE_INTERVAL_SECONDS)
            self._wake_event.clear()
