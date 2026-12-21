"""Multi-account, multi-GPU concurrent OpenAI-compatible HTTP gateway with load balancing & queue."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .config import AppConfig
from .db import PanelDatabase, WorkerLeaseRecord, WorkerRecord
from .model_config import MODEL_PRESETS
from .runtime import RuntimeManager
from .storage import CredentialVault
from .worker_tunnel import WorkerTunnelHub

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
logger = logging.getLogger(__name__)


def gateway_body_limit(path: str) -> int:
    return 32_000_000 if path.startswith("/v1/avatar/") else 16_000_000


def tts_sidecar(engine: str, gpu: str | None) -> bool:
    return engine == "flashhead" and "H100" in (gpu or "").upper()


def route_candidates[T](
    model: str | None,
    engine: str | None,
    lookup: Callable[[str | None, str | None], list[T]],
    has_sidecar: Callable[[T], bool],
) -> list[T]:
    """Use the same model and sidecar fallback order for routing and panel snapshots."""
    ready = lookup(model, engine)
    if not ready and model and engine in ("laya", "tts", "flashhead", "joyai"):
        ready = lookup(None, engine)
    if not ready and engine == "tts":
        ready = [w for w in lookup(None, "flashhead") if has_sidecar(w)]
    return ready


# Executed inside the selected Colab kernel; prompts are strictly passed as base64 data.
KERNEL_PROXY_CELL = """
import base64 as _b64, json as _json, requests as _requests
from pathlib import Path as _Path
def _channel_request():
    def emit(kind, data):
        print("COLABCHANNEL " + kind + " " + _b64.b64encode(data).decode("ascii"), flush=True)
    if "qwen_idle" not in globals() or "ensure_model" not in globals():
        emit("unavailable", b"Colab model is not started. Start a GPU worker from the Web Control Panel.")
        return
    body = _json.loads(_b64.b64decode("PAYLOAD"))
    with qwen_idle.activity():
        headers = {"Authorization": "Bearer " + _Path(env["QWEN_KEY_FILE"]).read_text().strip().splitlines()[0]}
        with _requests.post(
            local_base + "/v1/chat/completions",
            json=body,
            headers=headers,
            stream=True,
            timeout=(5, 300),
        ) as response:
            emit("status", str(response.status_code).encode())
            if response.ok and body.get("stream"):
                for line in response.iter_lines(chunk_size=1):
                    if line.startswith(b"data:"):
                        emit("event", line)
            else:
                emit("body", response.content)
_channel_request()
"""

KERNEL_SYSTEMONE_CELL = """
import base64 as _b64, json as _json, requests as _requests
from pathlib import Path as _Path
def _channel_systemone():
    def emit(kind, data):
        print("COLABCHANNEL " + kind + " " + _b64.b64encode(data).decode("ascii"), flush=True)
    if "qwen_idle" not in globals() or "model_is_ready" not in globals():
        emit("unavailable", b"Laya runtime is not started. Start a Laya GPU worker from the Web Control Panel.")
        return
    body = _json.loads(_b64.b64decode("PAYLOAD"))
    with qwen_idle.activity():
        headers = {"Authorization": "Bearer " + _Path(env["QWEN_KEY_FILE"]).read_text().strip().splitlines()[0]}
        with _requests.post(
            local_base + "/v1/systemone",
            json=body,
            headers=headers,
            timeout=(5, 180),
        ) as response:
            emit("status", str(response.status_code).encode())
            emit("body", response.content)
_channel_systemone()
"""

ALLOWED_OPENAI_FIELDS = (
    "model",
    "messages",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "stop",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
)


class NoReadyWorkerError(RuntimeError):
    """Raised when no ready in-pool GPU worker is available."""


class PoolBusyError(RuntimeError):
    """Raised when all GPU slots are busy and the wait queue is full or timed out."""


class _ClientDisconnectError(Exception):
    """Raised when the downstream HTTP client disconnects while receiving a response."""


def _safe_kill(proc: Any) -> None:
    try:
        poll = getattr(proc, "poll", None)
        if not callable(poll) or poll() is None:
            proc.kill()
    except OSError:
        pass


def _close_stream_quietly(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


@dataclass
class _WorkerMetrics:
    in_flight: int = 0
    served: int = 0
    failed: int = 0
    total_latency_ms: float = 0.0
    ewma_latency_ms: float = 0.0
    last_seq: int = 0


@dataclass(eq=False)
class _Waiter:
    capacities: dict[str, int]
    wake: threading.Event = field(default_factory=threading.Event)
    queued_at: float = field(default_factory=time.monotonic)


@dataclass
class _InferenceSample:
    engine: str
    model: str
    started: float = field(default_factory=time.monotonic)
    attempts: int = 0
    ok: bool = False
    queue_ms: float = 0
    first_event_ms: float | None = None


@dataclass
class _Totals:
    requests: int = 0
    succeeded: int = 0
    attempts: int = 0
    retried: int = 0
    queue_ms: float = 0
    elapsed_ms: float = 0
    first_event_ms: float = 0
    streams: int = 0

    def merge(self, other: _Totals) -> None:
        for key, value in vars(other).items():
            setattr(self, key, getattr(self, key) + value)


class GatewayQuality:
    """Bounded per-minute aggregates. No individual request, key or input is retained."""

    def __init__(self) -> None:
        self._buckets: OrderedDict[tuple[int, str, str], _Totals] = OrderedDict()
        self._lock = threading.Lock()
        self._since = int(time.time())

    def record(self, sample: _InferenceSample) -> None:
        minute = int(time.time()) // 60
        elapsed = (time.monotonic() - sample.started) * 1000
        with self._lock:
            key = (minute, sample.engine, sample.model)
            bucket = self._buckets.setdefault(key, _Totals())
            bucket.requests += 1
            bucket.succeeded += int(sample.ok)
            bucket.attempts += sample.attempts
            bucket.retried += max(sample.attempts - 1, 0)
            bucket.queue_ms += sample.queue_ms
            bucket.elapsed_ms += elapsed
            if sample.first_event_ms is not None:
                bucket.first_event_ms += sample.first_event_ms
                bucket.streams += 1
            while len(self._buckets) > 16384 or next(iter(self._buckets))[0] <= minute - 1440:
                (timestamp, _, _), _ = self._buckets.popitem(last=False)
                self._since = max(self._since, (timestamp + 1) * 60)

    def snapshot(self, minutes: int) -> dict[str, Any]:
        now = int(time.time())
        start = (now // 60 - minutes + 1) * 60
        totals: dict[tuple[str, str], _Totals] = {}
        with self._lock:
            since = max(self._since, start)
            for (minute, engine, model), bucket in reversed(self._buckets.items()):
                if minute * 60 < start:
                    break
                totals.setdefault((engine, model), _Totals()).merge(bucket)
        rows = []
        for (engine, model), count in sorted(totals.items()):
            rows.append({
                "engine": engine,
                "model": model,
                "requests": count.requests,
                "succeeded": count.succeeded,
                "failed": count.requests - count.succeeded,
                "attempts": count.attempts,
                "retries": count.retried,
                "queue_ms": round(count.queue_ms / count.requests, 1),
                "elapsed_ms": round(count.elapsed_ms / count.requests, 1),
                "first_event_ms": round(count.first_event_ms / count.streams, 1) if count.streams else None,
                "streams": count.streams,
            })
        return {"since": since, "until": now, "minutes": minutes, "persistent": False, "rows": rows}


class WorkerPoolDispatcher:
    """Transport-aware, prefix-affinity & least-loaded scheduler with dynamic wait queue."""

    MAX_PREFIX_ENTRIES = 512

    def __init__(
        self,
        runtime: RuntimeManager,
        *,
        tunnel_hub: WorkerTunnelHub | None = None,
        queue_timeout_seconds: float = 60.0,
        max_queue_size: int = 0,
    ) -> None:
        self.runtime = runtime
        self.tunnel_hub = tunnel_hub
        self.queue_timeout_seconds = queue_timeout_seconds
        self.max_queue_size = max_queue_size  # 0 = dynamic max(32, total_capacity * 4)
        self._cond = threading.Condition()
        self._metrics: dict[str, _WorkerMetrics] = {}
        self._prefix_affinity: OrderedDict[str, str] = OrderedDict()
        self._affinity_hits = 0
        self._seq = 0
        self._waiters: list[_Waiter] = []
        self._draining: set[str] = set()
        self._reloading = False
        self._routing_version = 0
        self.quality = GatewayQuality()
        self._total_requests = 0
        self._total_failed = 0
        self._last_request_at: int | None = None
        self._last_status_code: int | None = None

    def _effective_max_queue(self, total_capacity: int, *, engine: str | None = None) -> int:
        if self.max_queue_size > 0:
            return self.max_queue_size
        if engine == "laya":
            # Laya requests are ~50ms fast short decisions: allow deep burst queue so 96+ bursts never 429.
            return max(128, total_capacity * 16)
        return max(32, total_capacity * 4)

    def _get_metric(self, worker_id: str) -> _WorkerMetrics:
        m = self._metrics.get(worker_id)
        if m is None:
            m = _WorkerMetrics()
            self._metrics[worker_id] = m
        return m

    def _is_direct(self, worker_id: str) -> bool:
        return self.tunnel_hub is not None and self.tunnel_hub.is_connected(worker_id)

    def _remember_affinity(self, prefix_key: str, worker_id: str) -> None:
        self._prefix_affinity[prefix_key] = worker_id
        self._prefix_affinity.move_to_end(prefix_key)
        while len(self._prefix_affinity) > self.MAX_PREFIX_ENTRIES:
            self._prefix_affinity.popitem(last=False)

    def _wake_next(self, worker_id: str) -> None:
        """Notify the oldest compatible waiter under the scheduler lock."""
        for waiter in self._waiters:
            if worker_id in waiter.capacities:
                if self._get_metric(worker_id).in_flight < waiter.capacities[worker_id]:
                    waiter.wake.set()
                break

    def _ready_workers(
        self, model: str | None, engine: str | None, only_worker_id: str | None
    ) -> list[WorkerRecord]:
        def supports_tts(w: WorkerRecord) -> bool:
            # H100 FlashHead has a route for a co-located VoxCPM2 sidecar.
            return tts_sidecar(w.engine, w.actual_gpu or w.requested_gpu)

        if only_worker_id:
            single = self.runtime.get_ready_worker_by_id(only_worker_id)
            if single is None:
                return []
            if engine and single.engine != engine and not (engine == "tts" and supports_tts(single)):
                return []
            if engine in ("flashhead", "tts", "joyai") and not self._is_direct(single.id):
                return []
            return [single]

        def lookup(alias: str | None, kind: str | None) -> list[WorkerRecord]:
            ready = self.runtime.get_ready_pool_workers(model=alias, engine=kind)
            if kind in ("flashhead", "tts", "joyai"):
                ready = [w for w in ready if self._is_direct(w.id)]
            return [w for w in ready if not self.is_draining(w.id)]

        return route_candidates(model, engine, lookup, supports_tts)

    def in_flight(self, worker_id: str) -> int:
        with self._cond:
            return self._get_metric(worker_id).in_flight

    def is_draining(self, worker_id: str) -> bool:
        with self._cond:
            return self._reloading or worker_id in self._draining

    def set_reloading(self, enabled: bool) -> None:
        """Close admission before the process-wide drain, including pending lease requests."""
        with self._cond:
            self._reloading = enabled
            self._routing_version += 1
            if enabled:
                for waiter in self._waiters:
                    waiter.wake.set()

    def begin_drain(self, worker_id: str, *, allow_busy: bool) -> bool:
        with self._cond:
            if self._reloading or worker_id in self._draining or (not allow_busy and self.in_flight(worker_id)):
                return False
            self._draining.add(worker_id)
            self._routing_version += 1
            for waiter in self._waiters:
                if worker_id in waiter.capacities:
                    waiter.wake.set()
            return True

    def end_drain(self, worker_id: str) -> None:
        with self._cond:
            self._draining.discard(worker_id)
            self._routing_version += 1
            self._wake_next(worker_id)

    def wait_worker_idle(self, worker_id: str, timeout: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self.in_flight(worker_id) == 0, timeout=max(0, timeout))

    def acquire(
        self,
        *,
        exclude_ids: set[str] | None = None,
        prefix_key: str | None = None,
        model: str | None = None,
        engine: str | None = None,
        only_worker_id: str | None = None,
        sample: _InferenceSample | None = None,
    ) -> WorkerRecord:
        excluded = exclude_ids or set()
        deadline = time.monotonic() + self.queue_timeout_seconds
        waiter: _Waiter | None = None
        try:
            while True:
                # SQL and runtime locks must not block a concurrent slot release.
                with self._cond:
                    if self._reloading:
                        raise NoReadyWorkerError("网关正在热重载，请稍后重试。")
                    version = self._routing_version
                ready = self._ready_workers(model, engine, only_worker_id)
                candidates = [w for w in ready if w.id not in excluded]
                if not candidates:
                    if only_worker_id:
                        raise NoReadyWorkerError("您专属分配的 GPU 实例当前未就绪或已离线，请联系管理员。")
                    target_desc = f" {model}" if model else (f" {engine}" if engine else "")
                    raise NoReadyWorkerError(
                        f"当前并发池中没有已就绪的{target_desc} Colab GPU 实例。请在控制面板启动对应模型实例。"
                    )
                with self._cond:
                    if version != self._routing_version:
                        # A stop request may have completed while reading the ready list.
                        continue
                    candidates = [w for w in candidates if w.id not in self._draining]
                    if not candidates:
                        raise NoReadyWorkerError("匹配的 GPU 实例正在排空请求。")
                    if waiter is not None and time.monotonic() >= deadline:
                        raise PoolBusyError("所有 GPU 并发槽位均已满载，排队等待超时，请稍后重试。")
                    # Never let a new arrival take the slot of an earlier compatible waiter.
                    reserved: set[str] = set()
                    for earlier in self._waiters:
                        if earlier is waiter:
                            break
                        reserved.update(earlier.capacities)
                    preferred_wid = self._prefix_affinity.get(prefix_key) if prefix_key else None
                    latencies = (self._get_metric(w.id).ewma_latency_ms for w in candidates)
                    fastest = min((ms for ms in latencies if ms > 0), default=1.0)
                    best: WorkerRecord | None = None
                    best_key: tuple[int, int, float, int, float] | None = None
                    for w in candidates:
                        m = self._get_metric(w.id)
                        if w.id in reserved or m.in_flight >= w.max_concurrency:
                            continue
                        transport_rank = 0 if self._is_direct(w.id) else 1
                        affinity_rank = 0 if (preferred_wid is not None and w.id == preferred_wid) else 1
                        util_ratio = m.in_flight / max(1, w.max_concurrency)
                        # At equal load defer slow workers by at most three turns. Unknown
                        # workers get a first sample and a recovered worker cannot starve.
                        penalty = max(0, min(3, int(m.ewma_latency_ms / fastest) - 1))
                        key = (transport_rank, affinity_rank, util_ratio, m.last_seq + penalty, m.ewma_latency_ms)
                        if best_key is None or key < best_key:
                            best_key = key
                            best = w

                    if best is not None:
                        self._seq += 1
                        m = self._get_metric(best.id)
                        m.in_flight += 1
                        m.last_seq = self._seq
                        if prefix_key:
                            if preferred_wid is not None and best.id == preferred_wid:
                                self._affinity_hits += 1
                            self._remember_affinity(prefix_key, best.id)
                        return best

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise PoolBusyError("所有 GPU 并发槽位均已满载，排队等待超时，请稍后重试。")

                    capacities = {w.id: w.max_concurrency for w in candidates}
                    if waiter is None:
                        queue_limit = self._effective_max_queue(sum(capacities.values()), engine=engine)
                        compatible_waiters = sum(
                            1 for existing in self._waiters if existing.capacities.keys() & capacities.keys()
                        )
                        if compatible_waiters >= queue_limit:
                            raise PoolBusyError("并发请求排队队列已满，请稍后重试或增加 GPU 实例。")
                        waiter = _Waiter(capacities)
                        self._waiters.append(waiter)
                    else:
                        removed = waiter.capacities.keys() - capacities.keys()
                        waiter.capacities = capacities
                        for wid in removed:
                            self._wake_next(wid)
                        waiter.wake.clear()
                # Periodically discover pool membership or capacity changes without a release.
                waiter.wake.wait(timeout=min(remaining, 0.5))
        finally:
            if waiter is not None:
                if sample is not None:
                    sample.queue_ms += (time.monotonic() - waiter.queued_at) * 1000
                with self._cond:
                    self._waiters.remove(waiter)
                    for wid in waiter.capacities:
                        self._wake_next(wid)

    def forget_worker(self, worker_id: str) -> None:
        """Prune metrics and affinity entries for a removed worker when idle."""
        with self._cond:
            m = self._metrics.get(worker_id)
            if m is not None and m.in_flight == 0:
                self._metrics.pop(worker_id, None)
            self._draining.discard(worker_id)
            stale_keys = [k for k, wid in self._prefix_affinity.items() if wid == worker_id]
            for k in stale_keys:
                self._prefix_affinity.pop(k, None)

    def release(
        self,
        worker_id: str,
        *,
        ok: bool,
        status_code: int,
        latency_ms: float,
        client_disconnected: bool = False,
    ) -> None:
        with self._cond:
            m = self._get_metric(worker_id)
            m.in_flight = max(0, m.in_flight - 1)
            self._last_request_at = int(time.time())
            self._last_status_code = status_code
            if not client_disconnected:
                self._total_requests += 1
                if ok:
                    m.served += 1
                    m.total_latency_ms += latency_ms
                    m.ewma_latency_ms = latency_ms if m.ewma_latency_ms <= 0 else (0.7 * m.ewma_latency_ms + 0.3 * latency_ms)
                else:
                    m.failed += 1
                    self._total_failed += 1
            self._wake_next(worker_id)
            self._cond.notify_all()  # Only drain observers wait on this condition.

    def record_rejected(self, status_code: int) -> None:
        with self._cond:
            self._total_requests += 1
            self._total_failed += 1
            self._last_request_at = int(time.time())
            self._last_status_code = status_code

    def wait_for_drain(self, timeout_seconds: float = 30.0) -> int:
        """Wait until all active in-flight inference requests complete (up to timeout_seconds)."""
        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        with self._cond:
            while True:
                active = sum(m.in_flight for m in self._metrics.values())
                if active <= 0:
                    return 0
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return active
                self._cond.wait(timeout=min(remaining, 0.25))

    def snapshot_stats(self, db: PanelDatabase) -> dict[str, Any]:
        ready_workers = self.runtime.get_ready_pool_workers()
        direct_ids = self.tunnel_hub.connected_worker_ids() if self.tunnel_hub is not None else set()
        default_alias = self.runtime.model_store.get_profile().alias
        worker_map = {w.id: w for w in db.list_workers()}
        routing_mode = db.get_routing_mode()
        with self._cond:
            stale_metric_ids = [
                wid
                for wid, m in self._metrics.items()
                if wid not in worker_map and wid not in direct_ids and m.in_flight == 0
            ]
            for wid in stale_metric_ids:
                self._metrics.pop(wid, None)
            per_worker: dict[str, dict[str, Any]] = {}
            total_capacity = 0
            active_in_flight = 0
            direct_ready = 0
            by_model: dict[str, int] = {}
            known_ids = {w.id for w in ready_workers} | set(self._metrics.keys()) | direct_ids
            for w in ready_workers:
                m = self._get_metric(w.id)
                total_capacity += w.max_concurrency
                active_in_flight += m.in_flight
                if w.id in direct_ids:
                    direct_ready += 1
                eff_alias = w.model_alias or default_alias
                by_model[eff_alias] = by_model.get(eff_alias, 0) + 1
            for wid in known_ids:
                m = self._metrics.get(wid) or _WorkerMetrics()
                avg_ms = round(m.total_latency_ms / m.served, 1) if m.served > 0 else None
                tinfo = self.tunnel_hub.connection_info(wid) if self.tunnel_hub is not None else None
                wrec = worker_map.get(wid)
                per_worker[wid] = {
                    "draining": wid in self._draining,
                    "in_flight": m.in_flight,
                    "served": m.served,
                    "failed": m.failed,
                    "avg_latency_ms": avg_ms,
                    "ewma_latency_ms": round(m.ewma_latency_ms, 1) if m.served else None,
                    "transport": "direct_ws" if tinfo is not None else "colab_exec",
                    "tunnel_rtt_ms": tinfo["rtt_ms"] if tinfo is not None else None,
                    "engine": wrec.engine if wrec is not None else "llama_cpp",
                    "model_alias": (wrec.model_alias or default_alias) if wrec is not None else default_alias,
                }
            return {
                "routing_mode": routing_mode,
                "ready_workers_count": len(ready_workers),
                "direct_workers_count": direct_ready,
                "by_model": by_model,
                "total_capacity": total_capacity,
                "active_in_flight": active_in_flight,
                "all_in_flight": sum(m.in_flight for m in self._metrics.values()),
                "reloading": self._reloading,
                "queued_requests": len(self._waiters),
                "max_queue_size": self._effective_max_queue(total_capacity),
                "queue_timeout_seconds": self.queue_timeout_seconds,
                "total_requests": self._total_requests,
                "total_failed": self._total_failed,
                "affinity_hits": self._affinity_hits,
                "last_request_at": self._last_request_at,
                "last_status_code": self._last_status_code,
                "per_worker": per_worker,
            }


def _error_body(message: str, error_type: str = "upstream_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type}}


def _compute_prefix_key(messages: Any) -> str | None:
    """Compute a stable conversation-prefix hash for prompt-cache sticky routing across multiple GPUs."""
    if not isinstance(messages, list) or not messages:
        return None
    parts: list[str] = []
    total_chars = 0
    for msg in messages[:2]:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", ""))
        content = msg.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        else:
            text = ""
        parts.append(f"{role}:{text[:2048]}")
        total_chars += len(text)
    # Apply sticky routing for multi-turn chats (>= 2 messages) or substantial prompts (>= 512 chars).
    if len(messages) < 2 and total_chars < 512:
        return None
    raw = "\n".join(parts).encode("utf-8", errors="ignore")
    if not raw:
        return None
    return hashlib.sha256(raw).hexdigest()[:24]


def _validate_messages(messages: Any) -> bool:
    if not isinstance(messages, list) or not messages:
        return False
    for message in messages:
        if not isinstance(message, dict):
            return False
        content = message.get("content")
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                    return False
            continue
        return False
    return True


def _extract_last_user_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") not in ("user", "system", None):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
            joined = "".join(parts).strip()
            if joined:
                return joined
    return ""


def _openai_messages_to_systemone(body: dict[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI chat.completions payload into a native Laya /v1/systemone request."""
    raw_text = _extract_last_user_text(body.get("messages"))
    if raw_text.startswith("{"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "state" in parsed and "questions" in parsed:
                return parsed
        except ValueError:
            pass
    # Fallback for plain-text probes (e.g. new-api channel health-check "hi") or simple classification.
    return {
        "state": {"text": raw_text or "health check"},
        "questions": {
            "intent": {
                "type": "choice",
                "instructions": "Classify the user message intent and confirm service readiness.",
                "criteria": {
                    "greeting": "greeting, ping, or health check",
                    "question": "question or information request",
                    "task": "actionable task or instruction",
                    "other": "other text",
                },
            }
        },
    }


def _wrap_systemone_as_openai_chat(
    model_name: str,
    laya_bytes: bytes,
    *,
    prompt_chars: int = 0,
) -> dict[str, Any]:
    """Wrap a Laya /v1/systemone JSON response in a standard OpenAI chat.completion envelope for new-api."""
    text = laya_bytes.decode("utf-8", errors="replace").strip()
    prompt_tokens = max(1, prompt_chars // 4)
    completion_tokens = max(1, len(text) // 4)
    return {
        "id": f"chatcmpl-laya-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _wrap_systemone_as_openai_sse(
    model_name: str,
    laya_bytes: bytes,
    *,
    prompt_chars: int = 0,
) -> list[bytes]:
    text = laya_bytes.decode("utf-8", errors="replace").strip()
    cid = f"chatcmpl-laya-{int(time.time() * 1000)}"
    created = int(time.time())
    prompt_tokens = max(1, prompt_chars // 4)
    completion_tokens = max(1, len(text) // 4)
    chunk1 = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    chunk2 = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return [
        b"data: " + json.dumps(chunk1, ensure_ascii=False).encode("utf-8"),
        b"data: " + json.dumps(chunk2, ensure_ascii=False).encode("utf-8"),
        b"data: [DONE]",
    ]


class _GatewayHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        server_address: tuple[str, int],
        config: AppConfig,
        db: PanelDatabase,
        vault: CredentialVault,
        runtime: RuntimeManager,
        dispatcher: WorkerPoolDispatcher,
        tunnel_hub: WorkerTunnelHub | None = None,
        popen_factory: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        super().__init__(server_address, _GatewayHandler)
        self.app_config = config
        self.db = db
        self.vault = vault
        self.runtime = runtime
        self.dispatcher = dispatcher
        self.tunnel_hub = tunnel_hub
        self.model_store = runtime.model_store
        self.popen_factory = popen_factory

    @property
    def channel_key(self) -> bytes:
        return self.vault.get_or_create_channel_key().encode("utf-8")

    def active_model_alias(self) -> str:
        return self.model_store.get_profile().alias or self.app_config.model_alias

    def available_model_aliases(self) -> list[str]:
        aliases = self.runtime.get_available_model_aliases()
        default_alias = self.active_model_alias()
        if default_alias and default_alias not in aliases:
            aliases.insert(0, default_alias)
        return aliases

    def routing_catalog(self) -> tuple[list[str], set[str]]:
        """Build allowed model names and Laya alias set using a single DB worker scan."""
        default_alias = self.active_model_alias()
        workers = self.db.list_workers()
        allowed: list[str] = [default_alias] if default_alias else []
        laya_names: set[str] = {
            str(p["alias"]) for p in MODEL_PRESETS if p.get("engine") == "laya" and p.get("alias")
        }
        for rec in workers:
            if rec.engine == "ssh":
                continue
            alias = rec.model_alias or default_alias
            if alias and alias not in allowed:
                allowed.append(alias)
            if rec.engine == "laya":
                laya_names.add(rec.model_alias or "laya")
        for p in MODEL_PRESETS:
            if p.get("engine") == "ssh":
                continue
            alias = str(p.get("alias") or "")
            if alias and alias not in allowed:
                allowed.append(alias)
        return allowed, laya_names

    def is_laya_model_name(self, model_name: str) -> bool:
        _, laya_names = self.routing_catalog()
        return model_name in laya_names

    def allowed_model_names(self) -> list[str]:
        allowed, _ = self.routing_catalog()
        return allowed


class _GatewayHandler(BaseHTTPRequestHandler):
    server: _GatewayHTTPServer  # type: ignore[assignment]
    timeout = 30.0
    _auth_lease: WorkerLeaseRecord | None = None
    _response_started = False
    _sample: _InferenceSample | None = None

    def _write_client(self, data: bytes, *, flush: bool = False) -> None:
        try:
            self.wfile.write(data)
            if flush:
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
            raise _ClientDisconnectError(str(exc)) from exc

    def _end_headers_checked(self) -> None:
        try:
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
            raise _ClientDisconnectError(str(exc)) from exc

    def _send_event(self, event: bytes) -> None:
        self._write_client(event + b"\n\n", flush=True)
        if self._sample is not None and self._sample.first_event_ms is None:
            self._sample.first_event_ms = (time.monotonic() - self._sample.started) * 1000

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def end_headers(self) -> None:
        # Even a failed socket write can have sent some bytes to the client.
        self._response_started = True
        super().end_headers()

    def _send_bytes(self, code: int, data: bytes, content_type: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self._end_headers_checked()
        self._write_client(data)

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        self._send_bytes(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _check_auth(self) -> bool:
        self._auth_lease = None
        auth_hdr = self.headers.get("Authorization", "")
        received = auth_hdr.encode("utf-8")
        expected = b"Bearer " + self.server.channel_key
        if hmac.compare_digest(received, expected):
            return True
        if auth_hdr.startswith("Bearer sk-share-"):
            raw_token = auth_hdr[7:].strip()
            key_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            lease = self.server.db.find_active_lease_by_api_key_hash(key_hash)
            if lease is not None and lease.lease_type == "api":
                self._auth_lease = lease
                return True
            self._send_json(401, _error_body("专属访问密钥无效、已过期或已被管理员吊销。", "authentication_error"))
            return False
        self._send_json(401, _error_body("A valid channel key is required.", "authentication_error"))
        return False

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            stats = self.server.dispatcher.snapshot_stats(self.server.db)
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": self.server.active_model_alias(),
                    "models": self.server.available_model_aliases(),
                    "ready_by_model": stats.get("by_model", {}),
                    "ready_workers": stats["ready_workers_count"],
                    "direct_workers": stats["direct_workers_count"],
                    "total_capacity": stats["total_capacity"],
                    "active_in_flight": stats["active_in_flight"],
                    "queued_requests": stats["queued_requests"],
                    "affinity_hits": stats["affinity_hits"],
                },
            )
            return
        if not self._check_auth():
            return
        if path != "/v1/models":
            self._send_json(404, _error_body("Unknown route.", "invalid_request_error"))
            return
        if self._auth_lease is not None:
            w = self.server.db.get_worker(self._auth_lease.worker_id)
            aliases = [w.model_alias or self.server.active_model_alias()] if w is not None else []
        else:
            aliases = self.server.available_model_aliases()
        self._send_json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": alias,
                        "object": "model",
                        "created": 0,
                        "owned_by": "dedicated-gpu" if self._auth_lease is not None else "local-colab-pool",
                    }
                    for alias in aliases
                ],
            },
        )

    def do_POST(self) -> None:
        self._response_started = False
        path = self.path.split("?", 1)[0]
        if not self._check_auth():
            return
        if path not in ("/v1/chat/completions", "/v1/systemone", "/v1/audio/speech", "/v1/avatar/prepare", "/v1/avatar/render"):
            self._send_json(404, _error_body("Unknown route.", "invalid_request_error"))
            return

        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None:
            self._send_json(411, _error_body("Content-Length header is required.", "invalid_request_error"))
            return
        try:
            length = int(raw_cl)
        except ValueError:
            self._send_json(400, _error_body("Invalid Content-Length header.", "invalid_request_error"))
            return
        if length < 0:
            self._send_json(400, _error_body("Invalid Content-Length header.", "invalid_request_error"))
            return
        if length == 0:
            self._send_json(400, _error_body("Request body must not be empty.", "invalid_request_error"))
            return
        max_len = gateway_body_limit(path)
        if length > max_len:
            self._send_json(413, _error_body(f"Payload up to {max_len // 1_000_000} MB is required.", "invalid_request_error"))
            return
        try:
            raw_body = self.rfile.read(length)
        except OSError:
            self._send_json(400, _error_body("Invalid request payload.", "invalid_request_error"))
            return
        if len(raw_body) < length:
            self._send_json(400, _error_body("Incomplete request payload.", "invalid_request_error"))
            return

        if path == "/v1/avatar/render":
            meta: dict[str, Any] = {}
            meta_b64 = self.headers.get("X-Avatar-Meta", "").strip()
            if meta_b64:
                try:
                    meta = json.loads(base64.b64decode(meta_b64).decode("utf-8"))
                except Exception:
                    self._send_json(400, _error_body("Invalid X-Avatar-Meta header.", "invalid_request_error"))
                    return
            elif self.headers.get("Content-Type", "").startswith("application/json"):
                try:
                    jbody = json.loads(raw_body)
                    if not isinstance(jbody, dict) or not jbody.get("audio_b64"):
                        raise ValueError("audio_b64 required")
                    raw_body = base64.b64decode(jbody.pop("audio_b64"))
                    meta = jbody
                except Exception:
                    self._send_json(400, _error_body("Invalid JSON avatar render payload.", "invalid_request_error"))
                    return
            meta["action"] = "render"
            session_key = self.headers.get("X-Session-Key", "").strip() or str(meta.get("session_key") or meta.get("avatar_id") or "")
            self._dispatch_avatar_with_failover(meta, audio_bytes=raw_body, session_key=session_key or None)
            return

        try:
            body = json.loads(raw_body)
            if not isinstance(body, dict):
                self._send_json(400, _error_body("JSON object body is required.", "invalid_request_error"))
                return
        except (ValueError, UnicodeError):
            self._send_json(400, _error_body("Invalid JSON body.", "invalid_request_error"))
            return

        if path == "/v1/audio/speech":
            text = str(body.get("input") or body.get("text") or "").strip()
            if not text:
                self._send_json(400, _error_body("Field 'input' is required.", "invalid_request_error"))
                return
            target_model = str(body.get("model") or "").strip() or None
            session_key = self.headers.get("X-Session-Key", "").strip() or str(body.get("voice_id") or "")
            self._dispatch_tts_with_failover(body, target_model=target_model, session_key=session_key or None)
            return

        if path == "/v1/avatar/prepare":
            if not body.get("image_b64"):
                self._send_json(400, _error_body("Field 'image_b64' is required.", "invalid_request_error"))
                return
            body["action"] = "prepare"
            session_key = self.headers.get("X-Session-Key", "").strip() or str(body.get("avatar_id") or "")
            self._dispatch_avatar_with_failover(body, audio_bytes=b"", session_key=session_key or None)
            return

        if path == "/v1/systemone":
            target_model = str(body.get("model") or "").strip() or None
            if target_model:
                _, laya_names = self.server.routing_catalog()
                if target_model not in laya_names:
                    target_model = None
            self._dispatch_systemone_with_failover(body, target_model=target_model, wrap_openai_model=None)
            return

        model_name = str(body.get("model") or "").strip()
        if self._auth_lease is not None:
            dedicated = self.server.db.get_worker(self._auth_lease.worker_id)
            allowed = [dedicated.model_alias or self.server.active_model_alias()] if dedicated else []
            laya_names = (
                {dedicated.model_alias or "laya"}
                if (dedicated is not None and dedicated.engine == "laya")
                else {str(p["alias"]) for p in MODEL_PRESETS if p.get("engine") == "laya" and p.get("alias")}
            )
        else:
            allowed, laya_names = self.server.routing_catalog()
        if not model_name or model_name not in allowed:
            self._send_json(
                400,
                _error_body(
                    f"Model must be one of {allowed}.",
                    "invalid_request_error",
                ),
            )
            return
        if not _validate_messages(body.get("messages")):
            self._send_json(
                400,
                _error_body("This channel accepts non-empty text messages and tool calls.", "invalid_request_error"),
            )
            return

        if model_name in laya_names:
            sys1_body = _openai_messages_to_systemone(body)
            prompt_chars = len(_extract_last_user_text(body.get("messages")))
            self._dispatch_systemone_with_failover(
                sys1_body,
                target_model=model_name,
                wrap_openai_model=model_name,
                stream_openai=bool(body.get("stream")),
                prompt_chars=prompt_chars,
            )
            return

        self._dispatch_with_failover(body, target_model=model_name)

    def _build_exec_cmd_and_env(self, worker: WorkerRecord) -> tuple[list[str], dict[str, str] | None]:
        cfg = self.server.app_config
        if cfg.use_wsl:
            cmd = [r"C:\Windows\System32\wsl.exe", "-d", cfg.wsl_distro, "--exec"]
            if worker.account_id != "primary":
                cmd.extend(["env", f"QWEN_COLAB_ACCOUNT={worker.account_id}"])
            cmd.extend([cfg.wsl_cli_path, "exec", "-s", worker.session_name, "--timeout", "180"])
            return cmd, None

        env = {
            **os.environ,
            "COLAB_PANEL_ROOT": str(cfg.data_root),
            "QWEN_COLAB_ACCOUNT": worker.account_id,
        }
        if cfg.master_key:
            env["COLAB_PANEL_MASTER_KEY"] = cfg.master_key
        acc = self.server.db.get_account(worker.account_id)
        if acc and acc.proxy_url:
            env["HTTP_PROXY"] = acc.proxy_url
            env["HTTPS_PROXY"] = acc.proxy_url
        cmd = [sys.executable, "-m", "colab_panel.cli_wrapper", "exec", "-s", worker.session_name, "--timeout", "300"]
        return cmd, env

    def _dispatch(
        self,
        engine: str,
        target_model: str | None,
        run: Callable[[WorkerRecord], tuple[bool, int, str | None, bool]],
        *,
        prefix_key: str | None = None,
    ) -> None:
        """Run each attempt under one slot, retrying only before a response starts."""
        # Only validated aliases are recorded. Binary endpoints accept arbitrary model
        # hints, so they use the resolved worker name or a generic service label.
        alias = target_model if engine in ("llama_cpp", "laya") else None
        sample = _InferenceSample(engine, alias or engine)
        self._sample = sample
        client_disconnected = False
        try:
            client_disconnected = self._dispatch_attempts(sample, target_model, run, prefix_key)
        finally:
            self._sample = None
            if not client_disconnected:
                self.server.dispatcher.quality.record(sample)

    def _dispatch_attempts(
        self,
        sample: _InferenceSample,
        target_model: str | None,
        run: Callable[[WorkerRecord], tuple[bool, int, str | None, bool]],
        prefix_key: str | None,
    ) -> bool:
        engine = sample.engine
        lease = self._auth_lease
        excluded: set[str] = set()
        last_error = ""
        max_attempts = 1 if lease else (4 if engine in ("flashhead", "tts") else 6)
        for _ in range(max_attempts):
            try:
                worker = self.server.dispatcher.acquire(
                    exclude_ids=excluded,
                    prefix_key=prefix_key,
                    model=target_model,
                    engine=engine,
                    only_worker_id=lease.worker_id if lease else None,
                    sample=sample,
                )
            except NoReadyWorkerError as exc:
                if not excluded:
                    self.server.dispatcher.record_rejected(503)
                self._send_json(503, _error_body(last_error or str(exc), "service_unavailable"))
                return False
            except PoolBusyError as exc:
                self.server.dispatcher.record_rejected(429)
                self._send_json(429, _error_body(str(exc), "rate_limit_error"))
                return False

            started = time.monotonic()
            complete = mark_offline = success = client_disconnected = False
            status = 503
            try:
                if lease:
                    # The lease may have expired or been revoked while waiting for a slot.
                    current = self.server.db.find_active_lease_by_api_key_hash(lease.api_key_hash)
                    if current is None or current.id != lease.id:
                        status = 401
                        self._send_json(status, _error_body("专属访问密钥已失效。", "authentication_error"))
                        return False
                sample.attempts += 1
                if engine == "tts" and worker.engine == "flashhead":
                    sample.model = "voxcpm2"
                elif worker.model_alias:
                    sample.model = worker.model_alias
                complete, code, error, mark_offline = run(worker)
                if complete:
                    status = code
                    success = error is None and 200 <= code < 300
                    sample.ok = success
                else:
                    last_error = error or f"会话 {worker.session_name} 无响应"
            except _ClientDisconnectError:
                client_disconnected = True
                status = 499
                self.close_connection = True
                return True
            except Exception as exc:
                # Unexpected local/transport errors are not evidence of GPU loss.
                logger.warning("Gateway %s attempt on %s failed (%s)", engine, worker.id, type(exc).__name__)
                last_error = "推理请求执行失败，请检查网关和实例状态。"
            finally:
                self.server.dispatcher.release(
                    worker.id,
                    ok=success,
                    status_code=status,
                    latency_ms=(time.monotonic() - started) * 1000.0,
                    client_disconnected=client_disconnected,
                )

            if complete:
                if success and lease:
                    self.server.db.increment_lease_served(lease.id)
                return False
            if self._response_started:
                self.close_connection = True
                return False
            # Building a response may fail while encoding an upstream header.
            # Never carry buffered bytes over into the retry or final 503.
            self._headers_buffer = []
            if mark_offline:
                self.server.runtime.mark_worker_offline(worker.id, last_error)
            excluded.add(worker.id)

        self._send_json(503, _error_body(last_error, "service_unavailable"))
        return False

    def _dispatch_with_failover(self, body: dict[str, Any], *, target_model: str | None = None) -> None:
        self._dispatch(
            "llama_cpp",
            target_model,
            lambda worker: self._run_on_worker(worker, body),
            prefix_key=_compute_prefix_key(body.get("messages")),
        )

    def _dispatch_systemone_with_failover(
        self,
        body: dict[str, Any],
        *,
        target_model: str | None = None,
        wrap_openai_model: str | None = None,
        stream_openai: bool = False,
        prompt_chars: int = 0,
    ) -> None:
        def run(worker: WorkerRecord) -> tuple[bool, int, str | None, bool]:
            ok, code, response, error, offline = self._run_systemone_on_worker(worker, body)
            if not ok or response is None:
                return False, code, error, offline
            if not wrap_openai_model or not 200 <= code < 300:
                self._send_bytes(code, response)
            elif stream_openai:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache, no-transform")
                self._end_headers_checked()
                for ev in _wrap_systemone_as_openai_sse(wrap_openai_model, response, prompt_chars=prompt_chars):
                    self._send_event(ev)
            else:
                self._send_json(200, _wrap_systemone_as_openai_chat(wrap_openai_model, response, prompt_chars=prompt_chars))
            return True, code, None, False

        self._dispatch("laya", target_model, run)

    def _run_systemone_on_worker(
        self,
        worker: WorkerRecord,
        body: dict[str, Any],
    ) -> tuple[bool, int, bytes | None, str | None, bool]:
        hub = self.server.tunnel_hub
        if hub is not None and hub.is_connected(worker.id):
            upstream_status = 502
            resp_bytes: bytes | None = None
            unavailable_msg: str | None = None
            disconnected = False
            stream = hub.stream_systemone(worker.id, body, timeout_seconds=180.0)
            try:
                for kind, value in stream:
                    if kind == "status":
                        upstream_status = int(value)
                    elif kind == "unavailable":
                        unavailable_msg = value.decode("utf-8", errors="replace")
                    elif kind == "body":
                        resp_bytes = value
            except (ConnectionError, TimeoutError, OSError) as exc:
                disconnected = True
                unavailable_msg = str(exc)
            finally:
                _close_stream_quietly(stream)
            if resp_bytes is not None:
                return True, upstream_status, resp_bytes, None, False
            return False, upstream_status, None, unavailable_msg, not disconnected

        # CLI fallback
        payload_b64 = base64.b64encode(json.dumps(body, ensure_ascii=False).encode("utf-8")).decode("ascii")
        program = KERNEL_SYSTEMONE_CELL.replace("PAYLOAD", payload_b64)
        upstream_status = 502
        resp_bytes = None
        unavailable_msg = None
        exec_cmd, exec_env = self._build_exec_cmd_and_env(worker)
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "creationflags": NO_WINDOW,
        }
        if exec_env is not None:
            popen_kwargs["env"] = exec_env
        proc = self.server.popen_factory(exec_cmd, **popen_kwargs)
        timer = threading.Timer(190, _safe_kill, args=(proc,))
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(program.encode("utf-8"))
            proc.stdin.close()
            for line in proc.stdout:
                if not line.startswith(b"COLABCHANNEL "):
                    continue
                parts = line.rstrip(b"\r\n").split(b" ", 2)
                if len(parts) != 3:
                    continue
                _, kind, encoded = parts
                value = base64.b64decode(encoded)
                if kind == b"status":
                    upstream_status = int(value)
                elif kind == b"unavailable":
                    unavailable_msg = value.decode("utf-8", errors="replace")
                elif kind == b"body":
                    resp_bytes = value
            proc.wait()
        finally:
            timer.cancel()
            _safe_kill(proc)
            proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
        return resp_bytes is not None, upstream_status, resp_bytes, unavailable_msg, resp_bytes is None

    def _stream_binary_tunnel_call(
        self,
        iterator: Any,
        *,
        default_content_type: str,
    ) -> tuple[bool, int, str | None, bool]:
        wrote = False
        upstream_status = 502
        resp_headers: dict[str, str] = {}
        unavailable_msg: str | None = None
        disconnected = False

        def _ensure_headers_sent() -> None:
            nonlocal wrote
            if wrote:
                return
            self.send_response(upstream_status)
            ctype = resp_headers.get("Content-Type") or default_content_type
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            for hk, hv in resp_headers.items():
                if hk.lower() not in ("content-type", "content-length", "transfer-encoding", "connection"):
                    self.send_header(hk, str(hv))
            self._end_headers_checked()
            self.close_connection = True
            wrote = True

        try:
            for kind, value in iterator:
                if kind == "headers":
                    try:
                        resp_headers = json.loads(value.decode("utf-8"))
                    except Exception:
                        resp_headers = {}
                elif kind == "status":
                    upstream_status = int(value)
                elif kind == "unavailable":
                    unavailable_msg = value.decode("utf-8", errors="replace")
                elif kind == "chunk":
                    _ensure_headers_sent()
                    if value:
                        self._write_client(value, flush=True)
                elif kind == "body":
                    self._send_bytes(
                        upstream_status,
                        value,
                        content_type=resp_headers.get("Content-Type") or default_content_type,
                    )
                    wrote = True
            if not wrote and 200 <= upstream_status < 300 and unavailable_msg is None:
                _ensure_headers_sent()
        except _ClientDisconnectError:
            raise
        except (ConnectionError, TimeoutError, OSError) as exc:
            disconnected = True
            unavailable_msg = str(exc)
        finally:
            _close_stream_quietly(iterator)
        return wrote, upstream_status, unavailable_msg, not wrote and not disconnected

    def _dispatch_tts_with_failover(
        self,
        body: dict[str, Any],
        *,
        target_model: str | None = None,
        session_key: str | None = None,
    ) -> None:
        def run(worker: WorkerRecord) -> tuple[bool, int, str | None, bool]:
            hub = self.server.tunnel_hub
            if hub is None or not hub.is_connected(worker.id):
                return False, 503, "TTS 实例直连隧道未连接", False
            return self._stream_binary_tunnel_call(
                hub.stream_tts(worker.id, body, timeout_seconds=180.0), default_content_type="audio/pcm"
            )

        self._dispatch("tts", target_model, run, prefix_key=f"tts:{session_key}" if session_key else None)

    def _dispatch_avatar_with_failover(
        self,
        meta: dict[str, Any],
        *,
        audio_bytes: bytes = b"",
        session_key: str | None = None,
    ) -> None:
        def run(worker: WorkerRecord) -> tuple[bool, int, str | None, bool]:
            hub = self.server.tunnel_hub
            if hub is None or not hub.is_connected(worker.id):
                return False, 503, "口型渲染实例直连隧道未连接", False
            return self._stream_binary_tunnel_call(
                hub.stream_avatar(worker.id, meta, audio_bytes=audio_bytes, timeout_seconds=240.0),
                default_content_type="application/json" if meta.get("action") == "prepare" else "video/mp4",
            )

        target_model = str(meta.get("model") or "").strip() or None
        self._dispatch("flashhead", target_model, run, prefix_key=f"avatar:{session_key}" if session_key else None)

    def _run_on_worker(self, worker: WorkerRecord, body: dict[str, Any]) -> tuple[bool, int, str | None, bool]:
        outgoing = {k: body[k] for k in ALLOWED_OPENAI_FIELDS if k in body}
        # Qwen4 chat template supports exact levels: xhigh, high, low, off (map OpenAI medium/none safely).
        effort = outgoing.get("reasoning_effort")
        if isinstance(effort, str):
            norm = effort.strip().lower()
            effort_map = {"medium": "low", "minimal": "low", "none": "off", "off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}
            if norm in effort_map:
                outgoing["reasoning_effort"] = effort_map[norm]
            else:
                outgoing.pop("reasoning_effort", None)
        hub = self.server.tunnel_hub
        if hub is not None and hub.is_connected(worker.id):
            wrote, status_code, unavailable_msg, disconnected = self._run_on_worker_direct(worker, outgoing)
            if wrote:
                return True, status_code, unavailable_msg, False
            if disconnected:
                # Tunnel dropped before any response byte: retry once via CLI fallback or failover cleanly.
                return False, status_code, unavailable_msg or "直连隧道断开", False
            return False, status_code, unavailable_msg, True

        wrote, status_code, unavailable_msg = self._run_on_worker_cli(worker, outgoing)
        return wrote, status_code, unavailable_msg, not wrote

    def _run_on_worker_direct(
        self,
        worker: WorkerRecord,
        outgoing: dict[str, Any],
    ) -> tuple[bool, int, str | None, bool]:
        hub = self.server.tunnel_hub
        assert hub is not None
        wrote = False
        upstream_status = 502
        unavailable_msg: str | None = None
        disconnected = False
        stream = hub.stream_chat(worker.id, outgoing, timeout_seconds=320.0)
        try:
            for kind, value in stream:
                if kind == "status":
                    upstream_status = int(value)
                elif kind == "unavailable":
                    unavailable_msg = value.decode("utf-8", errors="replace")
                elif kind == "body":
                    self._send_bytes(upstream_status, value)
                    wrote = True
                elif kind == "event":
                    if not wrote:
                        self.send_response(upstream_status)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache, no-transform")
                        self._end_headers_checked()
                        wrote = True
                    self._send_event(value)
        except _ClientDisconnectError:
            raise
        except (ConnectionError, TimeoutError, OSError) as exc:
            disconnected = True
            unavailable_msg = str(exc)
        finally:
            _close_stream_quietly(stream)
        return wrote, upstream_status, unavailable_msg, disconnected

    def _run_on_worker_cli(self, worker: WorkerRecord, outgoing: dict[str, Any]) -> tuple[bool, int, str | None]:
        payload_b64 = base64.b64encode(json.dumps(outgoing, ensure_ascii=False).encode("utf-8")).decode("ascii")
        program = KERNEL_PROXY_CELL.replace("PAYLOAD", payload_b64)

        wrote = False
        upstream_status = 502
        unavailable_msg: str | None = None
        exec_cmd, exec_env = self._build_exec_cmd_and_env(worker)
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "creationflags": NO_WINDOW,
        }
        if exec_env is not None:
            popen_kwargs["env"] = exec_env
        proc = self.server.popen_factory(exec_cmd, **popen_kwargs)
        timer = threading.Timer(330, _safe_kill, args=(proc,))
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(program.encode("utf-8"))
            proc.stdin.close()

            for line in proc.stdout:
                if not line.startswith(b"COLABCHANNEL "):
                    continue
                parts = line.rstrip(b"\r\n").split(b" ", 2)
                if len(parts) != 3:
                    continue
                _, kind, encoded = parts
                value = base64.b64decode(encoded)
                if kind == b"status":
                    upstream_status = int(value)
                elif kind == b"unavailable":
                    unavailable_msg = value.decode("utf-8", errors="replace")
                elif kind == b"body":
                    self._send_bytes(upstream_status, value)
                    wrote = True
                elif kind == b"event":
                    if not wrote:
                        self.send_response(upstream_status)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache, no-transform")
                        self._end_headers_checked()
                        wrote = True
                    self._send_event(value)
            proc.wait()
        finally:
            timer.cancel()
            _safe_kill(proc)
            proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()

        return wrote, upstream_status, unavailable_msg


class GatewayService:
    """Lifecycle wrapper around the concurrent multi-GPU OpenAI HTTP gateway."""

    def __init__(
        self,
        config: AppConfig,
        db: PanelDatabase,
        vault: CredentialVault,
        runtime: RuntimeManager,
        *,
        tunnel_hub: WorkerTunnelHub | None = None,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        queue_timeout_seconds: float | None = None,
        max_queue_size: int | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.vault = vault
        self.runtime = runtime
        self.tunnel_hub = tunnel_hub
        self._popen_factory = popen_factory
        self.dispatcher = WorkerPoolDispatcher(
            runtime,
            tunnel_hub=tunnel_hub,
            queue_timeout_seconds=(
                config.gateway_queue_timeout if queue_timeout_seconds is None else queue_timeout_seconds
            ),
            max_queue_size=(config.gateway_max_queue if max_queue_size is None else max_queue_size),
        )
        runtime.set_dispatcher(self.dispatcher)
        self._lock = threading.Lock()
        self._server: _GatewayHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._started_at: int | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._server is not None

    @property
    def bound_port(self) -> int | None:
        with self._lock:
            if self._server is None:
                return None
            return int(self._server.server_address[1])

    def start(self) -> None:
        with self._lock:
            if self._server is not None:
                return
            # Ensure channel key exists before accepting requests; reads stay live for runtime rotation.
            self.vault.get_or_create_channel_key()
            server = _GatewayHTTPServer(
                (self.config.gateway_host, self.config.gateway_port),
                self.config,
                self.db,
                self.vault,
                self.runtime,
                self.dispatcher,
                tunnel_hub=self.tunnel_hub,
                popen_factory=self._popen_factory,
            )
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="colab-openai-gateway",
                daemon=True,
            )
            thread.start()
            self._server = server
            self._thread = thread
            self._started_at = int(time.time())

    def drain(self, timeout_seconds: float = 30.0) -> int:
        """Wait for active in-flight gateway requests to finish before hot-reload."""
        return self.dispatcher.wait_for_drain(timeout_seconds=timeout_seconds)

    def stop(self) -> None:
        with self._lock:
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None
            self._started_at = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5)

    def pool_stats(self) -> dict[str, Any]:
        return self.dispatcher.snapshot_stats(self.db)

    def status(self, *, pool: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            running = self._server is not None
            port = int(self._server.server_address[1]) if self._server else self.config.gateway_port
            started_at = self._started_at
        if pool is None:
            pool = self.pool_stats()
        return {
            "running": running,
            "local_url": f"http://{self.config.gateway_host}:{port}",
            "port": port,
            "model": self.runtime.model_store.get_profile().alias,
            "routing_mode": pool["routing_mode"],
            "active_account_id": self.db.get_channel_account(),
            "started_at": started_at,
            "pool": pool,
        }
