"""One bounded, authenticated status feed per panel process."""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import Request
from fastapi.responses import StreamingResponse

WORKER_FIELDS = """
id account_id account_label phase busy hunting hunt_attempt hunt_max_attempts
hunt_interval_seconds requested_gpu actual_gpu engine model_alias high_mem idle_minutes
keep_alive max_concurrency in_pool created_at started_at allocated_at ready_at updated_at
telemetry_at last_kernel_exec_at last_heartbeat_at in_flight served_requests failed_requests
avg_latency_ms transport tunnel_rtt_ms paused next_attempt_at name pinned last_attempt_at failure_category hunt_history
""".split()
ACCOUNT_FIELDS = """
id label alias display_name has_grant idle_minutes keep_alive preferred_gpu has_proxy
is_channel_account ready_workers active_workers hunting_workers last_balance last_rate last_count last_sampled_at
""".split()


def pick(obj, fields):
    return {k: obj[k] for k in fields if k in obj}


def public_state(state: dict) -> dict:
    # Never forward the complete panel response. Logs, tunnel URLs, diagnostics,
    # proxy details, access keys and inference output belong to separate endpoints.
    workers = []
    for w in state["workers"]:
        row = pick(w, WORKER_FIELDS)
        row["telemetry"] = pick(w.get("telemetry") or {}, (
            "vram_used_mb", "vram_total_mb", "gpu_util_pct", "temp_c", "model_ready",
            "power_draw_w", "power_limit_w",
        )) or None
        if row["telemetry"] and isinstance(w["telemetry"].get("idle_status"), dict):
            row["telemetry"]["idle_status"] = pick(w["telemetry"]["idle_status"], ("keep_alive", "remaining_seconds"))
        row["active_leases"] = [
            pick(item, ("id", "lease_type", "exclusive", "assignee_name", "ssh_port", "expires_at", "served_requests"))
            for item in w.get("active_leases", [])
        ]
        workers.append(row)
    return {
        "workers": workers,
        "accounts": [pick(a, ACCOUNT_FIELDS) for a in state["accounts"]],
        "summary": state["summary"],
        "pool": pick(state["pool"], ("ready_workers_count", "direct_workers_count", "total_capacity",
                                     "active_in_flight", "queued_requests", "total_requests", "by_model")),
        "cluster": {k: v for k, v in state["cluster"].items() if isinstance(v, (bool, int, float))},
        "channel": pick(state["channel"], ("state", "models", "models_csv", "routing_mode", "active_account_id",
                                          "model_alias", "active_account_label")),
        "model_availability": state["model_availability"],
    }


def changes(previous: dict, current: dict) -> dict:
    delta = {}
    for key, rows in current.items():
        if previous.get(key) == rows:
            continue
        if key not in ("workers", "accounts"):
            delta[key] = rows
            continue
        before = {row["id"]: row for row in previous.get(key, [])}
        delta[key] = [row for row in rows if before.get(row["id"]) != row]
        delta["removed_" + key] = sorted(before.keys() - {row["id"] for row in rows})
    return delta


class PanelEvents:
    def __init__(self, snapshot: Callable[[], dict], interval: float = 1.0) -> None:
        self.snapshot = snapshot
        self.interval = interval
        self.epoch = secrets.token_hex(8)
        self.seq = 0
        self.latest = None
        self.listeners: set[asyncio.Queue] = set()
        self.producer: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def frame(self, kind: str, payload: dict) -> str:
        data = json.dumps(dict(epoch=self.epoch, seq=self.seq, kind=kind, data=payload),
                          ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return f"data: {data}\n\n"

    def shutdown(self) -> None:
        """Unblock all active SSE listeners immediately so reload/shutdown does not stall."""
        self._closed = True

        def _close_all() -> None:
            if self.producer is not None and not self.producer.done():
                self.producer.cancel()
            for q in list(self.listeners):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(None)
                except asyncio.QueueFull:
                    pass

        loop = self._loop
        if loop is None:
            return
        try:
            if loop.is_running():
                loop.call_soon_threadsafe(_close_all)
        except RuntimeError:
            pass

    async def run(self) -> None:
        my_task = asyncio.current_task()
        try:
            while self.listeners and not self._closed and self.producer is my_task:
                try:
                    current = await asyncio.to_thread(self.snapshot)
                    if self._closed or self.producer is not my_task:
                        return
                    diff = changes(self.latest or {}, current)
                    if diff or self.latest is None:
                        self.seq += 1
                        full = self.frame("snapshot", current)
                        delta = self.frame("delta", diff) if self.latest is not None else full
                        self.latest = current
                        for queue in list(self.listeners):
                            if queue.full():
                                while not queue.empty():
                                    queue.get_nowait()
                                queue.put_nowait(full)
                            else:
                                queue.put_nowait(delta)
                except asyncio.CancelledError:
                    return
                except Exception:
                    logging.getLogger(__name__).exception("Panel feed unavailable")
                    for queue in list(self.listeners):
                        if queue.full():
                            queue.get_nowait()
                        queue.put_nowait(None)
                    return
                await asyncio.sleep(self.interval)
        except asyncio.CancelledError:
            return

    async def messages(self, valid: Callable[[], bool]) -> AsyncIterator[str]:
        if self._closed:
            return
        self._loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        self.listeners.add(queue)
        if self.latest is not None:
            queue.put_nowait(self.frame("snapshot", self.latest))
        if self.producer is None or self.producer.done() or self.producer.cancelling():
            self.producer = asyncio.create_task(self.run())
        deadline = time.monotonic() + 900
        try:
            while not self._closed and time.monotonic() < deadline:
                try:
                    frame = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    frame = self.frame("heartbeat", {})
                if self._closed or frame is None or not valid():
                    break
                yield frame
        finally:
            self.listeners.discard(queue)
            if not self.listeners:
                if self.producer is not None and not self.producer.done():
                    self.producer.cancel()
                self.latest = None

    def response(self, request: Request, svc: Any) -> StreamingResponse:
        stream = self.messages(lambda: not self._closed and not svc._reload_in_progress and svc.auth.is_authenticated(request))
        return StreamingResponse(stream, media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})
