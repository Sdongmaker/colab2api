"""Scoped stop previews, one-shot execution and lease renewals for the panel."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from .db import LeaseConflict

if TYPE_CHECKING:
    from .app import PanelServices

PREVIEW_TTL = 30
MAX_PREVIEWS = 128
STOP_PATH = "/api/workers/stop-all"


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    worker_ids: list[str] | None = Field(default=None, min_length=1, max_length=256)
    drain: bool = False
    drain_timeout_seconds: float = Field(default=10, gt=0, le=30)


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmation_token: str = Field(min_length=1, max_length=128)


class Renewal(BaseModel):
    hours: int = Field(ge=1, le=720)
    expected_expires_at: int = Field(gt=0, le=2**63 - 1)


@dataclass(frozen=True)
class Preview:
    session: bytes
    deadline: float
    selection: Selection
    plan: dict[str, Any]


def _session(request: Request, response: Response | None = None) -> bytes:
    # Header clients need no cookie. Give an unauthenticated local browser its own nonce.
    identity = (
        request.cookies.get("colab_panel_session")
        or request.headers.get("X-Panel-Key")
        or request.headers.get("Authorization")
        or request.cookies.get("panel_stop_session")
    )
    if not identity and response is not None:
        identity = secrets.token_urlsafe(24)
        peer = request.client.host if request.client else ""
        is_https = request.url.scheme == "https" or (
            peer in ("127.0.0.1", "::1", "localhost")
            and request.headers.get("X-Forwarded-Proto", "").lower() == "https"
        )
        response.set_cookie(
            "panel_stop_session",
            identity,
            path=STOP_PATH,
            httponly=True,
            samesite="strict",
            secure=is_https,
        )
    return hashlib.sha256((identity or "").encode()).digest()


def _action(row: dict[str, Any], selection: Selection) -> tuple[str, str]:
    if row["leases"]:
        return "skip", "租约保护中"
    if row["draining"]:
        return "skip", "已有排空任务"
    phase = row["phase"]
    if row["in_flight"]:
        if selection.drain and phase == "ready" and not row["busy"]:
            return "drain", "暂停新请求，排空后停止"
        return "skip", "有请求在途"
    if row["hunting"] or (phase == "paused" and not row["busy"]):
        return "cancel", "取消抢卡"
    if row["busy"] or phase in {"allocating", "preparing", "loading", "stopping", "reconnecting"}:
        return "skip", "正在执行其他操作"
    if phase == "offline" and row["paused"]:
        return "stop", "重试释放实例，抢卡保持暂停"
    if phase in {"ready", "offline"} or (phase == "failed" and selection.worker_ids):
        return "stop", "请求停止并释放实例"
    return "skip", "无需停止" if phase in {"idle", "stopped"} else "状态需核实"


def stop_if_idle(svc: PanelServices, worker_id: str) -> dict[str, Any]:
    """Submit an individual stop after the caller has checked its lease under lease_lock."""
    dispatcher = svc.gateway.dispatcher
    if not dispatcher.begin_drain(worker_id, allow_busy=False):
        raise RuntimeError("此实例有在途请求或正在排空，请稍后重试。")
    try:
        return svc.runtime.stop_worker(worker_id)
    finally:
        dispatcher.end_drain(worker_id)


def request_stop(svc: PanelServices, worker_id: str) -> dict[str, Any]:
    """Keep legacy single-stop clients from interrupting an active lease or inference."""
    with svc.db.lease_lock(worker_id):
        if svc.db.list_leases(worker_id=worker_id, active_only=True):
            raise RuntimeError("此实例仍有有效租约，请先收回租约。")
        return stop_if_idle(svc, worker_id)


def _plan(svc: PanelServices, selection: Selection) -> dict[str, Any]:
    ids = set(selection.worker_ids or ())
    leases = defaultdict(list)
    for item in svc.db.list_leases(active_only=True):
        leases[item.worker_id].append(
            {
                "id": item.id,
                "type": item.lease_type,
                "assignee": item.assignee_name,
                "expires_at": item.expires_at,
                "exclusive": item.exclusive,
            }
        )
    metrics = svc.gateway.pool_stats()["per_worker"]
    rows = []
    for worker in svc.runtime.list_workers(log_workers=set()):
        wid = worker["id"]
        if ids and wid not in ids:
            continue
        row = {
            key: worker[key]
            for key in (
                "id",
                "account_id",
                "account_label",
                "phase",
                "busy",
                "hunting",
                "paused",
                "engine",
                "model_alias",
                "in_pool",
                "created_at",
                "started_at",
                "allocated_at",
                "ready_at",
            )
        }
        row.update(
            gpu=worker["actual_gpu"] or worker["requested_gpu"],
            leases=sorted(leases[wid], key=lambda item: item["id"]),
            in_flight=metrics.get(wid, {}).get("in_flight", 0),
            draining=metrics.get(wid, {}).get("draining", False),
        )
        row["action"], row["reason"] = _action(row, selection)
        rows.append(row)
    rows.sort(key=lambda row: (row["account_label"], row["account_id"], row["id"]))
    cluster = svc.cluster.get_config()
    return {
        "scope": "selected" if ids else "all",
        "items": rows,
        "cluster_enabled": cluster.enabled,
        "target_replicas": cluster.target_replicas,
        "disable_cluster": cluster.enabled and not ids,
        "drain_timeout_seconds": selection.drain_timeout_seconds,
    }


def _changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    old = {item["id"]: item for item in before["items"]}
    new = {item["id"]: item for item in after["items"]}
    changes = []
    if any(before[key] != after[key] for key in ("cluster_enabled", "target_replicas")):
        changes.append("集群补位设置已变更")
    for wid in sorted(old.keys() | new.keys()):
        if wid not in old or wid not in new:
            changes.append(f"{wid} 已新增或移除")
        elif old[wid] != new[wid]:
            if old[wid]["leases"] != new[wid]["leases"]:
                changes.append(f"{wid} 租约已变更")
            elif old[wid]["in_flight"] != new[wid]["in_flight"]:
                changes.append(f"{wid} 在途请求数已变更")
            else:
                changes.append(f"{wid} 实例状态已变更")
    return changes


def _submit(svc: PanelServices, item: dict[str, Any], deadline: float, draining: set[str]) -> tuple[str, str]:
    wid, action = item["id"], item["action"]
    if action == "skip":
        return "skipped", item["reason"]
    dispatcher = svc.gateway.dispatcher
    reserved = wid in draining if action == "drain" else dispatcher.begin_drain(wid, allow_busy=False)
    if not reserved:
        return "skipped", "出现新请求或已有排空任务"
    try:
        if action == "drain":
            if dispatcher.in_flight(wid) > item["in_flight"]:
                return "skipped", "出现新请求，已恢复路由"
            if not dispatcher.wait_worker_idle(wid, max(0.0, deadline - time.monotonic())):
                return "skipped", "排空超时，已恢复路由并保留实例"
        # Never hold instance locks while waiting for requests. Recheck under the
        # same locks used by assignment and worker state transitions.
        with svc.db.lease_lock(wid), svc.runtime._lock:
            if svc.db.list_leases(worker_id=wid, active_only=True):
                return "skipped", "执行期间新增租约"
            current = svc.runtime.get_worker_status(wid)
            if any(
                current[key] != item[key]
                for key in (
                    "account_id",
                    "phase",
                    "hunting",
                    "paused",
                    "busy",
                    "started_at",
                    "allocated_at",
                    "ready_at",
                    "in_pool",
                )
            ):
                return "skipped", "执行期间实例状态改变"
            worker = svc.runtime.cancel_hunt(wid) if action == "cancel" else svc.runtime.stop_worker(wid)
        if worker["phase"] == "stopped":
            return "completed", "已确认停止"
        if item["paused"] and action == "stop" and worker["phase"] == "paused" and not worker["busy"]:
            return "completed", "已确认释放，抢卡保持暂停"
        if worker["phase"] in ("failed", "offline"):
            return "failed", "释放未确认，请检查日志并核对 CU"
        return "requested", "已请求取消，等待确认" if action == "cancel" else "已请求停止，等待释放确认"
    finally:
        if action != "drain":
            dispatcher.end_drain(wid)


def _execute(svc: PanelServices, plan: dict[str, Any]) -> list[dict[str, Any]]:
    # Pause all approved, busy workers together before waiting for the first one.
    # A shared deadline bounds the wait even for a large batch.
    results = []
    deadline = time.monotonic() + plan["drain_timeout_seconds"]
    dispatcher = svc.gateway.dispatcher
    with ExitStack() as cleanup:
        draining = set()
        for item in plan["items"]:
            wid = item["id"]
            if item["action"] == "drain" and dispatcher.begin_drain(wid, allow_busy=True):
                draining.add(wid)
                cleanup.callback(dispatcher.end_drain, wid)
        for item in plan["items"]:
            try:
                status, reason = _submit(svc, item, deadline, draining)
            except KeyError:
                status, reason = "skipped", "实例已移除"
            except Exception:
                status, reason = "failed", "未能确认操作结果，请检查状态与日志"
            results.append({**item, "status": status, "reason": reason})
    return results


def install(app: FastAPI, svc: PanelServices, panel_state: Callable[[], dict[str, Any]]) -> None:
    pending: OrderedDict[str, Preview] = OrderedDict()
    lock = threading.Lock()

    @app.post(f"{STOP_PATH}/preview")
    def preview(request: Request, response: Response, payload: Selection | None = None) -> dict[str, Any]:
        if request.query_params:
            raise HTTPException(422, "请通过 JSON 请求体指定操作范围。")
        selection = payload or Selection()
        plan = _plan(svc, selection)
        if selection.worker_ids and set(selection.worker_ids) != {row["id"] for row in plan["items"]}:
            raise HTTPException(409, "选中实例已变更，请刷新后重新选择。")
        token = secrets.token_urlsafe(24)
        with lock:
            now = time.monotonic()
            while pending and (len(pending) >= MAX_PREVIEWS or next(iter(pending.values())).deadline <= now):
                pending.popitem(last=False)
            pending[token] = Preview(_session(request, response), now + PREVIEW_TTL, selection, plan)
        return {**plan, "confirmation_token": token, "expires_in": PREVIEW_TTL}

    @app.post(STOP_PATH)
    def stop(request: Request, payload: Confirmation | None = None) -> dict[str, Any]:
        if request.query_params:
            raise HTTPException(422, "请通过 JSON 请求体提供确认标识。")
        saved = None
        if payload is not None:
            with lock:
                saved = pending.get(payload.confirmation_token)
                if not saved or saved.session != _session(request):
                    raise HTTPException(409, "确认已失效或不属于本次会话，请重新预览。")
                del pending[payload.confirmation_token]
        elif request.headers.get("content-length", "0") != "0" or "transfer-encoding" in request.headers:
            # Only a genuinely empty request is the legacy call. JSON null must not stop all workers.
            raise HTTPException(409, "请提供有效的确认标识。")

        with svc.cluster._lock:
            current = _plan(svc, saved.selection if saved else Selection())
            if saved:
                if saved.deadline <= time.monotonic():
                    raise HTTPException(409, "确认已过期，请重新预览。")
                if changes := _changes(saved.plan, current):
                    raise HTTPException(409, {"message": "操作范围发生变化，请重新预览。", "changes": changes})
            plan = saved.plan if saved else current
            if plan["disable_cluster"]:
                svc.cluster.stop_cluster(cancel_hunts=False, stop_workers=False)

        results = _execute(svc, plan)
        accepted = [row for row in results if row["status"] in {"requested", "completed"}]
        with svc.db.panel_reads():
            state = panel_state()
        return {
            **state,
            "ok": True,
            "results": results,
            "cancelled_hunts": sum(r["action"] == "cancel" for r in accepted),
            "stopping_workers": sum(r["action"] != "cancel" for r in accepted),
        }

    @app.post("/api/leases/{lease_id}/renew")
    def renew(lease_id: str, payload: Renewal) -> dict[str, Any]:
        lease = svc.db.get_lease(lease_id)
        if lease is None:
            raise HTTPException(404, "租约不存在。")
        try:
            with svc.db.lease_lock(lease.worker_id):
                updated = svc.db.renew_lease(
                    lease_id, expected_expires_at=payload.expected_expires_at, hours=payload.hours
                )
        except LeaseConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "id": updated.id, "expires_at": updated.expires_at}
