"""Panel deployment templates, retry information and worker display preferences."""
from __future__ import annotations

import json
import re
import time
from contextlib import closing
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .config import ALLOWED_GPUS
from .db import PanelDatabase
from .model_config import recommended_concurrency_for

if TYPE_CHECKING:
    from .app import PanelServices


class WorkerWorkflows:
    """Keep display preferences and bounded, redacted attempt summaries outside the launch configuration."""

    def __init__(self, db: PanelDatabase) -> None:
        self.db = db
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS worker_details(
                    worker_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    hunt_history TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TRIGGER IF NOT EXISTS clear_worker_details AFTER DELETE ON workers
                BEGIN
                    DELETE FROM worker_details WHERE worker_id = OLD.id;
                END;
                CREATE TABLE IF NOT EXISTS deployment_claims(id TEXT PRIMARY KEY, created_at INTEGER NOT NULL);
            """)

    def history(self) -> dict[str, list[dict[str, Any]]]:
        with self.db._lock, closing(self.db._connect()) as conn:
            return {
                row["worker_id"]: json.loads(row["hunt_history"])
                for row in conn.execute("SELECT worker_id, hunt_history FROM worker_details WHERE hunt_history != '[]'")
            }

    def record(self, worker_id: str, history: list[dict[str, Any]]) -> None:
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute(
                """INSERT INTO worker_details(worker_id, hunt_history) VALUES (?, ?)
                   ON CONFLICT(worker_id) DO UPDATE SET hunt_history = excluded.hunt_history""",
                (worker_id, json.dumps(history)),
            )

    def update(self, worker_id: str, name: str | None, pinned: bool | None) -> None:
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if not conn.execute("SELECT 1 FROM workers WHERE id = ?", (worker_id,)).fetchone():
                raise HTTPException(404, "找不到实例")
            conn.execute("INSERT OR IGNORE INTO worker_details(worker_id) VALUES (?)", (worker_id,))
            conn.execute(
                "UPDATE worker_details SET name=COALESCE(?,name), pinned=COALESCE(?,pinned) WHERE worker_id=?",
                (name.strip() if name is not None else None, pinned, worker_id),
            )


def enrich(svc: PanelServices, workers: list[dict[str, Any]]) -> None:
    if not workers:
        return
    with svc.db._lock, closing(svc.db._connect()) as conn:
        details = {
            row["worker_id"]: (row["name"], bool(row["pinned"]))
            for row in conn.execute("SELECT worker_id, name, pinned FROM worker_details")
        }
    for worker in workers:
        worker["name"], worker["pinned"] = details.get(worker["id"], ("", False))


def claim_deployment(svc: PanelServices, request: Request) -> None:
    """Atomically consume the optional UI submission ID. Retain it across hot reloads."""
    nonce = request.headers.get("X-Deployment-Id")
    if nonce is None:  # Legacy API clients.
        return
    if not re.fullmatch(r"[A-Za-z0-9_-]{12,96}", nonce):
        raise HTTPException(400, "无效的提交标识")
    now = int(time.time())
    with svc.db._lock, closing(svc.db._connect()) as conn, conn:
        conn.execute("DELETE FROM deployment_claims WHERE created_at < ?", (now - 86400,))
        if not conn.execute("INSERT OR IGNORE INTO deployment_claims VALUES (?, ?)", (nonce, now)).rowcount:
            raise HTTPException(409, "这次部署已提交，请刷新检查任务状态")


class WorkerDetails(BaseModel):
    name: str | None = Field(default=None, max_length=60)
    pinned: bool | None = None


class Deployment(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    gpu: str
    model_preset: str = Field(default="default", max_length=80)
    idle_minutes: int = Field(ge=1, le=1440)
    keep_alive: bool = False
    high_mem: bool = False
    in_pool: bool = True
    max_concurrency: int | None = Field(default=None, ge=1, le=32)
    interval_seconds: int = Field(default=30, ge=10, le=600)
    max_attempts: int = Field(default=0, ge=0, le=10000)


class Template(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    config: Deployment


def install(app: FastAPI, svc: PanelServices) -> None:
    @app.patch("/api/workers/{worker_id}/details")
    def edit_worker(worker_id: str, payload: WorkerDetails) -> dict[str, bool]:
        svc.runtime.workflows.update(worker_id, payload.name, payload.pinned)
        return {"ok": True}

    def change_hunt(worker_id: str, *, pause: bool) -> dict[str, Any]:
        try:
            action = svc.runtime.pause_hunt if pause else svc.runtime.resume_hunt
            return {"worker": action(worker_id)}
        except KeyError as exc:
            raise HTTPException(404, "找不到实例") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/workers/{worker_id}/pause-hunt")
    def pause(worker_id: str) -> dict[str, Any]:
        return change_hunt(worker_id, pause=True)

    @app.post("/api/workers/{worker_id}/resume-hunt")
    def resume(worker_id: str) -> dict[str, Any]:
        return change_hunt(worker_id, pause=False)

    def resolve(config: Deployment) -> dict[str, Any]:
        if config.gpu not in ALLOWED_GPUS:
            raise HTTPException(400, "请选择支持的 GPU")
        try:
            profile = svc.model_store.resolve_profile_for_launch(model_preset=config.model_preset, gpu=config.gpu)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {**config.model_dump(), "max_concurrency": config.max_concurrency or recommended_concurrency_for(
            config.gpu, profile.engine
        )}

    @app.get("/api/deployment-templates")
    def catalog() -> dict[str, Any]:
        return {
            "templates": json.loads(svc.db.get_setting("deployment_templates", "[]")),
            "last": json.loads(svc.db.get_setting("last_deployment", "null")),
        }

    @app.put("/api/deployment-templates/last")
    def remember(config: Deployment) -> dict[str, bool]:
        svc.db.set_setting("last_deployment", json.dumps(resolve(config)))
        return {"ok": True}

    @app.put("/api/deployment-templates")
    def save(payload: Template) -> dict[str, Any]:
        name = payload.name.strip()
        if not name:
            raise HTTPException(400, "请输入模板名称")
        item = {"name": name, "config": resolve(payload.config)}
        with svc.db._lock:
            templates = [t for t in catalog()["templates"] if t["name"] != name]
            if len(templates) >= 50:
                raise HTTPException(409, "最多保存 50 个模板")
            svc.db.set_setting("deployment_templates", json.dumps([item, *templates], ensure_ascii=False))
            return catalog()

    @app.delete("/api/deployment-templates")
    def remove(name: str) -> dict[str, Any]:
        with svc.db._lock:
            templates = [t for t in catalog()["templates"] if t["name"] != name]
            svc.db.set_setting("deployment_templates", json.dumps(templates, ensure_ascii=False))
            return catalog()
