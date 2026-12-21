"""Opt-in CU sampling and a bounded, persisted inbox for administrators."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError


class Preferences(BaseModel):
    interval: int = Field(0, ge=0, le=1440)
    retain_days: int = Field(0, ge=0, le=3650)
    low_balance: float = Field(0, ge=0, le=1e7, allow_inf_nan=False)
    high_rate: float = Field(0, ge=0, le=1e7, allow_inf_nan=False)
    hunt_minutes: int = Field(0, ge=0, le=10080)
    quiet_minutes: int = Field(60, ge=5, le=10080)
    bark: bool = False


def timeline(samples, interval: int) -> dict:
    points = []
    spent = 0.0
    gaps = refills = 0
    for sample in reversed(samples):
        item = asdict(sample)
        prev = points[-1] if points else None
        item["gap"] = bool(prev and item["at"] - prev["at"] > (interval or 30) * 120)
        item["refill"] = bool(prev and item["balance"] > prev["balance"])
        if item["gap"]:
            gaps += 1
        if item["refill"]:
            refills += 1
        elif prev and not item["gap"]:
            spent += prev["balance"] - item["balance"]
        points.append(item)
    return {"points": points, "spent": round(spent, 3), "gaps": gaps, "refills": refills}


class Insights:
    def __init__(self, svc):
        self.svc = svc
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.sampling = threading.Lock()
        self.result = None
        self.synced = 0.0
        self._generation = 0
        self._cached_gen = -1
        self.refresh = None
        self.thread = None

    def preferences(self):
        raw = self.svc.db.get_setting("usage_preferences", "{}")
        try:
            return Preferences.model_validate_json(raw or "{}")
        except (ValueError, ValidationError):
            logging.getLogger(__name__).warning("Invalid usage_preferences JSON; falling back to defaults")
            return Preferences()

    def inbox(self):
        raw = self.svc.db.get_setting("usage_inbox", "[]")
        try:
            parsed = json.loads(raw or "[]")
            return parsed if isinstance(parsed, list) else []
        except (ValueError, TypeError):
            return []

    def invalidate(self) -> None:
        """Invalidate the short-lived refresh coalesce cache after any state mutation."""
        self._generation += 1
        self.synced = 0.0

    def coalesce(self, refresh: Callable) -> dict:
        # A simultaneous browser refresh should not multiply calls to Colab.
        with self.sampling:
            gen = self._generation
            if self.result is None or self._cached_gen != gen or time.monotonic() - self.synced > 3:
                self.result = refresh()
                self._cached_gen = gen
                self.synced = time.monotonic()
            return self.result

    def evaluate(self, now: int, prefs: Preferences):
        db = self.svc.db
        pending = []
        if prefs.low_balance or prefs.high_rate:
            samples = db.latest_samples_by_account()
            for account in db.list_accounts():
                sample = samples.get(account.id)
                if not sample or now - sample.at > (prefs.interval or 30) * 120:
                    continue
                if prefs.low_balance and sample.balance < prefs.low_balance:
                    pending.append((f"low-{account.id}", f"{account.display_name} 余额仅剩 {sample.balance:.2f} CU"))
                if prefs.high_rate and sample.rate >= prefs.high_rate:
                    pending.append((f"rate-{account.id}", f"{account.display_name} 消耗达 {sample.rate:.2f} CU/h"))
        if prefs.hunt_minutes:
            for w in self.svc.runtime.list_workers(log_workers=set()):
                if w["hunting"] and now - (w["started_at"] or now) >= prefs.hunt_minutes * 60:
                    pending.append((f"hunt-{w['id']}", f"{w['requested_gpu']} 抢卡已等待至少 {prefs.hunt_minutes} 分钟"))
        if not pending:
            return
        with self.lock:
            inbox = self.inbox()
            cutoff = now - prefs.quiet_minutes * 60
            seen = {v["key"] for v in inbox if v["at"] > cutoff}
            new = [{"at": now, "key": key, "text": message, "read": False}
                   for key, message in pending if key not in seen]
            if new:
                db.set_setting("usage_inbox", json.dumps((new + inbox)[:100], ensure_ascii=False))
        if new and prefs.bark:
            self.svc.notifier.send("Colab2API · 用量提醒", f"新增 {len(new)} 条提醒，请登录面板查看。")

    def run(self):
        last_refresh = last_cleanup = 0
        while not self.stop.wait(30):
            try:
                prefs = self.preferences()
                now = int(time.time())
                if prefs.interval and now - last_refresh >= prefs.interval * 60:
                    last_refresh = now
                    self.refresh()
                if prefs.retain_days and now - last_cleanup >= 86400:
                    db = self.svc.db
                    with db.transaction() as conn:
                        conn.execute("DELETE FROM samples WHERE at < ?", (now - prefs.retain_days * 86400,))
                    last_cleanup = now
                self.evaluate(now, prefs)
            except Exception:
                logging.getLogger(__name__).exception("Usage sampling failed")

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop.clear()
        self.thread = threading.Thread(target=self.run, name="cu-sampler", daemon=True)
        self.thread.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        self.stop.set()
        thread = self.thread
        self.thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def install(self, app: FastAPI, refresh: Callable):
        self.refresh = refresh

        @app.get("/api/usage")
        def usage(account_id: str = ""):
            prefs = self.preferences()
            samples = self.svc.db.recent_samples(account_id, limit=288) if account_id else []
            return {"preferences": prefs, "inbox": self.inbox(), **timeline(samples, prefs.interval)}

        @app.put("/api/usage")
        def save_usage(payload: Preferences):
            if payload.bark and not self.svc.notifier.status()["configured"]:
                raise HTTPException(400, "请先配置 Bark 推送地址")
            self.svc.db.set_setting("usage_preferences", payload.model_dump_json())
            return payload

        @app.post("/api/usage/read")
        def mark_read():
            with self.lock:
                items = self.inbox()
                for item in items:
                    item["read"] = True
                self.svc.db.set_setting("usage_inbox", json.dumps(items, ensure_ascii=False))
            return {"ok": True}
