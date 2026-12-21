"""Google Colab account, balance (CU), eligible GPUs, and active runtime inspection."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials

from .config import ALLOWED_GPUS, COLAB_BASE_URL, GPU_HINTS, AppConfig
from .db import PanelDatabase
from .storage import CredentialVault

MANAGED_SESSION_PREFIXES = ("qwen4-", "laya-", "tts-", "avatar-", "v2v-", "ssh-")
_CRED_URL_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+)@")
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s,'\"]+", re.IGNORECASE)
_HISTORY_FULL_SCAN_MAX_BYTES = 8 * 1024 * 1024
_HISTORY_CACHE_MAX_ENTRIES = 256


def _redact_error(exc: Exception) -> str:
    text = _CRED_URL_RE.sub(r"\1***@", str(exc))
    text = _BEARER_RE.sub(r"\1***", text)
    return text


@dataclass(frozen=True)
class RuntimeInstance:
    ref: str
    accelerator: str
    machine_shape: str
    started_at: int
    is_exact_creation_time: bool
    is_dedicated_session: bool
    session_name: str | None
    endpoint_hint: str

    def to_dict(self, now: int | None = None) -> dict[str, Any]:
        ts = int(time.time()) if now is None else now
        elapsed = max(0, ts - self.started_at)
        return {
            "ref": self.ref,
            "accelerator": self.accelerator,
            "machine_shape": self.machine_shape,
            "started_at": self.started_at,
            "elapsed_seconds": elapsed,
            "time_source": "created" if self.is_exact_creation_time else "observed",
            "time_label": "已运行时长" if self.is_exact_creation_time else "已观测时长",
            "is_dedicated_session": self.is_dedicated_session,
            "session_name": self.session_name,
            "endpoint_hint": self.endpoint_hint,
        }


class ColabAPIClient:
    """Queries Google Colab endpoints directly using per-account DPAPI credentials."""

    def __init__(self, config: AppConfig, db: PanelDatabase, vault: CredentialVault) -> None:
        self.config = config
        self.db = db
        self.vault = vault
        self._refresh_locks_guard = threading.Lock()
        self._refresh_locks: dict[str, threading.Lock] = {}
        self._history_cache_lock = threading.Lock()
        self._history_cache: OrderedDict[Path, tuple[int, int, dict[str, int]]] = OrderedDict()

    def _account_refresh_lock(self, account_id: str) -> threading.Lock:
        with self._refresh_locks_guard:
            lock = self._refresh_locks.get(account_id)
            if lock is None:
                lock = threading.Lock()
                self._refresh_locks[account_id] = lock
            return lock

    def open_session(self, account_id: str) -> AuthorizedSession:
        raw = self.vault.load_grant(account_id)
        if not raw:
            raise ValueError("此账号尚未完成 Google 授权。")
        creds = Credentials.from_authorized_user_info(json.loads(raw.decode("utf-8")))
        acc = self.db.get_account(account_id)
        proxies = {"http": acc.proxy_url, "https": acc.proxy_url} if (acc and acc.proxy_url) else None
        if not creds.valid:
            with self._account_refresh_lock(account_id):
                latest_raw = self.vault.load_grant(account_id)
                if not latest_raw:
                    raise ValueError("此账号尚未完成 Google 授权。")
                creds = Credentials.from_authorized_user_info(json.loads(latest_raw.decode("utf-8")))
                if not creds.valid:
                    if proxies:
                        import requests as _req

                        with _req.Session() as s:
                            s.proxies.update(proxies)
                            creds.refresh(Request(session=s))
                    else:
                        creds.refresh(Request())
                    self.vault.save_grant(account_id, creds.to_json().encode("utf-8"))
        session = AuthorizedSession(creds)
        if proxies:
            session.proxies.update(proxies)
        return session

    @staticmethod
    def _fetch_json(client: AuthorizedSession, path: str) -> dict[str, Any]:
        response = client.get(
            f"{COLAB_BASE_URL}/tun/m/{path}",
            params={"authuser": "0"},
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            timeout=18,
        )
        response.raise_for_status()
        text = response.text
        if text.startswith(")]}'\n"):
            text = text[5:]
        return json.loads(text)

    @staticmethod
    def _fetch_identity(client: AuthorizedSession) -> tuple[str, str]:
        response = client.get("https://www.googleapis.com/oauth2/v3/userinfo", timeout=14)
        response.raise_for_status()
        user = response.json()
        return hashlib.sha256(str(user["sub"]).encode("utf-8")).hexdigest()[:24], str(user["email"])

    def _wsl_account_dir(self, account_id: str) -> Path:
        return self.config.account_cli_dir(account_id)

    def _parse_history_file_cached(self, hist_file: Path) -> dict[str, int]:
        try:
            st = hist_file.stat()
        except OSError:
            return {}
        key_mtime, key_size = st.st_mtime_ns, st.st_size
        with self._history_cache_lock:
            cached = self._history_cache.get(hist_file)
            if cached is not None and cached[0] == key_mtime and cached[1] == key_size:
                self._history_cache.move_to_end(hist_file)
                return cached[2]

        created: dict[str, int] = {}

        def _scan_lines(lines: list[str] | Any) -> None:
            for line in lines:
                if '"event_type": "session_created"' not in line[:240]:
                    continue
                try:
                    event = json.loads(line)
                    endpoint = event.get("endpoint")
                    ts_raw = event.get("timestamp")
                    if endpoint and ts_raw:
                        created[str(endpoint)] = int(datetime.fromisoformat(ts_raw).timestamp())
                except (KeyError, ValueError):
                    continue

        try:
            if key_size <= _HISTORY_FULL_SCAN_MAX_BYTES:
                with hist_file.open(encoding="utf-8", errors="replace") as handle:
                    _scan_lines(handle)
            else:
                # For multi-MB logs, inspect head (session creation) and tail (re-created sessions) only.
                with hist_file.open("rb") as handle:
                    head_raw = handle.read(512 * 1024)
                    handle.seek(max(0, key_size - 256 * 1024))
                    tail_raw = handle.read(256 * 1024)
                _scan_lines(head_raw.decode("utf-8", errors="replace").splitlines())
                _scan_lines(tail_raw.decode("utf-8", errors="replace").splitlines())
        except OSError:
            return {}

        with self._history_cache_lock:
            self._history_cache[hist_file] = (key_mtime, key_size, created)
            self._history_cache.move_to_end(hist_file)
            while len(self._history_cache) > _HISTORY_CACHE_MAX_ENTRIES:
                self._history_cache.popitem(last=False)
        return created

    def read_dedicated_session_info(self, account_id: str) -> tuple[dict[str, int], dict[str, str]]:
        """Read creation timestamps and endpoint->session_name map across all managed sessions."""
        base = self._wsl_account_dir(account_id)
        created_times: dict[str, int] = {}
        endpoint_sessions: dict[str, str] = {}

        # Scan all known managed session names (legacy + multi-GPU worker sessions).
        session_names: set[str] = {self.config.session_name}
        for w in self.db.list_workers(account_id):
            session_names.add(w.session_name)

        def _is_managed(sname: str) -> bool:
            return sname in session_names or sname.startswith(MANAGED_SESSION_PREFIXES)

        # 1. History logs give exact session_created timestamp per endpoint.
        history_dir = base / "history"
        try:
            if history_dir.is_dir():
                for hist_file in history_dir.glob("*.jsonl"):
                    sname = hist_file.stem
                    if not _is_managed(sname):
                        continue
                    for endpoint, ts_val in self._parse_history_file_cached(hist_file).items():
                        created_times[endpoint] = ts_val
                        endpoint_sessions[endpoint] = sname
        except (OSError, KeyError, ValueError):
            pass

        # 2. sessions.json gives currently registered endpoints for managed sessions.
        sessions_file = base / "sessions.json"
        try:
            if sessions_file.exists():
                data = json.loads(sessions_file.read_text(encoding="utf-8"))
                sessions = data.get("sessions", data) if isinstance(data, dict) else {}
                if isinstance(sessions, dict):
                    for sname, entry in sessions.items():
                        if not _is_managed(str(sname)):
                            continue
                        if isinstance(entry, dict) and entry.get("endpoint"):
                            endpoint_sessions[str(entry["endpoint"])] = str(sname)
        except (OSError, ValueError):
            pass

        return created_times, endpoint_sessions

    def fetch_snapshot(self, account_id: str) -> dict[str, Any]:
        """Query Google Colab for live balance, hourly CU burn rate, eligible GPUs, and runtimes."""
        account = self.db.get_account(account_id)
        if account is None:
            raise KeyError(f"账号 {account_id} 不存在。")

        now = int(time.time())
        try:
            with self.open_session(account_id) as client:
                if not account.subject:
                    subject, label = self._fetch_identity(client)
                    self.db.update_account_identity_if_missing(account_id, label, subject)
                    account = self.db.get_account(account_id) or account
                units = self._fetch_json(client, "ccu-info")
                assignments = self._fetch_json(client, "assignments").get("assignments", [])
        except Exception as exc:
            # Return last cached samples along with explicit sampling error & timestamp.
            cached_samples = self.db.recent_samples(account_id, limit=12)
            last_sample = cached_samples[0] if cached_samples else None
            return {
                "ok": False,
                "error": f"采样失败（{type(exc).__name__}）：{_redact_error(exc)}",
                "account_id": account_id,
                "account_label": account.label,
                "sampled_at": last_sample.at if last_sample else None,
                "attempted_at": now,
                "stale": True,
                "balance": last_sample.balance if last_sample else None,
                "rate": last_sample.rate if last_sample else None,
                "assignments_count": last_sample.count if last_sample else None,
                "estimated_hours_remaining": (
                    round(last_sample.balance / last_sample.rate, 2)
                    if last_sample and last_sample.rate > 0
                    else None
                ),
                "budget_2000_hours": (
                    round(2000.0 / last_sample.rate, 2)
                    if last_sample and last_sample.rate > 0
                    else None
                ),
                "eligible_gpus": [],
                "gpu_options": [],
                "instances": [],
                "has_dedicated_instance": False,
                "samples": [
                    {"at": s.at, "balance": s.balance, "rate": s.rate, "count": s.count}
                    for s in cached_samples
                ],
            }

        balance = float(units.get("currentBalance", 0.0))
        rate = float(units.get("consumptionRateHourly", 0.0))
        count = int(units.get("assignmentsCount", len(assignments)))
        eligible_raw = [str(g) for g in units.get("eligibleGpus", [])]

        self.db.record_sample(account_id, balance, rate, count, at=now)

        created_map, endpoint_sessions = (
            self.read_dedicated_session_info(account_id) if assignments else ({}, {})
        )
        live_refs: set[str] = set()
        endpoint_by_ref: dict[str, dict[str, Any]] = {}
        for item in assignments:
            endpoint = str(item.get("endpoint", ""))
            ref = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()[:16]
            live_refs.add(ref)
            endpoint_by_ref[ref] = item

        observed_map = self.db.sync_observed_running(account_id, live_refs, now)

        instances: list[RuntimeInstance] = []
        has_dedicated = False
        for ref, item in endpoint_by_ref.items():
            endpoint = str(item.get("endpoint", ""))
            accel = item.get("accelerator")
            if accel in ("NONE", "", None):
                accel = "CPU" if item.get("variant") in (0, "DEFAULT") else "未报告"
            created_ts = created_map.get(endpoint)
            matched_session = endpoint_sessions.get(endpoint)
            is_dedicated = matched_session is not None or created_ts is not None
            if is_dedicated:
                has_dedicated = True
            instances.append(
                RuntimeInstance(
                    ref=ref,
                    accelerator=str(accel),
                    machine_shape=str(item.get("machineShape") or "—"),
                    started_at=created_ts or observed_map.get(ref, now),
                    is_exact_creation_time=created_ts is not None,
                    is_dedicated_session=is_dedicated,
                    session_name=matched_session,
                    endpoint_hint=endpoint[-12:] if len(endpoint) > 12 else endpoint,
                )
            )

        # Build selectable GPU list ordered cleanly, preserving whatever Google returned.
        ordered_gpus: list[str] = []
        for gpu in ALLOWED_GPUS:
            if gpu in eligible_raw:
                ordered_gpus.append(gpu)
        for gpu in eligible_raw:
            if gpu not in ordered_gpus:
                ordered_gpus.append(gpu)

        gpu_options = [
            {
                "name": gpu,
                "selectable": gpu in ALLOWED_GPUS,
                "vram": GPU_HINTS.get(gpu, {}).get("vram", "未知"),
                "fit": GPU_HINTS.get(gpu, {}).get("fit", "unknown"),
                "note": GPU_HINTS.get(gpu, {}).get("note", "Google 返回的账号可用卡型"),
            }
            for gpu in ordered_gpus
        ]

        samples = self.db.recent_samples(account_id, limit=12)
        return {
            "ok": True,
            "error": None,
            "account_id": account_id,
            "account_label": account.label,
            "sampled_at": now,
            "attempted_at": now,
            "stale": False,
            "balance": round(balance, 4),
            "rate": round(rate, 4),
            "assignments_count": count,
            "estimated_hours_remaining": round(balance / rate, 2) if rate > 0 else None,
            "budget_2000_hours": round(2000.0 / rate, 2) if rate > 0 else None,
            "eligible_gpus": eligible_raw,
            "gpu_options": gpu_options,
            "instances": [inst.to_dict(now=now) for inst in instances],
            "has_dedicated_instance": has_dedicated,
            "samples": [
                {"at": s.at, "balance": s.balance, "rate": s.rate, "count": s.count}
                for s in samples
            ],
        }
