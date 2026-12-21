"""FastAPI application for the multi-account, multi-GPU concurrent Colab Web Control Panel."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import http.client
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, gateway_ui, operations, v2v_proxy, workflows
from .bin_cache import MAX_ARTIFACT_BYTES, BinaryCacheManager
from .cluster import ClusterOrchestrator
from .colab_api import ColabAPIClient
from .config import ALLOWED_GPUS, AppConfig
from .db import LeaseConflict, PanelDatabase
from .gateway import GatewayService, gateway_body_limit
from .insights import Insights
from .live import PanelEvents, public_state
from .model_config import ModelConfigStore
from .notify import BarkNotifier
from .oauth import OAuthFlowError, OAuthManager
from .runtime import RuntimeManager
from .storage import CredentialVault
from .tunnel import TunnelManager
from .worker_tunnel import WorkerTunnelHub

STATIC_DIR = Path(__file__).parent / "static"
SESSION_COOKIE_NAME = "colab_panel_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
LOGIN_WINDOW_SECONDS = 300
LOGIN_MAX_FAILURES = 10
LOGIN_MAX_TRACKED_IPS = 4096
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
logger = logging.getLogger(__name__)

CALLBACK_HELPER_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Google 授权回调 · Colab 控制面板</title>
  <style>
    body {
      margin: 0; padding: 32px 16px; background: #f3f6f8; color: #162a31;
      font-family: "Microsoft YaHei UI", "Segoe UI", system-ui, sans-serif;
      display: flex; justify-content: center;
    }
    .card {
      max-width: 640px; width: 100%; background: #fff; border-radius: 14px;
      padding: 28px; box-shadow: 0 10px 30px rgba(15, 39, 46, 0.08);
      border: 1px solid #d9e4e8;
    }
    h1 { margin: 0 0 10px; font-size: 20px; color: #0b6e61; }
    p { margin: 0 0 14px; line-height: 1.6; color: #3d5259; font-size: 14px; }
    .url-box {
      width: 100%; box-sizing: border-box; min-height: 84px; padding: 12px;
      border: 1px solid #c6d6dc; border-radius: 8px; background: #f8fbfc;
      font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: #162a31;
      resize: none;
    }
    .actions { display: flex; gap: 10px; margin-top: 14px; align-items: center; }
    button {
      background: #0b6e61; color: #fff; border: 0; border-radius: 8px;
      padding: 10px 16px; font-size: 14px; font-weight: 600; cursor: pointer;
    }
    button:hover { background: #09594f; }
    .hint { font-size: 13px; color: #0b6e61; font-weight: 500; }
    .warn { color: #b42318; }
  </style>
</head>
<body>
  <div class="card">
    <h1 id="title">Google 授权回调已到达</h1>
    <p id="desc">
      本页面不会自动消费授权码。请复制下方或浏览器地址栏中的<strong>完整网址</strong>，
      然后切回 Colab Web 控制面板的「添加账号」弹窗粘贴并提交。
    </p>
    <textarea id="fullUrl" class="url-box" readonly></textarea>
    <div class="actions">
      <button id="copyBtn" type="button">复制本页完整网址</button>
      <span id="status" class="hint"></span>
    </div>
  </div>
  <script>
    const url = window.location.href;
    const box = document.getElementById("fullUrl");
    const status = document.getElementById("status");
    const params = new URLSearchParams(window.location.search);
    box.value = url;
    if (params.get("error")) {
      document.getElementById("title").textContent = "Google 授权未完成";
      document.getElementById("title").classList.add("warn");
      document.getElementById("desc").textContent =
        "Google 返回了取消或错误参数（" + params.get("error") + "）。你也可以复制本页网址粘贴回面板查看详细提示，或直接关闭此页重新生成链接。";
    }
    document.getElementById("copyBtn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(url);
        status.textContent = "已复制到剪贴板，请切回控制面板粘贴提交。";
      } catch {
        box.select();
        document.execCommand("copy");
        status.textContent = "已选中并尝试复制，请切回控制面板粘贴提交。";
      }
    });
  </script>
</body>
</html>
"""


class AuthLoginRequest(BaseModel):
    access_key: str = Field(..., min_length=1)


class OAuthCompleteRequest(BaseModel):
    callback_url: str = Field(..., min_length=1)
    expected_state: str | None = None


class LaunchWorkerRequest(BaseModel):
    gpu: str = Field(default="A100")
    idle_minutes: int | None = Field(default=None, ge=1, le=1440)
    keep_alive: bool | None = None
    high_mem: bool = False
    max_concurrency: int | None = Field(default=None, ge=1, le=32)
    in_pool: bool = True
    model_preset: str | None = Field(default=None, max_length=64)


class HuntWorkerRequest(LaunchWorkerRequest):
    interval_seconds: int = Field(default=30, ge=10, le=600)
    max_attempts: int = Field(default=0, ge=0, le=10000)


class UpdateNotifyRequest(BaseModel):
    bark_url: str = Field(default="")
    group: str | None = None


class UpdateAliasRequest(BaseModel):
    alias: str = Field(default="", max_length=40)


class UpdateProxyRequest(BaseModel):
    proxy_url: str = Field(default="", max_length=300)


class UpdateClusterRequest(BaseModel):
    enabled: bool | None = None
    target_replicas: int | None = Field(default=None, ge=1, le=16)
    gpu_priority: list[str] | None = None
    max_per_account: int | None = Field(default=None, ge=1, le=5)
    max_concurrency: int | None = Field(default=None, ge=1, le=32)
    idle_minutes: int | None = Field(default=None, ge=1, le=1440)
    keep_alive: bool | None = None
    high_mem: bool | None = None
    interval_seconds: int | None = Field(default=None, ge=10, le=600)
    min_balance_cu: float | None = Field(default=None, ge=0.0, le=10000.0)


class StopClusterRequest(BaseModel):
    cancel_hunts: bool = True
    stop_workers: bool = False


class HotReloadRequest(BaseModel):
    drain_timeout_seconds: float = Field(default=30.0, ge=0.0, le=180.0)


class UpdateModelRequest(BaseModel):
    preset_id: str | None = None
    engine: str | None = None
    alias: str | None = None
    repo: str | None = None
    filename: str | None = None
    revision: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    sha256: str | None = None
    shard2_size_bytes: int | None = Field(default=None, ge=0)
    shard2_sha256: str | None = None
    lora_file: str | None = None
    lora_size_bytes: int | None = Field(default=None, ge=0)
    lora_sha256: str | None = None
    offload_pattern: str | None = None
    reasoning: str | None = None
    reasoning_effort: str | None = None
    laya_models: str | None = None


class UpdateWorkerPolicyRequest(BaseModel):
    idle_minutes: int | None = Field(default=None, ge=1, le=1440)
    keep_alive: bool | None = None
    in_pool: bool | None = None
    max_concurrency: int | None = Field(default=None, ge=1, le=32)


class UpdateAccountPolicyRequest(BaseModel):
    idle_minutes: int | None = Field(default=None, ge=1, le=1440)
    keep_alive: bool | None = None
    preferred_gpu: str | None = None


class SetChannelAccountRequest(BaseModel):
    account_id: str = Field(..., min_length=1)


class SetRoutingModeRequest(BaseModel):
    routing_mode: str = Field(..., pattern="^(pool|single_account)$")
    account_id: str | None = None


class CreateLeaseRequest(BaseModel):
    assignee_name: str = Field(..., min_length=1, max_length=60)
    lease_type: str = Field(default="api", pattern="^(api|ssh)$")
    duration_hours: float = Field(default=4.0, ge=0.0, le=720.0)  # 0 = no fixed expiry
    exclusive: bool = True
    allow_stop: bool = False
    auto_stop_on_expire: bool = True
    ssh_pubkey: str = Field(default="", max_length=2048)


class PanelAuthManager:
    """Access-key verifier with HMAC-signed session cookies and per-IP login rate limiting."""

    def __init__(self, access_key: str, master_key: str = "") -> None:
        self._access_key = access_key.strip()
        seed = f"colab-panel-session:{self._access_key}:{master_key}".encode()
        self._signing_key = hashlib.sha256(seed).digest()
        self._lock = threading.Lock()
        self._failures: OrderedDict[str, deque[float]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return bool(self._access_key)

    def verify_key(self, candidate: str | None) -> bool:
        if not self.enabled:
            return True
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self._access_key.encode("utf-8"))

    def issue_cookie_value(self, now: int | None = None) -> str:
        exp = (int(time.time()) if now is None else now) + SESSION_TTL_SECONDS
        payload = f"{exp}.{secrets.token_hex(12)}".encode("ascii")
        sig = hmac.new(self._signing_key, payload, hashlib.sha256).hexdigest()
        return f"{payload.decode()}.{sig}"

    def verify_cookie_value(self, value: str | None, now: int | None = None) -> bool:
        if not self.enabled:
            return True
        if not value or "." not in value:
            return False
        payload, sig = value.rsplit(".", 1)
        exp_str = payload.split(".", 1)[0]
        if not value.isascii() or not exp_str.isdigit() or len(exp_str) > 12:
            return False
        exp = int(exp_str)
        current = int(time.time()) if now is None else now
        if current > exp:
            return False
        expected_sig = hmac.new(self._signing_key, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected_sig)

    def is_authenticated(self, request: Request) -> bool:
        if not self.enabled:
            return True
        header_key = request.headers.get("X-Panel-Key")
        if header_key and self.verify_key(header_key):
            return True
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer ") and self.verify_key(auth_header[7:].strip()):
            return True
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        return self.verify_cookie_value(cookie_val)

    def _prune_failures_locked(self, now: float) -> None:
        expired_ips: list[str] = []
        for ip, bucket in self._failures.items():
            while bucket and now - bucket[0] > LOGIN_WINDOW_SECONDS:
                bucket.popleft()
            if not bucket:
                expired_ips.append(ip)
        for ip in expired_ips:
            self._failures.pop(ip, None)

    def check_rate_limit(self, client_ip: str) -> bool:
        now = time.monotonic()
        with self._lock:
            bucket = self._failures.get(client_ip)
            if bucket is None:
                return True
            while bucket and now - bucket[0] > LOGIN_WINDOW_SECONDS:
                bucket.popleft()
            if not bucket:
                self._failures.pop(client_ip, None)
                return True
            return len(bucket) < LOGIN_MAX_FAILURES

    def record_failure(self, client_ip: str) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._failures) >= LOGIN_MAX_TRACKED_IPS:
                self._prune_failures_locked(now)
            bucket = self._failures.get(client_ip)
            if bucket is None:
                while len(self._failures) >= LOGIN_MAX_TRACKED_IPS:
                    self._failures.popitem(last=False)
                bucket = deque()
                self._failures[client_ip] = bucket
            else:
                while bucket and now - bucket[0] > LOGIN_WINDOW_SECONDS:
                    bucket.popleft()
                self._failures.move_to_end(client_ip)
            bucket.append(now)

    def clear_failures(self, client_ip: str) -> None:
        with self._lock:
            self._failures.pop(client_ip, None)


class PanelServices:
    """Container holding all service objects for easy testing & clean lifecycle."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        db: PanelDatabase | None = None,
        vault: CredentialVault | None = None,
        oauth: OAuthManager | None = None,
        colab: ColabAPIClient | None = None,
        runtime: RuntimeManager | None = None,
        gateway: GatewayService | None = None,
        tunnel: TunnelManager | None = None,
    ) -> None:
        self.config = config or AppConfig.default()
        self.db = db or PanelDatabase(self.config.db_path)
        self.vault = vault or CredentialVault(self.config.data_root, master_key=self.config.master_key)
        self.oauth = oauth or OAuthManager(self.config, self.db, self.vault)
        self.colab = colab or ColabAPIClient(self.config, self.db, self.vault)
        fallback_secret_fn = getattr(
            self.vault,
            "get_or_create_internal_secret",
            self.vault.get_or_create_channel_key,
        )
        base_signing_secret = (
            self.config.master_key
            or self.config.access_key
            or fallback_secret_fn()
        )
        self.bin_cache = BinaryCacheManager(
            self.config.bin_cache_dir,
            signing_secret=f"bin-cache:{base_signing_secret}",
        )
        self.notifier = BarkNotifier(self.config, self.db)
        self.model_store = ModelConfigStore(self.db, default_alias=self.config.model_alias)
        self.tunnel_hub = WorkerTunnelHub(
            signing_secret=f"worker-tunnel:{base_signing_secret}",
        )
        self.runtime = runtime or RuntimeManager(
            self.config,
            self.db,
            bin_cache=self.bin_cache,
            notifier=self.notifier,
            tunnel_hub=self.tunnel_hub,
            model_store=self.model_store,
        )
        self.gateway = gateway or GatewayService(
            self.config,
            self.db,
            self.vault,
            self.runtime,
            tunnel_hub=self.tunnel_hub,
        )
        self.tunnel = tunnel or TunnelManager(self.config, self.gateway)
        self.cluster = ClusterOrchestrator(self.db, self.vault, self.runtime)
        self.tunnel_hub.set_callbacks(
            on_connect=self.runtime.on_tunnel_connected,
            on_disconnect=self.runtime.on_tunnel_disconnected,
            on_telemetry=self.runtime.record_tunnel_telemetry,
        )
        self.runtime.set_on_worker_offline(lambda _wid: self.cluster.trigger_reconcile())
        self.auth = PanelAuthManager(self.config.access_key, self.config.master_key)
        self.events: PanelEvents | None = None
        self._insights: Insights | None = None
        self.started_at = int(time.time())
        self._reload_lock = threading.Lock()
        self._reload_in_progress = False
        self._reload_callback: Callable[[], None] | None = None

    def set_reload_callback(self, callback: Callable[[], None] | None) -> None:
        self._reload_callback = callback

    @staticmethod
    def validate_code_tree() -> int:
        """In-memory syntax-check all Python modules in colab_panel (read-only mount safe)."""
        pkg_dir = Path(__file__).parent
        checked = 0
        for py_file in sorted(pkg_dir.rglob("*.py")):
            compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec")
            checked += 1
        return checked

    def trigger_hot_reload(self, *, drain_timeout_seconds: float = 30.0) -> dict[str, Any]:
        """Validate new code, drain in-flight requests, checkpoint tasks, and trigger in-place reload."""
        checked = self.validate_code_tree()
        with self._reload_lock:
            if self._reload_in_progress:
                return {
                    "ok": True,
                    "reloading": True,
                    "checked_files": checked,
                    "message": "热更新重载已在进行中。",
                }
            self._reload_in_progress = True

        cb = self._reload_callback

        def _do_reload() -> None:
            exiting = False
            try:
                self.gateway.dispatcher.set_reloading(True)
                if self.gateway.drain(timeout_seconds=drain_timeout_seconds):
                    return  # The in-flight request still owns its node.
                self.cluster.shutdown()
                self.runtime.checkpoint_for_reload()
                if self.events is not None:
                    self.events.shutdown()
                cb()
                exiting = True
            finally:
                if not exiting:
                    self.gateway.dispatcher.set_reloading(False)
                    self.cluster.start()
                    with self._reload_lock:
                        self._reload_in_progress = False

        if cb is not None:
            t = threading.Thread(target=_do_reload, name="colab-hot-reload", daemon=True)
            t.start()
        else:
            # In test / embedded ASGI mode without CLI supervisor, checkpoint synchronously.
            self.gateway.drain(timeout_seconds=min(drain_timeout_seconds, 1.0))
            checkpoint = self.runtime.checkpoint_for_reload()
            with self._reload_lock:
                self._reload_in_progress = False
            return {
                "ok": True,
                "reloading": False,
                "hot_reload_supported": False,
                "checked_files": checked,
                "checkpoint": checkpoint,
                "message": "代码语法校验通过并已完成任务断点保存。",
            }

        return {
            "ok": True,
            "reloading": True,
            "hot_reload_supported": True,
            "checked_files": checked,
            "persistent_tasks": self.runtime.persistent_task_counts(),
            "message": "代码校验通过，正在平滑排空请求并无缝重载（抢卡与运行中 GPU 不会中断）。",
        }

    def system_status(self) -> dict[str, Any]:
        pool = self.gateway.pool_stats()
        return {
            "pid": os.getpid(),
            "started_at": self.started_at,
            "uptime_seconds": max(0, int(time.time()) - self.started_at),
            "reloading": self._reload_in_progress,
            "hot_reload_supported": self._reload_callback is not None,
            "active_in_flight": pool.get("all_in_flight", pool.get("active_in_flight", 0)),
            "persistent_tasks": self.runtime.persistent_task_counts(),
        }

    def startup(self) -> None:
        self.runtime.start_background_tasks()
        # Always resume durable hunting/running tasks BEFORE starting cluster reconciler to prevent duplicate hunts.
        self.runtime.resume_persistent_tasks()
        self.cluster.start()
        if self.config.auto_start_gateway:
            self.gateway.start()

    def shutdown(self) -> None:
        if self.events is not None:
            self.events.shutdown()
        if self._insights is not None:
            self._insights.shutdown()
        self.cluster.shutdown()
        self.runtime.checkpoint_for_reload()
        self.runtime.shutdown()
        if hasattr(self.tunnel_hub, "shutdown"):
            self.tunnel_hub.shutdown()
        self.tunnel.close_channel()
        self.db.close()


def _mask_proxy(proxy_url: str) -> str:
    if not proxy_url:
        return ""
    try:
        parsed = urlsplit(proxy_url)
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        if parsed.username or parsed.password:
            return f"{parsed.scheme}://***@{host}{port}"
        return f"{parsed.scheme}://{host}{port}"
    except Exception:
        return "***"


def _mask_key(key: str) -> str:
    if len(key) <= 10:
        return "****"
    return f"{key[:6]}...{key[-4:]}"


def _trusted_proxies() -> frozenset[str]:
    raw = os.environ.get("COLAB_TRUSTED_PROXIES", "").strip()
    if not raw:
        return _LOOPBACK_HOSTS
    extra = {item.strip() for item in raw.split(",") if item.strip()}
    return _LOOPBACK_HOSTS | extra


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else ""
    trusted = _trusted_proxies()
    if peer in trusted:
        raw_xff = request.headers.get("X-Forwarded-For", "")
        if raw_xff:
            hops = [part.strip() for part in raw_xff.split(",") if part.strip()]
            for hop in reversed(hops):
                if hop not in trusted:
                    return hop
            if hops:
                return hops[0]
    return peer or "unknown"


def _is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    peer = request.client.host if request.client else ""
    return peer in _trusted_proxies() and request.headers.get("X-Forwarded-Proto", "").lower() == "https"


@lru_cache(maxsize=64)
def _static_asset_digest(path: Path, _size: int, _mtime_ns: int) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]


async def _bounded_body(request: Request, limit: int) -> bytes:
    """Enforce the same size limit for declared and chunked uploads."""
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid Content-Length.") from exc
    if length < 0:
        raise HTTPException(status_code=400, detail="Invalid Content-Length.")
    if length > limit:
        raise HTTPException(status_code=413, detail=f"Payload exceeds {limit} bytes.")
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(status_code=413, detail=f"Payload exceeds {limit} bytes.")
        if chunk:
            chunks.append(chunk)
    return b"".join(chunks)


def create_app(services: PanelServices | None = None) -> FastAPI:
    svc = services or PanelServices()
    insights = Insights(svc)
    svc._insights = insights

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        svc.startup()
        insights.start()
        try:
            yield
        finally:
            insights.shutdown()
            svc.shutdown()

    app = FastAPI(
        title="Colab Qwen 多账号多 GPU 并发控制面板",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.services = svc

    @app.middleware("http")
    async def security_and_auth_middleware(request: Request, call_next):
        path = request.url.path
        is_api = path.startswith("/api/")
        public_api = (
            path in ("/api/auth/status", "/api/auth/login", "/api/auth/logout")
            or path.startswith("/api/internal/bin-cache/")
            or path.startswith("/api/share/")
        )

        if is_api and not public_api and not svc.auth.is_authenticated(request):
            response = JSONResponse(
                status_code=401,
                content={"detail": "需要有效的面板访问密钥（Access Key）。"},
            )
        else:
            response = await call_next(request)
            if (
                is_api
                and request.method in ("POST", "PUT", "PATCH", "DELETE")
                and path != "/api/accounts/refresh-all"
                and response.status_code < 400
            ):
                insights.invalidate()

        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if is_api:
            response.headers["Cache-Control"] = "no-store"
        elif path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # --- Signed Binary Cache Endpoints for Fast Colab Cold-Start ---

    @app.head("/api/internal/bin-cache/{arch}")
    def head_bin_cache(arch: str, request: Request) -> Response:
        token = request.headers.get("X-Cache-Token") or request.query_params.get("token")
        if not svc.bin_cache.verify_token(token):
            raise HTTPException(status_code=401, detail="Invalid or expired binary cache token.")
        try:
            exists = svc.bin_cache.artifact_path(arch).is_file()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not exists:
            raise HTTPException(status_code=404, detail="Cache miss.")
        return Response(status_code=200)

    @app.get("/api/internal/bin-cache/{arch}")
    def download_bin_cache(arch: str, request: Request) -> FileResponse:
        token = request.headers.get("X-Cache-Token") or request.query_params.get("token")
        if not svc.bin_cache.verify_token(token):
            raise HTTPException(status_code=401, detail="Invalid or expired binary cache token.")
        try:
            hit = svc.bin_cache.get_artifact(arch)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if hit is None:
            raise HTTPException(status_code=404, detail="Cache miss.")
        path, digest = hit
        return FileResponse(
            path,
            media_type="application/gzip",
            headers={"X-Artifact-SHA256": digest, "Cache-Control": "no-store"},
        )

    @app.put("/api/internal/bin-cache/{arch}")
    async def upload_bin_cache(arch: str, request: Request) -> dict[str, Any]:
        token = request.headers.get("X-Cache-Token") or request.query_params.get("token")
        if not svc.bin_cache.verify_token(token):
            raise HTTPException(status_code=401, detail="Invalid or expired binary cache token.")
        body = await _bounded_body(request, MAX_ARTIFACT_BYTES)
        try:
            meta = await asyncio.to_thread(svc.bin_cache.save_artifact, arch, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **meta}

    @app.websocket("/api/internal/worker-tunnel/{worker_id}")
    async def worker_tunnel_endpoint(worker_id: str, websocket: WebSocket) -> None:
        token = websocket.headers.get("x-worker-token") or websocket.query_params.get("token")
        if not svc.tunnel_hub.verify_token(worker_id, token):
            await websocket.close(code=4401)
            return
        await svc.tunnel_hub.handle_websocket(worker_id, websocket)

    @app.get("/preview", response_class=HTMLResponse)
    @app.get("/classic", response_class=HTMLResponse)
    @app.get("/", response_class=HTMLResponse)
    def index_page(request: Request) -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        if request.url.path == "/" and (svc.config.data_root / "console-classic").is_file():
            html = html.replace("<body>", '<body data-classic="true">')
        if (svc.config.data_root / "console-polling").is_file():
            html = html.replace("<body", '<body data-polling="true"', 1)
        for asset_path in STATIC_DIR.iterdir():
            asset = asset_path.name
            if asset_path.suffix in {".js", ".css"} and f"/static/{asset}" in html:
                st = asset_path.stat()
                digest = _static_asset_digest(asset_path, st.st_size, st.st_mtime_ns)
                html = html.replace(f"/static/{asset}", f"/static/{asset}?v={digest}")
        return HTMLResponse(content=html, headers={"Cache-Control": "no-cache"})

    @app.get("/oauth/callback", response_class=HTMLResponse)
    def oauth_callback_helper() -> HTMLResponse:
        return HTMLResponse(
            content=CALLBACK_HELPER_HTML,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/s/{token}", response_class=HTMLResponse)
    def share_worker_page(token: str) -> HTMLResponse:
        _ = token
        html = (STATIC_DIR / "share.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html, headers={"Cache-Control": "no-cache"})

    # --- Panel Access Key Auth ---

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, bool]:
        return {
            "auth_required": svc.auth.enabled,
            "authenticated": svc.auth.is_authenticated(request),
        }

    @app.post("/api/auth/login")
    def auth_login(payload: AuthLoginRequest, request: Request, response: Response) -> dict[str, bool]:
        if not svc.auth.enabled:
            return {"ok": True, "auth_required": False}
        ip = _client_ip(request)
        if not svc.auth.check_rate_limit(ip):
            raise HTTPException(status_code=429, detail="失败次数过多，请 5 分钟后再试。")
        if not svc.auth.verify_key(payload.access_key):
            svc.auth.record_failure(ip)
            raise HTTPException(status_code=401, detail="访问密钥不正确。")
        svc.auth.clear_failures(ip)
        is_https = _is_https_request(request)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=svc.auth.issue_cookie_value(),
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )
        return {"ok": True, "auth_required": True}

    @app.post("/api/auth/logout")
    def auth_logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    def _serialize_workers(
        account_id: str | None = None, *, log_workers: set[str] | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        pool = svc.gateway.pool_stats()
        per_worker = pool.get("per_worker", {})
        workers = svc.runtime.list_workers(account_id=account_id, log_workers=log_workers)
        active_leases_by_worker: dict[str, list[dict[str, Any]]] = {}
        for item in svc.db.list_leases(active_only=True):
            active_leases_by_worker.setdefault(item.worker_id, []).append(
                {
                    "id": item.id,
                    "lease_type": item.lease_type,
                    "exclusive": item.exclusive,
                    "assignee_name": item.assignee_name,
                    "api_key_prefix": item.api_key_prefix,
                    "ssh_port": item.ssh_port,
                    "expires_at": item.expires_at,
                    "served_requests": item.served_requests,
                }
            )
        for w in workers:
            metrics = per_worker.get(w["id"], {})
            w["in_flight"] = int(metrics.get("in_flight", 0))
            w["served_requests"] = int(metrics.get("served", 0))
            w["failed_requests"] = int(metrics.get("failed", 0))
            w["avg_latency_ms"] = metrics.get("avg_latency_ms")
            w["transport"] = metrics.get("transport", "colab_exec")
            w["tunnel_rtt_ms"] = metrics.get("tunnel_rtt_ms")
            w["active_leases"] = active_leases_by_worker.get(w["id"], [])
        workflows.enrich(svc, workers)
        return workers, pool

    def _serialize_accounts(all_workers: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        channel_account = svc.db.get_channel_account()
        if all_workers is None:
            all_workers = svc.runtime.list_workers(log_workers=set())
        latest_samples = svc.db.latest_samples_by_account()
        ready_by_acc: dict[str, int] = {}
        active_by_acc: dict[str, int] = {}
        hunting_by_acc: dict[str, int] = {}
        for w in all_workers:
            aid = w["account_id"]
            if w["phase"] == "ready":
                ready_by_acc[aid] = ready_by_acc.get(aid, 0) + 1
            if w["phase"] == "hunting":
                hunting_by_acc[aid] = hunting_by_acc.get(aid, 0) + 1
            if w["phase"] in ("allocating", "preparing", "loading", "ready"):
                active_by_acc[aid] = active_by_acc.get(aid, 0) + 1

        items: list[dict[str, Any]] = []
        for acc in svc.db.list_accounts():
            sample = latest_samples.get(acc.id)
            items.append(
                {
                    "id": acc.id,
                    "label": acc.label,
                    "alias": acc.alias,
                    "display_name": acc.display_name,
                    "subject": acc.subject,
                    "has_grant": svc.vault.has_grant(acc.id),
                    "idle_minutes": acc.idle_minutes,
                    "keep_alive": acc.keep_alive,
                    "preferred_gpu": acc.preferred_gpu,
                    "has_proxy": bool(acc.proxy_url),
                    "proxy_masked": _mask_proxy(acc.proxy_url),
                    "is_channel_account": acc.id == channel_account,
                    "ready_workers": ready_by_acc.get(acc.id, 0),
                    "active_workers": active_by_acc.get(acc.id, 0),
                    "hunting_workers": hunting_by_acc.get(acc.id, 0),
                    "last_balance": round(sample.balance, 2) if sample else None,
                    "last_rate": round(sample.rate, 2) if sample else None,
                    "last_count": sample.count if sample else None,
                    "last_sampled_at": sample.at if sample else None,
                }
            )
        return items

    def _accounts_summary(accounts: list[dict[str, Any]]) -> dict[str, Any]:
        total_balance = sum(float(a["last_balance"]) for a in accounts if a.get("last_balance") is not None)
        total_rate = sum(float(a["last_rate"]) for a in accounts if a.get("last_rate") is not None)
        total_instances = sum(int(a["last_count"]) for a in accounts if a.get("last_count") is not None)
        return {
            "total_accounts": len(accounts),
            "total_balance_cu": round(total_balance, 2),
            "total_rate_hourly": round(total_rate, 2),
            "total_active_instances": total_instances,
        }

    def _serialize_channel(*, pool: dict[str, Any] | None = None, include_key: bool = True) -> dict[str, Any]:
        tunnel_status = svc.tunnel.status(pool=pool)
        active_id = svc.db.get_channel_account()
        active_acc = svc.db.get_account(active_id)

        state = tunnel_status["state"]
        provider = tunnel_status.get("provider")
        public_url = tunnel_status.get("public_url")
        direct_mode = False

        # In Linux/Docker server mode with auto-started gateway + advertised internal/domain URL:
        if state == "closed" and svc.gateway.is_running and svc.config.gateway_advertised_url:
            state = "direct"
            provider = "direct"
            public_url = svc.config.gateway_advertised_url
            direct_mode = True

        aliases = svc.runtime.get_available_model_aliases()
        default_alias = svc.model_store.get_profile().alias
        if default_alias and default_alias not in aliases:
            aliases.insert(0, default_alias)
        result = {
            **tunnel_status,
            "state": state,
            "provider": provider,
            "public_url": public_url,
            "direct_mode": direct_mode,
            "model_alias": default_alias,
            "models": aliases,
            "models_csv": ",".join(aliases),
            "new_api_url": svc.config.new_api_url,
            "routing_mode": svc.db.get_routing_mode(),
            "active_account_id": active_id,
            "active_account_label": active_acc.label if active_acc else active_id,
        }
        if include_key:
            result["key_masked"] = _mask_key(svc.vault.get_or_create_channel_key())
        return result

    @app.get("/api/system/status")
    def system_status() -> dict[str, Any]:
        return svc.system_status()

    @app.post("/api/system/hot-reload")
    def trigger_hot_reload(payload: HotReloadRequest | None = None) -> dict[str, Any]:
        req = payload or HotReloadRequest()
        try:
            return svc.trigger_hot_reload(drain_timeout_seconds=req.drain_timeout_seconds)
        except SyntaxError as exc:
            raise HTTPException(status_code=400, detail=f"代码语法校验失败，已中止热更新：{exc}") from exc

    @app.get("/api/model")
    def get_model_config() -> dict[str, Any]:
        return svc.model_store.serialize()

    @app.put("/api/model")
    def update_model_config(payload: UpdateModelRequest) -> dict[str, Any]:
        try:
            svc.model_store.save_profile(payload.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            return {
                "ok": True,
                "model": svc.model_store.serialize(),
                "channel": _serialize_channel(),
                "message": "已保存默认模型配置，下次开卡生效。",
            }

    @app.get("/api/state")
    def get_state(log_workers: str | None = None) -> dict[str, Any]:
        with svc.db.panel_reads():
            model = svc.model_store.serialize()
            return {
                **_panel_state(log_workers=set(log_workers.split(",")) if log_workers is not None else None),
                "model": model,
                "notify": svc.notifier.status(),
                "allowed_gpus": list(ALLOWED_GPUS),
                "model_alias": model["active"]["alias"],
                "new_api_url": svc.config.new_api_url,
                "auth_required": svc.auth.enabled,
            }

    @app.get("/api/workers")
    def list_workers(account_id: str | None = None, log_workers: str | None = None) -> dict[str, Any]:
        # Omission keeps the full log response for existing clients.
        requested = set(log_workers.split(",")) if log_workers is not None else None
        with svc.db.panel_reads():
            return _panel_state(account_id, requested)

    def _panel_state(
        account_id: str | None = None,
        log_workers: set[str] | None = None,
        *,
        include_key: bool = True,
    ) -> dict[str, Any]:
        workers, pool = _serialize_workers(log_workers=log_workers)
        accounts = _serialize_accounts(workers)
        state = {
            "workers": workers,
            "pool": pool,
            "cluster": svc.cluster.status(workers=workers),
            "channel": _serialize_channel(pool=pool, include_key=include_key),
            "accounts": accounts,
            "summary": _accounts_summary(accounts),
        }

        state["model_availability"] = gateway_ui.model_availability(svc, state)
        if account_id is not None:
            state["workers"] = [w for w in workers if w["account_id"] == account_id]
        return state

    def _live_state():
        with svc.db.panel_reads():
            return public_state(_panel_state(log_workers=set(), include_key=False))

    events = PanelEvents(_live_state)
    svc.events = events
    app.state.events = events

    @app.get("/api/events")
    async def panel_events(request: Request) -> StreamingResponse:
        return events.response(request, svc)

    @app.post("/api/accounts/refresh-all")
    def refresh_all_accounts() -> dict[str, Any]:
        return insights.coalesce(_refresh_all)

    def _refresh_all() -> dict[str, Any]:
        """Concurrently refresh Google Colab snapshots for all authorized accounts."""
        all_accounts = svc.db.list_accounts()
        snapshots: dict[str, dict[str, Any]] = {}

        def _fetch_one(acc_id: str) -> tuple[str, dict[str, Any]]:
            try:
                snap = svc.colab.fetch_snapshot(acc_id)
            except Exception:
                snap = {"ok": False, "account_id": acc_id, "stale": True, "error": "采样失败，请检查账号连接"}
            acc_obj = svc.db.get_account(acc_id)
            return acc_id, {
                **snap,
                "policy": {
                    "idle_minutes": acc_obj.idle_minutes if acc_obj else 10,
                    "keep_alive": acc_obj.keep_alive if acc_obj else False,
                    "preferred_gpu": acc_obj.preferred_gpu if acc_obj else "A100",
                },
            }

        if all_accounts:
            max_w = min(8, len(all_accounts))
            with ThreadPoolExecutor(max_workers=max_w) as ex:
                for aid, snap_data in ex.map(lambda a: _fetch_one(a.id), all_accounts):
                    snapshots[aid] = snap_data

        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            accounts = _serialize_accounts(workers)
            return {
                "ok": True,
                "accounts": accounts,
                "summary": _accounts_summary(accounts),
                "snapshots": snapshots,
                "workers": workers,
                "pool": pool,
            }

    @app.put("/api/accounts/{account_id}/alias")
    def set_account_alias(account_id: str, payload: UpdateAliasRequest) -> dict[str, Any]:
        try:
            updated = svc.db.set_account_alias(account_id, payload.alias)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        with svc.db.panel_reads():
            accounts = _serialize_accounts()
            return {
                "ok": True,
                "account": {"id": updated.id, "label": updated.label, "alias": updated.alias, "display_name": updated.display_name},
                "accounts": accounts,
                "summary": _accounts_summary(accounts),
            }

    @app.put("/api/accounts/{account_id}/proxy")
    def set_account_proxy(account_id: str, payload: UpdateProxyRequest) -> dict[str, Any]:
        try:
            updated = svc.db.set_account_proxy(account_id, payload.proxy_url)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            accounts = _serialize_accounts()
            return {
                "ok": True,
                "account": {
                    "id": updated.id,
                    "has_proxy": bool(updated.proxy_url),
                    "proxy_masked": _mask_proxy(updated.proxy_url),
                },
                "accounts": accounts,
                "summary": _accounts_summary(accounts),
            }

    # --- Cluster Target Orchestrator Endpoints ---

    @app.get("/api/cluster")
    def get_cluster() -> dict[str, Any]:
        return svc.cluster.status()

    @app.put("/api/cluster")
    def update_cluster(payload: UpdateClusterRequest) -> dict[str, Any]:
        try:
            cluster = svc.cluster.update_config(payload.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            accounts = _serialize_accounts(workers)
            return {
                "ok": True,
                "cluster": cluster,
                "workers": workers,
                "pool": pool,
                "accounts": accounts,
                "summary": _accounts_summary(accounts),
            }

    @app.post("/api/cluster/stop")
    def stop_cluster(payload: StopClusterRequest | None = None) -> dict[str, Any]:
        req = payload or StopClusterRequest()
        cluster = svc.cluster.stop_cluster(
            cancel_hunts=req.cancel_hunts, stop_workers=req.stop_workers,
            stop_worker=lambda wid: operations.request_stop(svc, wid),
        )
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            accounts = _serialize_accounts(workers)
            return {
                "ok": True,
                "cluster": cluster,
                "workers": workers,
                "pool": pool,
                "accounts": accounts,
                "summary": _accounts_summary(accounts),
            }

    operations.install(app, svc, _panel_state)
    workflows.install(app, svc)
    gateway_ui.install(app, svc)
    insights.install(app, refresh_all_accounts)

    @app.post("/api/oauth/start")
    def oauth_start() -> dict[str, Any]:
        try:
            return svc.oauth.start_authorization()
        except OAuthFlowError as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code, "message": exc.message}) from exc

    @app.post("/api/oauth/complete")
    def oauth_complete(payload: OAuthCompleteRequest) -> dict[str, Any]:
        try:
            result = svc.oauth.complete_authorization(
                payload.callback_url,
                expected_state=payload.expected_state,
            )
        except OAuthFlowError as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code, "message": exc.message}) from exc
        with svc.db.panel_reads():
            return {
                "account": {
                    "id": result.account.id,
                    "label": result.account.label,
                    "idle_minutes": result.account.idle_minutes,
                    "keep_alive": result.account.keep_alive,
                    "preferred_gpu": result.account.preferred_gpu,
                },
                "is_duplicate": result.is_duplicate,
                "message": result.message,
                "accounts": _serialize_accounts(),
            }

    @app.delete("/api/accounts/{account_id}")
    def delete_account(account_id: str) -> dict[str, Any]:
        try:
            if svc.db.get_account(account_id) is None:
                raise KeyError("账号不存在。")
            acct_workers = svc.runtime.list_workers(account_id=account_id, log_workers=set())
            acct_wids = {w["id"] for w in acct_workers}
            if acct_wids:
                active_leases = [
                    item for item in svc.db.list_leases(active_only=True) if item.worker_id in acct_wids
                ]
                if active_leases:
                    raise HTTPException(
                        status_code=409,
                        detail="该账号下仍有有效租约，请先收回租约再删除账号。",
                    )
                per_worker = svc.gateway.pool_stats().get("per_worker", {})
                has_grant = svc.vault.has_grant(account_id)
                for w in acct_workers:
                    wid = w["id"]
                    phase = w.get("phase")
                    if int(per_worker.get(wid, {}).get("in_flight", 0)) > 0:
                        raise HTTPException(
                            status_code=409,
                            detail="该账号下仍有在途推理请求，请等待完成并停卡后再删除账号。",
                        )
                    if (
                        w.get("busy")
                        or w.get("hunting")
                        or w.get("paused")
                        or phase in ("hunting", "allocating", "preparing", "loading", "stopping", "reconnecting", "paused")
                    ):
                        raise HTTPException(
                            status_code=409,
                            detail="该账号下仍有运行中或抢卡中的实例，请先停止并释放后再删除账号。",
                        )
                    if phase == "ready" and has_grant:
                        raise HTTPException(
                            status_code=409,
                            detail="该账号下仍有运行中的 GPU 实例，请先停卡释放后再删除账号，避免持续消耗 CU。",
                        )
                for wid in acct_wids:
                    svc.tunnel_hub.close_worker_tunnel(wid)
                    svc.tunnel_hub.close_ssh_forwarder(wid)
                with svc.runtime._lock:
                    for wid in acct_wids:
                        svc.runtime._states.pop(wid, None)
            svc.vault.delete_grant(account_id)
            svc.db.delete_account(account_id)
        except HTTPException:
            raise
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {
                "ok": True,
                "accounts": _serialize_accounts(workers),
                "workers": workers,
                "pool": pool,
                "channel": _serialize_channel(pool=pool),
            }

    @app.get("/api/accounts/{account_id}/snapshot")
    def account_snapshot(account_id: str) -> dict[str, Any]:
        try:
            snap = svc.colab.fetch_snapshot(account_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        with svc.db.panel_reads():
            acc = svc.db.get_account(account_id)
            workers, pool = _serialize_workers(account_id=account_id)
            return {
                **snap,
                "policy": {
                    "idle_minutes": acc.idle_minutes if acc else 10,
                    "keep_alive": acc.keep_alive if acc else False,
                    "preferred_gpu": acc.preferred_gpu if acc else "A100",
                },
                "workers": workers,
                "pool": pool,
            }

    @app.put("/api/accounts/{account_id}/policy")
    def update_account_policy(account_id: str, payload: UpdateAccountPolicyRequest) -> dict[str, Any]:
        if payload.preferred_gpu is not None and payload.preferred_gpu not in ALLOWED_GPUS:
            raise HTTPException(status_code=400, detail=f"不支持的 GPU：{payload.preferred_gpu}")
        try:
            return svc.runtime.update_account_policy(
                account_id,
                idle_minutes=payload.idle_minutes,
                keep_alive=payload.keep_alive,
                preferred_gpu=payload.preferred_gpu,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Multi-GPU Worker Endpoints ---

    @app.post("/api/accounts/{account_id}/workers")
    def launch_worker(account_id: str, payload: LaunchWorkerRequest, request: Request) -> dict[str, Any]:
        workflows.claim_deployment(svc, request)
        try:
            worker = svc.runtime.launch_worker(
                account_id,
                gpu=payload.gpu,
                idle_minutes=payload.idle_minutes,
                keep_alive=payload.keep_alive,
                high_mem=payload.high_mem,
                max_concurrency=payload.max_concurrency,
                in_pool=payload.in_pool,
                model_preset=payload.model_preset,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {
                "worker": worker,
                "workers": workers,
                "pool": pool,
                "channel": _serialize_channel(pool=pool),
                "accounts": _serialize_accounts(workers),
            }

    @app.post("/api/accounts/{account_id}/hunt")
    def hunt_worker(account_id: str, payload: HuntWorkerRequest, request: Request) -> dict[str, Any]:
        workflows.claim_deployment(svc, request)
        try:
            worker = svc.runtime.hunt_worker(
                account_id,
                gpu=payload.gpu,
                interval_seconds=payload.interval_seconds,
                max_attempts=payload.max_attempts,
                idle_minutes=payload.idle_minutes,
                keep_alive=payload.keep_alive,
                high_mem=payload.high_mem,
                max_concurrency=payload.max_concurrency,
                in_pool=payload.in_pool,
                model_preset=payload.model_preset,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {
                "worker": worker,
                "workers": workers,
                "pool": pool,
                "channel": _serialize_channel(pool=pool),
                "accounts": _serialize_accounts(workers),
            }

    @app.post("/api/workers/{worker_id}/cancel-hunt")
    def cancel_hunt(worker_id: str) -> dict[str, Any]:
        try:
            worker = svc.runtime.cancel_hunt(worker_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {"worker": worker, "workers": workers, "pool": pool, "accounts": _serialize_accounts(workers)}

    # --- Bark Push Notification Endpoints ---

    @app.get("/api/notify")
    def get_notify() -> dict[str, Any]:
        return svc.notifier.status()

    @app.put("/api/notify")
    def update_notify(payload: UpdateNotifyRequest) -> dict[str, Any]:
        try:
            return svc.notifier.set_config(payload.bark_url, group=payload.group)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/notify/test")
    def test_notify() -> dict[str, Any]:
        ok, msg = svc.notifier.send(
            "Colab 控制台测试通知",
            "Bark 推送通道正常，抢卡成功及模型就绪后将自动通知。",
        )
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg}

    @app.post("/api/workers/{worker_id}/restart")
    def restart_worker(worker_id: str) -> dict[str, Any]:
        try:
            worker = svc.runtime.restart_worker(worker_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {"worker": worker, "workers": workers, "pool": pool, "accounts": _serialize_accounts(workers)}

    def _notify_bark_async(title: str, body: str) -> None:
        if not svc.notifier.get_base_url():
            return

        def _send() -> None:
            try:
                svc.notifier.send(title, body)
            except Exception:
                pass

        threading.Thread(target=_send, name="bark-notify", daemon=True).start()

    @app.post("/api/workers/{worker_id}/stop")
    def stop_worker(worker_id: str) -> dict[str, Any]:
        rec_before = svc.db.get_worker(worker_id)
        try:
            worker = operations.request_stop(svc, worker_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        gpu_label = (rec_before.actual_gpu or rec_before.requested_gpu) if rec_before else worker_id
        _notify_bark_async("GPU 已请求停卡", f"{gpu_label}（{worker_id}）等待释放确认")
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {"worker": worker, "workers": workers, "pool": pool, "accounts": _serialize_accounts(workers)}

    @app.put("/api/workers/{worker_id}/policy")
    def update_worker_policy(worker_id: str, payload: UpdateWorkerPolicyRequest) -> dict[str, Any]:
        try:
            res = svc.runtime.update_worker_policy(
                worker_id,
                idle_minutes=payload.idle_minutes,
                keep_alive=payload.keep_alive,
                in_pool=payload.in_pool,
                max_concurrency=payload.max_concurrency,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LeaseConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {**res, "workers": workers, "pool": pool}

    @app.post("/api/workers/{worker_id}/monitor")
    def monitor_worker(worker_id: str) -> dict[str, Any]:
        try:
            res = svc.runtime.probe_worker_telemetry(worker_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {**res, "workers": workers, "pool": pool}

    @app.delete("/api/workers/{worker_id}")
    def remove_worker(worker_id: str) -> dict[str, Any]:
        try:
            svc.runtime.remove_worker_record(worker_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {"ok": True, "workers": workers, "pool": pool, "accounts": _serialize_accounts(workers)}

    # --- Channel & Routing Endpoints ---

    @app.get("/api/channel")
    def get_channel() -> dict[str, Any]:
        with svc.db.panel_reads():
            return _serialize_channel()

    @app.post("/api/channel/key/reveal")
    def reveal_channel_key() -> dict[str, Any]:
        return {"key": svc.vault.get_or_create_channel_key()}

    @app.put("/api/channel/account")
    def set_channel_account(payload: SetChannelAccountRequest) -> dict[str, Any]:
        try:
            svc.db.set_channel_account(payload.account_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        with svc.db.panel_reads():
            return {"ok": True, "channel": _serialize_channel(), "accounts": _serialize_accounts()}

    @app.put("/api/channel/routing")
    def set_routing_mode(payload: SetRoutingModeRequest) -> dict[str, Any]:
        try:
            svc.db.set_routing_mode(payload.routing_mode)
            if payload.account_id is not None:
                svc.db.set_channel_account(payload.account_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with svc.db.panel_reads():
            workers, pool = _serialize_workers()
            return {
                "ok": True,
                "channel": _serialize_channel(pool=pool),
                "accounts": _serialize_accounts(workers),
                "workers": workers,
                "pool": pool,
            }

    @app.post("/api/channel/open")
    def open_channel() -> dict[str, Any]:
        try:
            svc.tunnel.open_channel()
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _serialize_channel()

    @app.post("/api/channel/close")
    def close_channel() -> dict[str, Any]:
        svc.tunnel.close_channel()
        return _serialize_channel()

    # --- Exclusive Worker Leases (Single-GPU Sharing for API & SSH Dev-Box) ---

    def _public_host_for_request(request: Request) -> str:
        pub = (svc.config.panel_public_url or "").strip()
        if pub:
            from urllib.parse import urlsplit
            host = urlsplit(pub).hostname
            if host:
                return host
        return request.url.hostname or "127.0.0.1"

    def _serialize_lease(lease: Any) -> dict[str, Any]:
        now_ts = int(time.time())
        active = lease.revoked_at is None and (lease.expires_at is None or lease.expires_at > now_ts)
        return {
            "id": lease.id,
            "worker_id": lease.worker_id,
            "lease_type": lease.lease_type,
            "exclusive": lease.exclusive,
            "assignee_name": lease.assignee_name,
            "api_key_prefix": lease.api_key_prefix,
            "ssh_port": lease.ssh_port,
            "ssh_user": lease.ssh_user,
            "allow_stop": lease.allow_stop,
            "auto_stop_on_expire": lease.auto_stop_on_expire,
            "expires_at": lease.expires_at,
            "revoked_at": lease.revoked_at,
            "served_requests": lease.served_requests,
            "created_at": lease.created_at,
            "active": active,
        }

    @app.get("/api/leases")
    def list_leases(worker_id: str | None = None, active_only: bool = True) -> dict[str, Any]:
        leases = svc.db.list_leases(worker_id=worker_id, active_only=active_only)
        return {"leases": [_serialize_lease(item) for item in leases]}

    @app.post("/api/workers/{worker_id}/lease")
    def create_worker_lease(worker_id: str, payload: CreateLeaseRequest, request: Request) -> dict[str, Any]:
        try:
            with svc.db.lease_lock(worker_id):
                dispatcher = svc.gateway.dispatcher
                guard = payload.exclusive or payload.lease_type == "ssh"
                if guard and not dispatcher.begin_drain(worker_id, allow_busy=False):
                    raise LeaseConflict("实例仍有在途请求或正在排空，请稍后重试")
                try:
                    return _assign_lease(worker_id, payload, request)
                finally:
                    if guard:
                        dispatcher.end_drain(worker_id)
        except LeaseConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _close_ssh_lease(worker_id: str, user: str) -> None:
        svc.tunnel_hub.close_ssh_forwarder(worker_id)
        if svc.tunnel_hub.is_connected(worker_id):
            try:
                svc.tunnel_hub.rpc(worker_id, "ssh_set_cred", {"user": user, "revoke": True}, timeout_seconds=6.0)
            except Exception:
                # The local forwarder is already closed even if the remote kernel disconnected.
                pass

    def _assign_lease(worker_id: str, payload: CreateLeaseRequest, request: Request) -> dict[str, Any]:
        rec = svc.db.get_worker(worker_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"GPU 实例 {worker_id} 不存在。")

        lease_type = payload.lease_type
        if lease_type == "ssh" and rec.engine != "ssh":
            raise HTTPException(status_code=400, detail="SSH 独立开发机租约仅支持引擎为 ssh（ssh-dev 预设）的实例。")
        if lease_type == "api" and rec.engine == "ssh":
            raise HTTPException(status_code=400, detail="ssh-dev 实例请使用 SSH 开发机租约模式。")

        if svc.runtime.get_ready_worker_by_id(worker_id) is None:
            raise LeaseConflict("GPU 实例未就绪，暂时无法分配。")

        lease_id = f"lease_{secrets.token_hex(4)}"
        view_token = secrets.token_urlsafe(18)
        view_token_hash = hashlib.sha256(view_token.encode("utf-8")).hexdigest()
        duration = max(1, int(payload.duration_hours * 3600)) if payload.duration_hours > 0 else None

        raw_api_key = ""
        api_key_hash = ""
        api_key_prefix = ""
        ssh_port = 0
        ssh_password = ""
        ssh_user = "dev"
        pub_host = _public_host_for_request(request)

        if lease_type == "api":
            raw_api_key = "sk-share-" + secrets.token_urlsafe(24)
            api_key_hash = hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()
            api_key_prefix = f"{raw_api_key[:13]}...{raw_api_key[-4:]}"
        else:
            # Never change an existing assignee's credentials. Expired SSH leases must first
            # have their forwarder and credentials cleared by the reaper.
            if any(item.revoked_at is None for item in svc.db.list_leases(worker_id=worker_id)):
                raise LeaseConflict("SSH 实例已有租约，请先撤销或等待到期回收完成。")
            if not svc.tunnel_hub.is_connected(worker_id):
                raise LeaseConflict("SSH 实例的直连隧道尚未连接，请等待连接后重试。")
            try:
                ssh_port = svc.tunnel_hub.open_ssh_forwarder(worker_id)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"分配 SSH 映射端口失败：{exc}") from exc
            ssh_password = "" if payload.ssh_pubkey.strip() else secrets.token_urlsafe(12)
            try:
                result = svc.tunnel_hub.rpc(
                    worker_id,
                    "ssh_set_cred",
                    {"user": ssh_user, "password": ssh_password, "pubkey": payload.ssh_pubkey.strip()},
                    timeout_seconds=10.0,
                )
                if not result.get("ok"):
                    raise RuntimeError("实例未确认 SSH 配置。")
            except Exception as exc:
                _close_ssh_lease(worker_id, ssh_user)
                raise HTTPException(status_code=502, detail="下发 SSH 凭据到 GPU 失败。") from exc

        try:
            lease = svc.db.create_lease(
                lease_id=lease_id,
                worker_id=worker_id,
                lease_type=lease_type,
                exclusive=payload.exclusive,
                assignee_name=payload.assignee_name,
                api_key_hash=api_key_hash,
                api_key_prefix=api_key_prefix,
                view_token_hash=view_token_hash,
                ssh_port=ssh_port,
                ssh_user=ssh_user,
                allow_stop=payload.allow_stop,
                auto_stop_on_expire=payload.auto_stop_on_expire,
                expires_at=int(time.time()) + duration if duration else None,
            )
        except Exception:
            if ssh_port:
                _close_ssh_lease(worker_id, ssh_user)
            raise

        base_origin = (svc.config.panel_public_url or "").rstrip("/") or f"{request.url.scheme}://{request.url.netloc}"
        share_url = f"{base_origin}/s/{view_token}"
        api_base_url = f"{base_origin}/v1"
        ssh_command = f"ssh -p {ssh_port} {ssh_user}@{pub_host}" if lease_type == "ssh" else ""
        exp_desc = f"{payload.duration_hours:g} 小时" if payload.duration_hours > 0 else "长期有效"
        mode = "独占" if lease.exclusive else "共享"
        mode_desc = f"SSH 开发机 (:{ssh_port})" if lease_type == "ssh" else f"API {mode} ({rec.model_alias or 'default'})"
        _notify_bark_async(
            f"GPU {mode}租约已分配",
            f"已将 {rec.actual_gpu or rec.requested_gpu}（{worker_id} · {mode_desc}）分配给「{payload.assignee_name.strip()}」，有效期 {exp_desc}。",
        )
        return {
            "ok": True,
            "lease": _serialize_lease(lease),
            "credentials": {
                "share_url": share_url,
                "api_base_url": api_base_url if lease_type == "api" else "",
                "api_key": raw_api_key,
                "model_alias": rec.model_alias or svc.model_store.get_profile().alias,
                "ssh_command": ssh_command,
                "ssh_password": ssh_password,
                "ssh_port": ssh_port,
                "ssh_user": ssh_user,
            },
        }

    @app.delete("/api/leases/{lease_id}")
    def revoke_worker_lease(lease_id: str, return_to_pool: bool = False, stop_worker: bool = False) -> dict[str, Any]:
        lease = svc.db.get_lease(lease_id)
        if lease is None:
            raise HTTPException(status_code=404, detail=f"租约 {lease_id} 不存在。")
        with svc.db.lease_lock(lease.worker_id):
            revoked = svc.db.revoke_lease(lease_id, return_to_pool=return_to_pool and not stop_worker)
            if revoked is None:
                # Idempotent retries must not affect any newer assignee.
                return {"ok": True, "lease": _serialize_lease(svc.db.get_lease(lease_id) or lease)}
            has_others = bool(svc.db.list_leases(worker_id=lease.worker_id, active_only=True))
            extra_act = ""
            if not has_others and lease.lease_type == "ssh":
                _close_ssh_lease(lease.worker_id, lease.ssh_user)
            if stop_worker and not has_others:
                try:
                    operations.stop_if_idle(svc, lease.worker_id)
                    extra_act = "并已请求停卡"
                except (KeyError, RuntimeError):
                    extra_act = "，但未能停卡，请检查实例"
            elif has_others:
                extra_act = "，其余有效租约继续使用"
            elif return_to_pool and lease.lease_type == "api":
                extra_act = "并已收回公共池"
        _notify_bark_async(
            "GPU 租约已收回",
            f"已收回「{lease.assignee_name}」的 {lease.lease_type.upper()} 租约（{lease.worker_id}）{extra_act}。",
        )
        return {"ok": True, "lease": _serialize_lease(revoked), "message": f"已收回租约{extra_act}。"}

    # --- Public Zero-Leakage Assignee Endpoints (/api/share/{token}) ---

    @app.get("/api/share/{token}")
    def get_shared_worker_status(token: str, request: Request) -> dict[str, Any]:
        thash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        lease = svc.db.find_active_lease_by_view_token_hash(thash)
        if lease is None:
            raise HTTPException(status_code=404, detail="专属链接无效、已过期或已被管理员收回。")
        rec = svc.db.get_worker(lease.worker_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="关联实例不存在。")
        st = svc.runtime.get_worker_status(lease.worker_id)
        pub_host = _public_host_for_request(request)
        base_origin = (svc.config.panel_public_url or "").rstrip("/") or f"{request.url.scheme}://{request.url.netloc}"
        tel = st.get("telemetry") or {}
        # Strict whitelist: NEVER expose account_id, Google email, CU balance, other workers, or raw logs!
        return {
            "assignee_name": lease.assignee_name,
            "lease_type": lease.lease_type,
            "exclusive": lease.exclusive,
            "gpu": st.get("actual_gpu") or rec.requested_gpu,
            "model_alias": rec.model_alias or svc.model_store.get_profile().alias,
            "phase": st.get("phase"),
            "telemetry": {
                "vram_used_mb": tel.get("vram_used_mb"),
                "vram_total_mb": tel.get("vram_total_mb"),
                "gpu_util_pct": tel.get("gpu_util_pct"),
                "temp_c": tel.get("temp_c"),
            },
            "served_requests": lease.served_requests,
            "expires_at": lease.expires_at,
            "allow_stop": lease.allow_stop,
            "api_base_url": f"{base_origin}/v1" if lease.lease_type == "api" else "",
            "api_key_prefix": lease.api_key_prefix,
            "ssh_command": f"ssh -p {lease.ssh_port} {lease.ssh_user}@{pub_host}" if lease.lease_type == "ssh" and lease.ssh_port else "",
        }

    @app.post("/api/share/{token}/stop")
    def stop_shared_worker(token: str) -> dict[str, Any]:
        thash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        lease = svc.db.find_active_lease_by_view_token_hash(thash)
        if lease is None:
            raise HTTPException(status_code=404, detail="专属链接无效、已过期或已被管理员收回。")
        if not lease.allow_stop:
            raise HTTPException(status_code=403, detail="管理员未授予自助停卡权限，请联系管理员。")
        with svc.db.lease_lock(lease.worker_id):
            active = svc.db.list_leases(worker_id=lease.worker_id, active_only=True)
            if not any(item.id == lease.id for item in active):
                raise HTTPException(status_code=404, detail="专属链接已失效。")
            if len(active) > 1:
                raise HTTPException(status_code=409, detail="实例仍有其他成员使用，暂时无法停卡。")
            try:
                operations.stop_if_idle(svc, lease.worker_id)
            except (KeyError, RuntimeError) as exc:
                raise HTTPException(status_code=409, detail="实例当前无法停卡，请稍后重试。") from exc
            svc.db.revoke_lease(lease.id)
            if lease.lease_type == "ssh":
                _close_ssh_lease(lease.worker_id, lease.ssh_user)
        _notify_bark_async(
            "成员自助释放 GPU",
            f"「{lease.assignee_name}」已通过专属页面请求释放实例 {lease.worker_id}。",
        )
        return {"ok": True}

    # --- JoyAI-Video-Edit Authenticated HTTP & WebSocket V2V Reverse Proxy ---
    v2v_proxy.install(app, svc)

    # --- Channel-Key Authenticated /v1/* Pass-Through for Remote Clients (e.g. Local Live Streamer) ---

    @app.api_route("/v1/{subpath:path}", methods=["GET", "POST"])
    async def proxy_gateway_v1(subpath: str, request: Request) -> Response:
        if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in subpath):
            raise HTTPException(status_code=400, detail="Invalid gateway request path.")
        if not svc.gateway.is_running or svc.gateway.bound_port is None:
            await asyncio.to_thread(svc.gateway.start)
        gw_port = svc.gateway.bound_port
        if gw_port is None:
            raise HTTPException(status_code=503, detail="Inference gateway is not running.")

        target_path = "/health" if subpath == "health" else f"/v1/{subpath}"
        if request.url.query:
            target_path = f"{target_path}?{request.url.query}"
        body = await _bounded_body(request, gateway_body_limit(target_path))
        fwd_headers: dict[str, str] = {}
        for hname in ("Authorization", "Content-Type", "X-Avatar-Meta", "X-Session-Key"):
            hval = request.headers.get(hname)
            if hval:
                fwd_headers[hname] = hval

        method = request.method

        def _open_upstream():
            c = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=330)
            try:
                c.request(method, target_path, body=body if body else None, headers=fwd_headers)
                r = c.getresponse()
                return c, r
            except Exception:
                c.close()
                raise

        try:
            conn, resp = await asyncio.to_thread(_open_upstream)
        except Exception as exc:
            logger.warning("Gateway proxy error for %s: %s", target_path.split("?", 1)[0], type(exc).__name__)
            raise HTTPException(status_code=502, detail="Gateway proxy error: upstream unavailable.") from exc

        status_code = resp.status
        out_headers: dict[str, str] = {"Cache-Control": "no-store, no-transform"}
        content_type = resp.getheader("Content-Type") or "application/json"
        for hk, hv in resp.getheaders():
            if hk.lower().startswith("x-"):
                out_headers[hk] = hv

        if content_type.lower().startswith("text/event-stream"):
            out_headers["X-Accel-Buffering"] = "no"

        async def _iter_upstream():
            try:
                while True:
                    # read(n) waits for n bytes or EOF and can swallow the entire SSE stream.
                    chunk = await asyncio.to_thread(resp.read1, 16384)
                    if not chunk:
                        break
                    yield chunk
            finally:
                conn.close()
                await asyncio.to_thread(resp.close)

        return StreamingResponse(
            _iter_upstream(),
            status_code=status_code,
            media_type=content_type,
            headers=out_headers,
        )

    return app
