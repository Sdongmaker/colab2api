"""Read-only routing snapshots, aggregate inference metrics and session-scoped test calls."""

from __future__ import annotations

import asyncio
import base64
import binascii
import http.client
import json
import re
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from .gateway import route_candidates, tts_sidecar
from .model_config import MODEL_PRESETS

if TYPE_CHECKING:
    from .app import PanelServices


_SERVICES = {"llama_cpp": "chat", "laya": "laya", "tts": "tts", "flashhead": "avatar", "joyai": "v2v"}
_PRESETS = {p["alias"]: p["engine"] for p in MODEL_PRESETS}
_STARTING = {"hunting", "allocating", "preparing", "loading", "reconnecting"}


def model_availability(svc: PanelServices, panel_state: dict[str, Any]) -> list[dict[str, Any]]:
    """Project the unfiltered panel snapshot. Never acquire a slot, read SQL or probe a GPU."""
    channel = panel_state.get("channel") or {}
    pool = panel_state.get("pool") or {}
    workers = panel_state.get("workers") or []
    running = (channel.get("gateway") or {}).get("running")
    if running is None:
        running = svc.gateway.is_running
    single = channel.get("routing_mode", pool.get("routing_mode")) == "single_account"
    default = channel.get("model_alias")
    by_alias: dict[str, list[dict[str, Any]]] = {}
    by_engine: dict[str, list[dict[str, Any]]] = {}
    blocked: dict[str, str] = {}
    for w in workers:
        alias = w.get("model_alias") or default
        by_alias.setdefault(alias, []).append(w)
        if any(lease.get("exclusive", True) for lease in w.get("active_leases", [])):
            blocked[w["id"]] = "已分配独占租约"
        elif not w.get("in_pool"):
            blocked[w["id"]] = "实例未加入公共池"
        elif single and w.get("account_id") != channel.get("active_account_id"):
            blocked[w["id"]] = "实例属于其他账号，当前路由仅限指定账号"
        elif pool.get("per_worker", {}).get(w["id"], {}).get("draining"):
            blocked[w["id"]] = "正在排空请求"
        elif w["phase"] == "ready":
            by_engine.setdefault(w.get("engine") or "llama_cpp", []).append(w)

    def candidates(alias: str | None, engine: str | None) -> list[dict[str, Any]]:
        return [w for w in by_engine.get(engine, []) if not alias or (w.get("model_alias") or default) == alias]

    def connected(alias: str | None, engine: str | None) -> list[dict[str, Any]]:
        matches = candidates(alias, engine)
        if engine in ("tts", "flashhead", "joyai"):
            matches = [w for w in matches if w.get("transport") == "direct_ws"]
        return matches

    def sidecar(w: dict[str, Any]) -> bool:
        return tts_sidecar(w.get("engine"), w.get("actual_gpu") or w.get("requested_gpu"))

    result = []
    for name in dict.fromkeys(channel.get("models") or []):
        history = by_alias.get(name, [])
        engines = {w.get("engine") or "llama_cpp" for w in history}
        # The chat endpoint interprets all registered Laya aliases as classification requests.
        engine = _PRESETS.get(name, next(iter(engines)) if len(engines) == 1 else "llama_cpp")
        if "laya" in engines:
            engine = "laya"
        if engine == "ssh":
            continue
        usable = route_candidates(name, engine, connected, sidecar)
        slots = sum(max(0, w["max_concurrency"] - w.get("in_flight", 0)) for w in usable)
        routed = pool.get("by_model", {}).get(name, 0)
        has_tts = any(sidecar(w) for w in usable)
        notes = []
        if engine == "flashhead" and has_tts:
            notes.append("H100 节点兼容伴随语音服务")
        if engine == "tts" and has_tts:
            notes.append("通过 H100 伴随语音路由，服务未单独探测")
        elif any((w.get("model_alias") or default) != name for w in usable):
            notes.append("同名模型未就绪，网关将回退到同引擎的其他模型")
        if engine == "joyai":
            notes.append("暂不支持在线调试，请通过实例卡片「V2V 控制台」或 /v1/v2v/ 代理访问")
        if panel_state.get("stale") or engine not in _SERVICES:
            status, reason = "unknown", "状态待确认，请刷新"
        elif pool.get("reloading"):
            status, reason = "unroutable", "网关正在重载"
        elif not running:
            status, reason = "unroutable", "本地推理网关未启动"
        elif usable:
            if slots:
                status, reason = "available", f"{len(usable)} 个就绪节点，空闲 {slots} 个槽位"
            else:
                status, reason = "busy", "全部槽位正在使用，可排队"
        elif route_candidates(name, engine, candidates, sidecar):
            status, reason = "unroutable", "该服务需要直连，当前隧道未连接"
        elif any(w["phase"] in _STARTING and w["id"] not in blocked for w in history):
            status, reason = "starting", "实例正在申请、启动或重连"
        elif restricted := [
            blocked[w["id"]] for w in history if w["id"] in blocked and w["phase"] in _STARTING | {"ready"}
        ]:
            status, reason = "unroutable", "；".join(dict.fromkeys(restricted))
        elif any(w["phase"] in ("failed", "offline", "stopping", "paused") for w in history):
            status, reason = "unroutable", "实例已离线、暂停、停止中或启动失败"
        elif routed or any(w["phase"] not in ("stopped", "idle") for w in history):
            status, reason = "unknown", "实例状态待确认"
        else:
            status, reason = "undeployed", "尚无运行中的实例"
        result.append(
            {
                "name": name,
                "engine": engine,
                "service": _SERVICES.get(engine, "unknown"),
                "status": status,
                "reason": " · ".join([reason, *notes]),
                "ready": len(usable),
                "free_slots": slots,
                "routed": routed,
                "notes": notes,
                "supports_tts": engine == "flashhead" and has_tts,
                "can_test": status in ("available", "busy") and engine != "joyai",
            }
        )
    return result


def _playground_payload(raw: bytes, svc: PanelServices) -> tuple[str, bytes]:
    """Translate explicit test operations only, without accepting URLs, headers or keys."""
    try:
        request = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise HTTPException(400, "请求体必须是合法的 JSON 对象。") from exc

    if not isinstance(request, dict):
        raise HTTPException(400, "请求体必须是合法的 JSON 对象。")
    if set(request) != {"operation", "model", "body"}:
        raise HTTPException(400, "请求仅允许包含 operation、model 和 body 字段。")

    operation = request["operation"]
    alias = request["model"]
    body = request["body"]
    if not isinstance(operation, str) or not isinstance(alias, str) or not alias.strip() or not isinstance(body, dict):
        raise HTTPException(400, "operation 与 model 须为非空字符串，body 须为 JSON 对象。")

    if operation == "chat":
        path = "/v1/chat/completions"
        allowed = {"llama_cpp", "laya"}
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise HTTPException(400, "聊天调试需要非空的 messages 消息列表。")
        payload: dict[str, Any] = {"messages": messages, "stream": bool(body.get("stream")), "max_tokens": 512}
    elif operation == "laya":
        path = "/v1/systemone"
        allowed = {"laya"}
        if not isinstance(body.get("state"), dict) or not isinstance(body.get("questions"), dict):
            raise HTTPException(400, "Laya 原生请求必须包含对象类型的 state 和 questions 字段。")
        payload = {"state": body["state"], "questions": body["questions"]}
    elif operation == "tts":
        path = "/v1/audio/speech"
        allowed = {"tts"}
        text = body.get("input")
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(400, "语音合成需要输入非空文本。")
        stripped_len = len(text.strip())
        if stripped_len > 1000:
            raise HTTPException(400, f"语音合成文本不能超过 1000 字符（当前 {stripped_len} 字符）。")
        payload = {"input": text, "response_format": "wav", "sample_rate": 24000}
    elif operation in ("prepare", "render"):
        path = f"/v1/avatar/{operation}"
        allowed = {"flashhead"}
        avatar_id = body.get("avatar_id")
        if not isinstance(avatar_id, str) or not re.fullmatch(r"preview-[a-f0-9]{24}", avatar_id):
            raise HTTPException(400, "avatar_id 格式无效，应为 preview- 加 24 位十六进制字符。")
        field = "image_b64" if operation == "prepare" else "audio_b64"
        encoded = body.get(field)
        if not isinstance(encoded, str) or not encoded:
            raise HTTPException(400, f"缺少 {field} 媒体数据。")
        try:
            media = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise HTTPException(400, f"{field} 不是有效的 Base64 编码。") from exc
        if operation == "prepare" and not media.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise HTTPException(400, "头像图片仅支持 PNG 或 JPEG 格式。")
        if operation == "render" and (media[:4] != b"RIFF" or media[8:12] != b"WAVE"):
            raise HTTPException(400, "驱动音频仅支持标准 WAV（RIFF/WAVE）格式。")
        payload = {"avatar_id": avatar_id, field: encoded}
    else:
        raise HTTPException(400, f"不支持的调试操作：{operation}。")

    # Do not auto-start a worker or the gateway, even if the browser snapshot is stale.
    with svc.db.panel_reads():
        names = svc.runtime.get_available_model_aliases()
        kinds = {w.engine for w in svc.db.list_workers() if w.model_alias == alias}
        engine = _PRESETS.get(alias, next(iter(kinds)) if len(kinds) == 1 else "llama_cpp")
        if "laya" in kinds:
            engine = "laya"
        if engine == "ssh":
            raise HTTPException(409, "SSH 开发机不提供推理接口，请通过 SSH 连接使用。")
        if engine == "joyai":
            raise HTTPException(409, "V2V 实时换装不支持在线调试，请通过实例「V2V 控制台」或 /v1/v2v/ 代理访问。")
        if engine not in allowed:
            raise HTTPException(409, f"模型「{alias}」（{engine}）不支持 {operation} 调用方式，请切换匹配的调试模式。")
        if alias not in names and alias != "voxcpm2":
            raise HTTPException(409, f"模型「{alias}」当前未在网关登记，请刷新后检查路由。")
        if not svc.gateway.dispatcher._ready_workers(alias, engine, None):
            raise HTTPException(409, f"模型「{alias}」当前没有可路由的就绪公共池节点，请检查实例状态、直连隧道或独占租约。")
    payload["model"] = alias
    return path, json.dumps(payload).encode("utf-8")


def _open_test_call(
    svc: PanelServices, port: int, raw: bytes
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    path, data = _playground_payload(raw, svc)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=330)
    try:
        key = svc.vault.get_or_create_channel_key()
        conn.request("POST", path, data, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        return conn, conn.getresponse()
    except (OSError, http.client.HTTPException) as exc:
        conn.close()
        raise HTTPException(502, "调试网关不可达，请检查服务状态。") from exc


def install(app: FastAPI, svc: PanelServices) -> None:
    """Both endpoints are protected by the panel's /api/ authentication middleware."""
    from .app import _bounded_body

    @app.get("/api/quality")
    def quality(minutes: int = Query(default=60, ge=1, le=1440)) -> dict[str, Any]:
        return svc.gateway.dispatcher.quality.snapshot(minutes)

    @app.post("/api/playground")
    async def playground(request: Request) -> StreamingResponse:
        if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            raise HTTPException(403, "在线调试仅接受同源请求。")
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            raise HTTPException(415, "请使用 JSON 提交调试请求。")
        port = svc.gateway.bound_port
        if port is None:
            raise HTTPException(503, "本地推理网关未启动。")
        raw = await _bounded_body(request, 6_000_000)
        conn, response = await asyncio.to_thread(_open_test_call, svc, port, raw)
        content_type = (response.getheader("Content-Type") or "").partition(";")[0].lower()
        if content_type not in ("application/json", "text/event-stream", "audio/wav", "video/mp4"):
            content_type = "application/octet-stream"

        async def stream():
            try:
                while chunk := await asyncio.to_thread(response.read1, 16384):
                    yield chunk
            finally:
                conn.close()
                await asyncio.to_thread(response.close)

        return StreamingResponse(
            stream(),
            media_type=content_type,
            status_code=response.status,
            headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
        )
