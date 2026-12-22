"""Authenticated HTTP & full-duplex WebSocket proxy for JoyAI-Video-Edit streaming V2V workers."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, quote, urlencode

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from .notebook_joyai import parse_joyai_spec

if TYPE_CHECKING:
    from .app import PanelServices
    from .db import WorkerLeaseRecord

logger = logging.getLogger(__name__)
_STUDIO_HTML_PATH = Path(__file__).resolve().parent / "static" / "v2v_studio.html"

_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_SAFE_TARGET_RE = re.compile(r"^[a-zA-Z0-9._-]{1,80}$")
MAX_V2V_HTTP_REQUEST_BYTES = 16 * 1024 * 1024
MAX_V2V_HTTP_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_V2V_WS_MESSAGE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class _V2VAuthResult:
    ok: bool
    mode: str = ""  # "panel" | "channel" | "lease"
    lease: WorkerLeaseRecord | None = None


def _authenticate_v2v(
    svc: PanelServices, *, headers: dict[str, str], cookies: dict[str, str], query_token: str
) -> _V2VAuthResult:
    """Authenticate via Panel Access Key (when enabled), Gateway Channel Key, or active API Lease Key."""
    if svc.auth.enabled:
        cookie_val = cookies.get("colab_panel_session")
        if svc.auth.verify_cookie_value(cookie_val):
            return _V2VAuthResult(ok=True, mode="panel")
        panel_hdr = headers.get("x-panel-key", "").strip()
        if panel_hdr and svc.auth.verify_key(panel_hdr):
            return _V2VAuthResult(ok=True, mode="panel")

    auth_hdr = headers.get("authorization", "").strip()
    bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
    candidate_key = bearer or query_token.strip()
    if not candidate_key:
        return _V2VAuthResult(ok=False)

    if svc.auth.enabled and svc.auth.verify_key(candidate_key):
        return _V2VAuthResult(ok=True, mode="panel")

    channel_key = svc.vault.get_or_create_channel_key().encode("utf-8")
    if hmac.compare_digest(candidate_key.encode("utf-8"), channel_key):
        return _V2VAuthResult(ok=True, mode="channel")

    if candidate_key.startswith("sk-share-"):
        key_hash = hashlib.sha256(candidate_key.encode("utf-8")).hexdigest()
        lease = svc.db.find_active_lease_by_api_key_hash(key_hash)
        if lease is not None and lease.lease_type == "api":
            return _V2VAuthResult(ok=True, mode="lease", lease=lease)

    return _V2VAuthResult(ok=False)


def _check_v2v_auth(svc: PanelServices, *, headers: dict[str, str], cookies: dict[str, str], query_token: str) -> bool:
    """Boolean compatibility wrapper around _authenticate_v2v."""
    return _authenticate_v2v(svc, headers=headers, cookies=cookies, query_token=query_token).ok


def _strip_token_query(raw_query: str) -> str:
    """Remove authentication ?token= parameter before forwarding query strings to upstream JoyAI."""
    if not raw_query:
        return ""
    pairs = [(k, v) for k, v in parse_qsl(raw_query, keep_blank_values=True) if k.lower() != "token"]
    return urlencode(pairs, doseq=True)


def _build_upstream_path(subpath: str, raw_query: str) -> str:
    """Validate and safely percent-encode upstream request path + query (prevents CRLF/request smuggling)."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in subpath):
        raise HTTPException(status_code=400, detail="无效的请求路径。")
    encoded = quote(subpath.lstrip("/"), safe="/:@!$&'()*+,;=-._~")
    upstream_path = "/" + encoded
    clean_qs = _strip_token_query(raw_query)
    if clean_qs:
        upstream_path = f"{upstream_path}?{clean_qs}"
    return upstream_path


def _resolve_v2v_worker(svc: PanelServices, target: str, auth: _V2VAuthResult | None = None) -> str:
    """Resolve 'auto', a JoyAI model alias, or an explicit worker_id to a ready, non-draining connected worker."""
    token = target.strip()
    if not _SAFE_TARGET_RE.fullmatch(token):
        raise HTTPException(status_code=400, detail="无效的 V2V 目标标识。")

    dispatcher = svc.gateway.dispatcher
    if auth is not None and auth.lease is not None:
        lease = auth.lease
        rec = svc.runtime.get_ready_worker_by_id(lease.worker_id)
        if rec is None or rec.engine != "joyai":
            raise HTTPException(status_code=503, detail="您专属分配的 JoyAI V2V 实例当前未就绪。")
        if token not in ("auto", rec.id, rec.model_alias):
            raise HTTPException(status_code=403, detail="无权访问非本租约绑定的 JoyAI V2V 实例。")
        if dispatcher.is_draining(rec.id):
            raise HTTPException(status_code=503, detail=f"实例 {rec.id} 正在排空请求。")
        if not svc.tunnel_hub.is_connected(rec.id):
            raise HTTPException(status_code=503, detail=f"实例 {rec.id} 直连隧道未连接。")
        return rec.id

    if token == "auto" or token.startswith("joyai-"):
        want_alias = None if token == "auto" else token
        candidates = svc.runtime.get_ready_pool_workers(model=want_alias, engine="joyai")
        if not candidates and want_alias:
            candidates = svc.runtime.get_ready_pool_workers(model=None, engine="joyai")
        for rec in candidates:
            if not dispatcher.is_draining(rec.id) and svc.tunnel_hub.is_connected(rec.id):
                return rec.id
        raise HTTPException(status_code=503, detail="暂无就绪的 JoyAI-Video-Edit 实例。")

    rec = svc.db.get_worker(token)
    if rec is None or rec.engine != "joyai":
        raise HTTPException(status_code=404, detail=f"未找到 JoyAI V2V 实例：{token}")
    active_leases = svc.db.list_leases(worker_id=rec.id, active_only=True)
    if any(item.exclusive for item in active_leases):
        raise HTTPException(status_code=403, detail=f"实例 {token} 已分配独占租约，请使用对应租约密钥访问。")
    if auth is not None and auth.mode == "channel" and not rec.in_pool:
        raise HTTPException(status_code=403, detail=f"实例 {token} 未加入公共算力池。")
    if svc.runtime.get_ready_worker_by_id(rec.id) is None:
        raise HTTPException(status_code=503, detail=f"实例 {token} 当前未就绪。")
    if dispatcher.is_draining(rec.id):
        raise HTTPException(status_code=503, detail=f"实例 {token} 正在排空请求。")
    if not svc.tunnel_hub.is_connected(rec.id):
        raise HTTPException(status_code=503, detail=f"实例 {token} 直连隧道未连接。")
    return rec.id


def _auth_and_resolve_sync(
    svc: PanelServices,
    *,
    target: str,
    headers: dict[str, str],
    cookies: dict[str, str],
    query_token: str,
) -> str:
    auth = _authenticate_v2v(svc, headers=headers, cookies=cookies, query_token=query_token)
    if not auth.ok:
        raise HTTPException(status_code=401, detail="需要有效的面板 Access Key、网关渠道 Key 或租约密钥。")
    return _resolve_v2v_worker(svc, target, auth)


def _rewrite_joyai_html(html: str, prefix: str) -> str:
    """Rewrite JoyAI static/index.html WebSocket and root-relative fetch paths to work under /v1/v2v/{target}/."""
    patched = html.replace("${location.host}/ws", f"${{location.host}}{prefix}/ws")
    shim = (
        f'<script>(function(){{const P={prefix!r};const F=window.fetch;'
        'window.fetch=function(u,o){if(typeof u==="string"&&u.startsWith("/")&&!u.startsWith(P+"/")){u=P+u;}return F.call(this,u,o);};'
        "})();</script>"
    )
    if "<head>" in patched:
        patched = patched.replace("<head>", "<head>" + shim, 1)
    else:
        patched = shim + patched
    return patched


async def _bounded_request_body(request: Request, limit: int) -> bytes:
    """Read request body up to limit bytes for both Content-Length and chunked bodies."""
    raw_len = request.headers.get("content-length")
    if raw_len is not None:
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="无效的 Content-Length。") from exc
        if length < 0:
            raise HTTPException(status_code=400, detail="无效的 Content-Length。")
        if length > limit:
            raise HTTPException(status_code=413, detail=f"请求体超过上限（{limit} 字节）。")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"请求体超过上限（{limit} 字节）。")
        if chunk:
            chunks.append(chunk)
    return b"".join(chunks)


async def _read_http_response(
    reader: asyncio.StreamReader,
    *,
    method: str = "GET",
    max_body_bytes: int = MAX_V2V_HTTP_RESPONSE_BYTES,
) -> tuple[int, list[tuple[str, str]], bytes]:
    raw_head = await reader.readuntil(b"\r\n\r\n")
    lines = raw_head.decode("iso-8859-1").split("\r\n")
    status_parts = lines[0].split(" ", 2)
    status_code = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 502
    headers: list[tuple[str, str]] = []
    chunked = False
    content_length: int | None = None
    for ln in lines[1:]:
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        k_s, v_s = k.strip(), v.strip()
        headers.append((k_s, v_s))
        kl = k_s.lower()
        if kl == "transfer-encoding" and "chunked" in v_s.lower():
            chunked = True
        elif kl == "content-length" and v_s.isascii() and v_s.isdigit():
            content_length = int(v_s)

    if method.upper() == "HEAD" or status_code in (204, 304) or 100 <= status_code < 200:
        return status_code, headers, b""

    if chunked:
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line = await reader.readuntil(b"\r\n")
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size == 0:
                while True:
                    trailer = await reader.readuntil(b"\r\n")
                    if trailer == b"\r\n":
                        break
                break
            total += chunk_size
            if total > max_body_bytes:
                raise ValueError(f"上游响应体超过上限（{max_body_bytes} 字节）。")
            chunks.append(await reader.readexactly(chunk_size))
            await reader.readexactly(2)
        body = b"".join(chunks)
    elif content_length is not None:
        if content_length > max_body_bytes:
            raise ValueError(f"上游响应体超过上限（{max_body_bytes} 字节）。")
        body = await reader.readexactly(content_length) if content_length > 0 else b""
    else:
        chunks = []
        total = 0
        while True:
            piece = await reader.read(65536)
            if not piece:
                break
            total += len(piece)
            if total > max_body_bytes:
                raise ValueError(f"上游响应体超过上限（{max_body_bytes} 字节）。")
            chunks.append(piece)
        body = b"".join(chunks)
    return status_code, headers, body


def _xor_mask(data: bytes, mask: bytes) -> bytes:
    """Fast RFC 6455 XOR masking using C-level big-integer bitwise XOR."""
    n = len(data)
    if n == 0:
        return b""
    full = (mask * ((n + 3) // 4))[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(full, "big")).to_bytes(n, "big")


def _encode_ws_client_frame(opcode: int, payload: bytes) -> bytes:
    """Encode an RFC 6455 masked client-to-server WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    header.extend(mask)
    if payload:
        return bytes(header) + _xor_mask(payload, mask)
    return bytes(header)


async def _read_ws_server_frame(
    reader: asyncio.StreamReader,
    *,
    max_message_bytes: int = MAX_V2V_WS_MESSAGE_BYTES,
) -> tuple[int, bytes]:
    """Read one (possibly fragmented) RFC 6455 WebSocket message from an upstream server."""
    fragments: list[bytes] = []
    msg_opcode: int | None = None
    total = 0
    while True:
        b1, b2 = await reader.readexactly(2)
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
        if length > max_message_bytes:
            raise ValueError(f"上游 WebSocket 帧超过上限（{max_message_bytes} 字节）。")
        mask_key = await reader.readexactly(4) if masked else b""
        payload = await reader.readexactly(length) if length else b""
        if masked and payload:
            payload = _xor_mask(payload, mask_key)
        if opcode >= 0x08:
            return opcode, payload
        if msg_opcode is None:
            msg_opcode = opcode
        total += len(payload)
        if total > max_message_bytes:
            raise ValueError(f"上游 WebSocket 消息超过上限（{max_message_bytes} 字节）。")
        fragments.append(payload)
        if fin:
            return msg_opcode, b"".join(fragments)


def install(app: FastAPI, svc: PanelServices) -> None:
    @app.get("/v1/v2v/{target}")
    async def v2v_root_redirect(target: str, request: Request) -> Response:
        if not _SAFE_TARGET_RE.fullmatch(target.strip()):
            raise HTTPException(status_code=400, detail="无效的 V2V 目标标识。")
        auth = await asyncio.to_thread(
            _authenticate_v2v,
            svc,
            headers={k.lower(): v for k, v in request.headers.items()},
            cookies=dict(request.cookies),
            query_token=request.query_params.get("token", ""),
        )
        if not auth.ok:
            raise HTTPException(status_code=401, detail="需要有效的面板 Access Key、网关渠道 Key 或租约密钥。")
        qs = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(url=f"/v1/v2v/{target.strip()}/{qs}", status_code=307)

    @app.websocket("/v1/v2v/{target}/ws")
    async def v2v_ws_proxy(websocket: WebSocket, target: str) -> None:
        try:
            worker_id = await asyncio.to_thread(
                _auth_and_resolve_sync,
                svc,
                target=target,
                headers={k.lower(): v for k, v in websocket.headers.items()},
                cookies=dict(websocket.cookies),
                query_token=websocket.query_params.get("token", ""),
            )
            reader, writer = await svc.tunnel_hub.open_async_tcp_stream(worker_id, target_port=18080, timeout_seconds=12.0)
        except HTTPException as exc:
            code = 4401 if exc.status_code == 401 else (4403 if exc.status_code == 403 else (4404 if exc.status_code == 404 else 1013))
            await websocket.close(code=code, reason=str(exc.detail)[:120])
            return
        except Exception as exc:
            await websocket.close(code=1011, reason=str(exc)[:120])
            return

        # Perform RFC 6455 client upgrade to JoyAI's 127.0.0.1:18080/ws (strip auth ?token= first)
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(hashlib.sha1(ws_key.encode("ascii") + _WS_GUID).digest()).decode("ascii")
        clean_qs = _strip_token_query(websocket.url.query)
        qs = f"?{clean_qs}" if clean_qs else ""
        req_bytes = (
            f"GET /ws{qs} HTTP/1.1\r\n"
            "Host: 127.0.0.1:18080\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        try:
            writer.write(req_bytes)
            await writer.drain()
            raw_resp = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
            resp_lines = raw_resp.decode("iso-8859-1").split("\r\n")
            if "101" not in resp_lines[0]:
                raise ConnectionError(f"上游 WebSocket 握手失败：{resp_lines[0]}")
            resp_hdrs = {
                ln.split(":", 1)[0].strip().lower(): ln.split(":", 1)[1].strip()
                for ln in resp_lines[1:]
                if ":" in ln
            }
            if resp_hdrs.get("sec-websocket-accept") != expected_accept:
                raise ConnectionError("上游 Sec-WebSocket-Accept 校验不通过。")
        except Exception as exc:
            writer.close()
            await websocket.close(code=1011, reason=str(exc)[:120])
            return

        await websocket.accept()
        write_lock = asyncio.Lock()
        started_at = time.monotonic()
        close_code = 1000
        close_reason = ""
        client_frames = 0
        client_bytes = 0
        upstream_frames = 0
        last_upstream_type = ""

        async def _send_upstream(opcode: int, data: bytes) -> None:
            async with write_lock:
                writer.write(_encode_ws_client_frame(opcode, data))
                await writer.drain()

        async def _client_to_upstream() -> None:
            nonlocal close_code, close_reason, client_frames, client_bytes
            try:
                while True:
                    msg = await websocket.receive()
                    mtype = msg.get("type")
                    if mtype == "websocket.disconnect":
                        break
                    if msg.get("text") is not None:
                        raw = msg["text"].encode("utf-8")
                        if len(raw) > MAX_V2V_WS_MESSAGE_BYTES:
                            close_code = 1009
                            close_reason = "Message too large"
                            break
                        await _send_upstream(0x01, raw)
                        client_frames += 1
                        client_bytes += len(raw)
                    elif msg.get("bytes") is not None:
                        raw = msg["bytes"]
                        if len(raw) > MAX_V2V_WS_MESSAGE_BYTES:
                            close_code = 1009
                            close_reason = "Frame too large"
                            break
                        await _send_upstream(0x02, raw)
                        client_frames += 1
                        client_bytes += len(raw)
            except WebSocketDisconnect:
                pass
            except Exception as exc:
                close_code = 1011
                close_reason = f"upstream write failed: {type(exc).__name__}"
                logger.warning("V2V WS client->upstream error (%s): %r", worker_id, exc)
            finally:
                try:
                    await _send_upstream(0x08, b"")
                except Exception:
                    pass

        async def _upstream_to_client() -> None:
            nonlocal close_code, close_reason, upstream_frames, last_upstream_type
            try:
                while True:
                    opcode, payload = await _read_ws_server_frame(reader)
                    if opcode == 0x01:
                        text_msg = payload.decode("utf-8", errors="replace")
                        if text_msg.startswith("{"):
                            try:
                                parsed = json.loads(text_msg)
                                if isinstance(parsed, dict) and isinstance(parsed.get("type"), str):
                                    last_upstream_type = parsed["type"]
                            except Exception:
                                pass
                        await websocket.send_text(text_msg)
                        upstream_frames += 1
                    elif opcode == 0x02:
                        await websocket.send_bytes(payload)
                        upstream_frames += 1
                    elif opcode == 0x09:  # Ping -> Pong
                        await _send_upstream(0x0A, payload)
                    elif opcode == 0x08:  # Close — preserve upstream close code & reason
                        if len(payload) >= 2:
                            up_code = struct.unpack("!H", payload[:2])[0]
                            if up_code == 1000 or 3000 <= up_code <= 4999 or up_code in (1001, 1002, 1003, 1007, 1008, 1009, 1011):
                                close_code = up_code
                            if len(payload) > 2:
                                close_reason = payload[2:].decode("utf-8", errors="replace")[:120]
                        break
            except ValueError as exc:
                close_code = 1009
                close_reason = str(exc)[:120]
                logger.warning("V2V WS upstream frame limit (%s): %s", worker_id, exc)
            except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
                if last_upstream_type == "session_timeout":
                    close_code = 4008
                    close_reason = "会话等待启动超时（10秒内未收到完整启动指令），请刷新页面后重试"
                else:
                    close_code = 1011
                    close_reason = f"upstream tunnel closed: {type(exc).__name__}"
                logger.warning(
                    "V2V WS upstream->client closed (%s): %r (last_upstream=%r client_frames=%d client_bytes=%d elapsed=%.1fs)",
                    worker_id,
                    exc,
                    last_upstream_type,
                    client_frames,
                    client_bytes,
                    time.monotonic() - started_at,
                )
            except WebSocketDisconnect:
                pass

        t1 = asyncio.create_task(_client_to_upstream())
        t2 = asyncio.create_task(_upstream_to_client())
        try:
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None:
                        logger.warning("V2V WS task error (%s): %r", worker_id, exc)
        finally:
            if client_frames == 0 or close_code != 1000:
                logger.warning(
                    "V2V WS closed (%s): elapsed=%.1fs client_frames=%d client_bytes=%d upstream_frames=%d last_upstream=%r code=%d reason=%r",
                    worker_id,
                    time.monotonic() - started_at,
                    client_frames,
                    client_bytes,
                    upstream_frames,
                    last_upstream_type,
                    close_code,
                    close_reason,
                )
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
            try:
                await websocket.close(code=close_code, reason=close_reason or None)
            except Exception:
                pass

    @app.get("/v1/v2v/{target}/studio-meta")
    async def v2v_studio_meta(target: str, request: Request) -> JSONResponse:
        worker_id = await asyncio.to_thread(
            _auth_and_resolve_sync,
            svc,
            target=target,
            headers={k.lower(): v for k, v in request.headers.items()},
            cookies=dict(request.cookies),
            query_token=request.query_params.get("token", ""),
        )
        rec = svc.db.get_worker(worker_id)
        status = svc.runtime.get_worker_status(worker_id)
        tel = status.get("telemetry") or {}
        idle = tel.get("idle_status") if isinstance(tel, dict) else {}
        profile = svc.model_store.profile_from_json(rec.model_profile_json if rec else None)
        width, height, fps, _pe = parse_joyai_spec(profile.laya_models)
        return JSONResponse(
            {
                "worker_id": worker_id,
                "ready": status.get("phase") == "ready",
                "requested_gpu": status.get("requested_gpu"),
                "gpu_name": tel.get("gpu_name") or status.get("actual_gpu") or status.get("requested_gpu"),
                "vram_used_mb": tel.get("vram_used_mb"),
                "vram_total_mb": tel.get("vram_total_mb"),
                "temp_c": tel.get("temp_c"),
                "keep_alive": bool(status.get("keep_alive")),
                "remaining_seconds": idle.get("remaining_seconds") if isinstance(idle, dict) else None,
                "model_alias": status.get("model_alias"),
                "width": width,
                "height": height,
                "fps": fps,
                "studio_version": "2.3",
            }
        )

    @app.api_route("/v1/v2v/{target}/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD"])
    async def v2v_http_proxy(target: str, subpath: str, request: Request) -> Response:
        worker_id = await asyncio.to_thread(
            _auth_and_resolve_sync,
            svc,
            target=target,
            headers={k.lower(): v for k, v in request.headers.items()},
            cookies=dict(request.cookies),
            query_token=request.query_params.get("token", ""),
        )
        prefix = f"/v1/v2v/{target.strip()}"
        is_classic = subpath.strip("/") == "classic" or request.query_params.get("ui") == "classic"
        if request.method == "GET" and subpath in ("", "/") and not is_classic and _STUDIO_HTML_PATH.is_file():
            studio_html = _STUDIO_HTML_PATH.read_text(encoding="utf-8").replace("__V2V_PREFIX__", prefix)
            return HTMLResponse(content=studio_html, headers={"Cache-Control": "no-store"})

        upstream_subpath = "" if subpath.strip("/") == "classic" else subpath
        upstream_path = _build_upstream_path(upstream_subpath, request.url.query)
        body = await _bounded_request_body(request, MAX_V2V_HTTP_REQUEST_BYTES)

        try:
            reader, writer = await svc.tunnel_hub.open_async_tcp_stream(worker_id, target_port=18080, timeout_seconds=12.0)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"连接 JoyAI V2V 实例失败：{exc}") from exc

        try:
            req_lines = [
                f"{request.method} {upstream_path} HTTP/1.1",
                "Host: 127.0.0.1:18080",
                "Connection: close",
            ]
            for hk, hv in request.headers.items():
                if hk.lower() in _HOP_HEADERS or hk.lower() in ("authorization", "cookie", "x-panel-key"):
                    continue
                if any(ch in hk or ch in hv for ch in ("\r", "\n")):
                    raise HTTPException(status_code=400, detail="请求头包含非法字符。")
                req_lines.append(f"{hk}: {hv}")
            if body:
                req_lines.append(f"Content-Length: {len(body)}")
            try:
                head_bytes = ("\r\n".join(req_lines) + "\r\n\r\n").encode("iso-8859-1")
            except UnicodeEncodeError as exc:
                raise HTTPException(status_code=400, detail="请求头包含非 Latin-1 字符。") from exc
            writer.write(head_bytes + body)
            await writer.drain()
            status_code, resp_headers, resp_body = await asyncio.wait_for(
                _read_http_response(reader, method=request.method),
                timeout=60.0,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"JoyAI V2V 上游响应异常：{exc}") from exc
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

        out_headers: dict[str, str] = {"Cache-Control": "no-store"}
        content_type = "application/octet-stream"
        for hk, hv in resp_headers:
            kl = hk.lower()
            if kl in _HOP_HEADERS:
                continue
            if kl == "content-type":
                content_type = hv
                continue
            out_headers[hk] = hv

        if request.method != "HEAD" and upstream_subpath in ("", "/") and "text/html" in content_type.lower():
            rewritten = _rewrite_joyai_html(resp_body.decode("utf-8", errors="replace"), prefix)
            resp_body = rewritten.encode("utf-8")

        return Response(content=resp_body, status_code=status_code, media_type=content_type, headers=out_headers)
