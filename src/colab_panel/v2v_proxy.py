"""Authenticated HTTP & full-duplex WebSocket proxy for JoyAI-Video-Edit streaming V2V workers."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import os
import re
import struct
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse, Response

if TYPE_CHECKING:
    from .app import PanelServices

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


def _check_v2v_auth(svc: PanelServices, *, headers: dict[str, str], cookies: dict[str, str], query_token: str) -> bool:
    """Allow either Panel Access Key (cookie/header) or Channel Bearer Key (Authorization / ?token=)."""
    if not svc.auth.enabled:
        return True
    cookie_val = cookies.get("colab_panel_session")
    if svc.auth.verify_cookie_value(cookie_val):
        return True
    panel_hdr = headers.get("x-panel-key", "").strip()
    if panel_hdr and svc.auth.verify_key(panel_hdr):
        return True
    auth_hdr = headers.get("authorization", "").strip()
    bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
    if bearer and svc.auth.verify_key(bearer):
        return True
    candidate_key = bearer or query_token.strip()
    if candidate_key:
        if svc.auth.verify_key(candidate_key):
            return True
        channel_key = svc.vault.get_or_create_channel_key().encode("utf-8")
        if hmac.compare_digest(candidate_key.encode("utf-8"), channel_key):
            return True
    return False


def _resolve_v2v_worker(svc: PanelServices, target: str) -> str:
    """Resolve 'auto', a JoyAI model alias, or an explicit worker_id to a connected direct-WS worker."""
    token = target.strip()
    if not _SAFE_TARGET_RE.fullmatch(token):
        raise HTTPException(status_code=400, detail="无效的 V2V 目标标识。")
    if token == "auto" or token.startswith("joyai-"):
        want_alias = None if token == "auto" else token
        candidates = svc.runtime.get_ready_pool_workers(model=want_alias, engine="joyai")
        if not candidates and want_alias:
            candidates = svc.runtime.get_ready_pool_workers(model=None, engine="joyai")
        for rec in candidates:
            if svc.tunnel_hub.is_connected(rec.id):
                return rec.id
        raise HTTPException(status_code=503, detail="暂无就绪的 JoyAI-Video-Edit H100 实例。")

    rec = svc.db.get_worker(token)
    if rec is None or rec.engine != "joyai":
        raise HTTPException(status_code=404, detail=f"未找到 JoyAI V2V 实例：{token}")
    if not svc.tunnel_hub.is_connected(rec.id):
        raise HTTPException(status_code=503, detail=f"实例 {token} 直连隧道未连接。")
    return rec.id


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


async def _read_http_response(reader: asyncio.StreamReader) -> tuple[int, list[tuple[str, str]], bytes]:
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
        elif kl == "content-length" and v_s.isdigit():
            content_length = int(v_s)

    if chunked:
        chunks: list[bytes] = []
        while True:
            size_line = await reader.readuntil(b"\r\n")
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size == 0:
                await reader.readuntil(b"\r\n")
                break
            chunks.append(await reader.readexactly(chunk_size))
            await reader.readexactly(2)
        body = b"".join(chunks)
    elif content_length is not None:
        body = await reader.readexactly(content_length) if content_length > 0 else b""
    else:
        body = await reader.read()
    return status_code, headers, body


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
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        return bytes(header) + masked
    return bytes(header)


async def _read_ws_server_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """Read one (possibly fragmented) RFC 6455 WebSocket message from an upstream server."""
    fragments: list[bytes] = []
    msg_opcode: int | None = None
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
        mask_key = await reader.readexactly(4) if masked else b""
        payload = await reader.readexactly(length) if length else b""
        if masked and payload:
            payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        if opcode >= 0x08:
            return opcode, payload
        if msg_opcode is None:
            msg_opcode = opcode
        fragments.append(payload)
        if fin:
            return msg_opcode, b"".join(fragments)


def install(app: FastAPI, svc: PanelServices) -> None:
    @app.get("/v1/v2v/{target}")
    async def v2v_root_redirect(target: str, request: Request) -> Response:
        if not _check_v2v_auth(
            svc,
            headers={k.lower(): v for k, v in request.headers.items()},
            cookies=dict(request.cookies),
            query_token=request.query_params.get("token", ""),
        ):
            raise HTTPException(status_code=401, detail="需要有效的面板 Access Key 或网关渠道 Key。")
        qs = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(url=f"/v1/v2v/{target}/{qs}", status_code=307)

    @app.websocket("/v1/v2v/{target}/ws")
    async def v2v_ws_proxy(websocket: WebSocket, target: str) -> None:
        ok = _check_v2v_auth(
            svc,
            headers={k.lower(): v for k, v in websocket.headers.items()},
            cookies=dict(websocket.cookies),
            query_token=websocket.query_params.get("token", ""),
        )
        if not ok:
            await websocket.close(code=4401, reason="Unauthorized")
            return
        try:
            worker_id = _resolve_v2v_worker(svc, target)
            reader, writer = await svc.tunnel_hub.open_async_tcp_stream(worker_id, target_port=18080, timeout_seconds=12.0)
        except HTTPException as exc:
            await websocket.close(code=4404 if exc.status_code == 404 else 1013, reason=str(exc.detail)[:120])
            return
        except Exception as exc:
            await websocket.close(code=1011, reason=str(exc)[:120])
            return

        # Perform RFC 6455 client upgrade to JoyAI's 127.0.0.1:18080/ws
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(hashlib.sha1(ws_key.encode("ascii") + _WS_GUID).digest()).decode("ascii")
        qs = f"?{websocket.url.query}" if websocket.url.query else ""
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

        async def _send_upstream(opcode: int, data: bytes) -> None:
            async with write_lock:
                writer.write(_encode_ws_client_frame(opcode, data))
                await writer.drain()

        async def _client_to_upstream() -> None:
            try:
                while True:
                    msg = await websocket.receive()
                    mtype = msg.get("type")
                    if mtype == "websocket.disconnect":
                        break
                    if msg.get("text") is not None:
                        await _send_upstream(0x01, msg["text"].encode("utf-8"))
                    elif msg.get("bytes") is not None:
                        await _send_upstream(0x02, msg["bytes"])
            except WebSocketDisconnect:
                pass
            finally:
                try:
                    await _send_upstream(0x08, b"")
                except Exception:
                    pass

        async def _upstream_to_client() -> None:
            try:
                while True:
                    opcode, payload = await _read_ws_server_frame(reader)
                    if opcode == 0x01:
                        await websocket.send_text(payload.decode("utf-8", errors="replace"))
                    elif opcode == 0x02:
                        await websocket.send_bytes(payload)
                    elif opcode == 0x09:  # Ping -> Pong
                        await _send_upstream(0x0A, payload)
                    elif opcode == 0x08:  # Close
                        break
            except (asyncio.IncompleteReadError, ConnectionError, OSError, WebSocketDisconnect):
                pass

        t1 = asyncio.create_task(_client_to_upstream())
        t2 = asyncio.create_task(_upstream_to_client())
        try:
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                task.exception() if not task.cancelled() else None
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
            try:
                await websocket.close()
            except Exception:
                pass

    @app.api_route("/v1/v2v/{target}/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD"])
    async def v2v_http_proxy(target: str, subpath: str, request: Request) -> Response:
        if not _check_v2v_auth(
            svc,
            headers={k.lower(): v for k, v in request.headers.items()},
            cookies=dict(request.cookies),
            query_token=request.query_params.get("token", ""),
        ):
            raise HTTPException(status_code=401, detail="需要有效的面板 Access Key 或网关渠道 Key。")

        worker_id = _resolve_v2v_worker(svc, target)
        body = await request.body()
        upstream_path = "/" + subpath.lstrip("/")
        if request.url.query:
            upstream_path = f"{upstream_path}?{request.url.query}"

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
                req_lines.append(f"{hk}: {hv}")
            if body:
                req_lines.append(f"Content-Length: {len(body)}")
            raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("iso-8859-1") + body
            writer.write(raw_req)
            await writer.drain()
            status_code, resp_headers, resp_body = await asyncio.wait_for(_read_http_response(reader), timeout=60.0)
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

        if subpath in ("", "/") and "text/html" in content_type.lower():
            rewritten = _rewrite_joyai_html(resp_body.decode("utf-8", errors="replace"), f"/v1/v2v/{target}")
            resp_body = rewritten.encode("utf-8")

        return Response(content=resp_body, status_code=status_code, media_type=content_type, headers=out_headers)
