"""Reverse WebSocket tunnel hub for zero-subprocess, true-parallel Colab GPU inference."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import queue
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket

TUNNEL_TOKEN_TTL_SECONDS = 24 * 3600  # 24h to survive long keep-alive sessions & reconnects
TUNNEL_PING_INTERVAL_SECONDS = 20.0
TUNNEL_STALE_TIMEOUT_SECONDS = 55.0


@dataclass
class _TunnelConn:
    worker_id: str
    websocket: WebSocket
    loop: asyncio.AbstractEventLoop
    connected_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    rtt_ms: float | None = None
    gpu_name: str | None = None
    parallel: int = 1
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending: dict[str, queue.Queue[dict[str, Any]]] = field(default_factory=dict)
    pending_lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False

    async def send_json_locked(self, payload: dict[str, Any]) -> None:
        async with self.send_lock:
            await self.websocket.send_text(json.dumps(payload, ensure_ascii=False))

    async def send_bytes_locked(self, payload: bytes) -> None:
        async with self.send_lock:
            await self.websocket.send_bytes(payload)

    def register_pending(self, req_id: str) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue()
        with self.pending_lock:
            self.pending[req_id] = q
        return q

    def unregister_pending(self, req_id: str) -> None:
        with self.pending_lock:
            self.pending.pop(req_id, None)

    def deliver(self, req_id: str, msg: dict[str, Any]) -> None:
        with self.pending_lock:
            q = self.pending.get(req_id)
        if q is not None:
            q.put_nowait(msg)

    def notify_all_disconnected(self) -> None:
        with self.pending_lock:
            self.closed = True
            queues = list(self.pending.values())
            self.pending.clear()
        for q in queues:
            q.put_nowait({"type": "disconnect"})


class WorkerTunnelHub:
    """Manages authenticated reverse WebSocket connections from Colab GPU workers."""

    def __init__(
        self,
        signing_secret: str,
        *,
        on_connect: Callable[[str, str | None], None] | None = None,
        on_disconnect: Callable[[str], None] | None = None,
        on_telemetry: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        seed = f"colab-worker-tunnel:{signing_secret}".encode()
        self._key = hashlib.sha256(seed).digest()
        self._lock = threading.RLock()
        self._conns: dict[str, _TunnelConn] = {}
        self._on_connect = on_connect
        self._on_disconnect = on_disconnect
        self._on_telemetry = on_telemetry

    def set_callbacks(
        self,
        *,
        on_connect: Callable[[str, str | None], None] | None = None,
        on_disconnect: Callable[[str], None] | None = None,
        on_telemetry: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._on_connect = on_connect
        self._on_disconnect = on_disconnect
        self._on_telemetry = on_telemetry

    def issue_token(
        self,
        worker_id: str,
        *,
        ttl_seconds: int = TUNNEL_TOKEN_TTL_SECONDS,
        now: int | None = None,
    ) -> str:
        exp = (int(time.time()) if now is None else now) + ttl_seconds
        payload = f"worker-tunnel:{worker_id}:{exp}".encode()
        sig = hmac.new(self._key, payload, hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def verify_token(self, worker_id: str, token: str | None, *, now: int | None = None) -> bool:
        if not worker_id or not token or "." not in token:
            return False
        exp_str, sig = token.split(".", 1)
        if not exp_str.isdigit():
            return False
        current = int(time.time()) if now is None else now
        if current > int(exp_str):
            return False
        expected = hmac.new(
            self._key,
            f"worker-tunnel:{worker_id}:{exp_str}".encode(),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(sig, expected)

    def is_connected(self, worker_id: str) -> bool:
        with self._lock:
            conn = self._conns.get(worker_id)
            return conn is not None and not conn.closed

    def connected_worker_ids(self) -> set[str]:
        with self._lock:
            return {wid for wid, c in self._conns.items() if not c.closed}

    def connection_info(self, worker_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._conns.get(worker_id)
            if conn is None or conn.closed:
                return None
            return {
                "connected": True,
                "rtt_ms": round(conn.rtt_ms, 1) if conn.rtt_ms is not None else None,
                "connected_seconds": round(max(0.0, time.monotonic() - conn.connected_at), 1),
                "parallel": conn.parallel,
            }

    def close_worker_tunnel(self, worker_id: str) -> None:
        with self._lock:
            conn = self._conns.pop(worker_id, None)
        if conn is not None:
            conn.notify_all_disconnected()
            try:
                asyncio.run_coroutine_threadsafe(conn.websocket.close(code=1000), conn.loop)
            except Exception:
                pass

    async def handle_websocket(self, worker_id: str, websocket: WebSocket) -> None:
        """Accepts and services an authenticated Colab worker WebSocket until disconnect."""
        await websocket.accept()
        loop = asyncio.get_running_loop()
        conn = _TunnelConn(worker_id=worker_id, websocket=websocket, loop=loop)

        with self._lock:
            old = self._conns.get(worker_id)
            self._conns[worker_id] = conn
        if old is not None and old is not conn:
            old.notify_all_disconnected()
            try:
                await old.websocket.close(code=1000)
            except Exception:
                pass

        ping_task = asyncio.create_task(self._ping_loop(conn))
        try:
            while True:
                ws_ev = await websocket.receive()
                if ws_ev.get("type") == "websocket.disconnect":
                    break
                conn.last_seen = time.monotonic()
                bin_payload = ws_ev.get("bytes")
                if isinstance(bin_payload, (bytes, bytearray)) and len(bin_payload) >= 17:
                    # Binary tunnel frame: [16-byte ASCII req_id][1-byte kind: 1=chunk, 2=body][raw bytes]
                    req_id = bytes(bin_payload[:16]).decode("ascii", errors="ignore").strip()
                    kind_byte = bin_payload[16]
                    raw_data = bytes(bin_payload[17:])
                    if req_id:
                        conn.deliver(
                            req_id,
                            {"type": "bin_chunk" if kind_byte == 1 else "bin_body", "id": req_id, "raw": raw_data},
                        )
                    continue
                raw = ws_ev.get("text")
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                if mtype == "hello":
                    if msg.get("gpu"):
                        conn.gpu_name = str(msg["gpu"])
                    if msg.get("parallel"):
                        try:
                            conn.parallel = max(1, int(msg["parallel"]))
                        except (TypeError, ValueError):
                            pass
                    if self._on_connect is not None:
                        try:
                            self._on_connect(worker_id, conn.gpu_name)
                        except Exception:
                            pass
                elif mtype == "pong":
                    sent_ts = msg.get("ts")
                    if isinstance(sent_ts, (int, float)):
                        conn.rtt_ms = max(0.0, (time.monotonic() - float(sent_ts)) * 1000.0)
                elif mtype == "telemetry":
                    data = msg.get("data")
                    if isinstance(data, dict) and self._on_telemetry is not None:
                        try:
                            self._on_telemetry(worker_id, data)
                        except Exception:
                            pass
                else:
                    req_id = msg.get("id")
                    if isinstance(req_id, str) and req_id:
                        conn.deliver(req_id, msg)
        except Exception:
            pass
        finally:
            ping_task.cancel()
            conn.notify_all_disconnected()
            removed = False
            with self._lock:
                if self._conns.get(worker_id) is conn:
                    self._conns.pop(worker_id, None)
                    removed = True
            if removed and self._on_disconnect is not None:
                try:
                    self._on_disconnect(worker_id)
                except Exception:
                    pass

    async def _ping_loop(self, conn: _TunnelConn) -> None:
        try:
            while not conn.closed:
                await asyncio.sleep(TUNNEL_PING_INTERVAL_SECONDS)
                if time.monotonic() - conn.last_seen > TUNNEL_STALE_TIMEOUT_SECONDS:
                    await conn.websocket.close(code=1001)
                    return
                await conn.send_json_locked({"type": "ping", "ts": time.monotonic()})
        except asyncio.CancelledError:
            return
        except Exception:
            return

    def _get_conn(self, worker_id: str) -> _TunnelConn | None:
        with self._lock:
            conn = self._conns.get(worker_id)
            if conn is None or conn.closed:
                return None
            return conn

    def stream_chat(
        self,
        worker_id: str,
        body: dict[str, Any],
        *,
        timeout_seconds: float = 200.0,
    ) -> Iterator[tuple[str, bytes]]:
        """Send an OpenAI chat completion request over direct WebSocket & yield (kind, payload_bytes)."""
        yield from self._stream_request(worker_id, "chat", body, timeout_seconds=timeout_seconds)

    def stream_systemone(
        self,
        worker_id: str,
        body: dict[str, Any],
        *,
        timeout_seconds: float = 120.0,
    ) -> Iterator[tuple[str, bytes]]:
        """Send a Laya /v1/systemone decision request over direct WebSocket & yield (kind, payload_bytes)."""
        yield from self._stream_request(worker_id, "systemone", body, timeout_seconds=timeout_seconds)

    def stream_tts(
        self,
        worker_id: str,
        body: dict[str, Any],
        *,
        timeout_seconds: float = 180.0,
    ) -> Iterator[tuple[str, bytes]]:
        """Stream binary TTS audio chunks over direct WebSocket & yield (kind, payload_bytes)."""
        yield from self._stream_request(worker_id, "tts", body, timeout_seconds=timeout_seconds)

    def stream_avatar(
        self,
        worker_id: str,
        meta: dict[str, Any],
        audio_bytes: bytes = b"",
        *,
        timeout_seconds: float = 240.0,
    ) -> Iterator[tuple[str, bytes]]:
        """Send an avatar lip-sync render/prepare request (with zero-copy binary audio) & yield streaming video chunks."""
        yield from self._stream_request(
            worker_id,
            "avatar",
            meta,
            binary_payload=audio_bytes if audio_bytes else None,
            timeout_seconds=timeout_seconds,
        )

    def _stream_request(
        self,
        worker_id: str,
        msg_type: str,
        body: dict[str, Any],
        *,
        binary_payload: bytes | None = None,
        timeout_seconds: float = 200.0,
    ) -> Iterator[tuple[str, bytes]]:
        conn = self._get_conn(worker_id)
        if conn is None:
            raise ConnectionError(f"Worker {worker_id} direct tunnel is not connected.")

        req_id = secrets.token_hex(8)  # exact 16 ASCII hex chars
        q = conn.register_pending(req_id)
        try:
            has_bin = binary_payload is not None and len(binary_payload) > 0
            fut = asyncio.run_coroutine_threadsafe(
                conn.send_json_locked({"type": msg_type, "id": req_id, "body": body, "has_binary": has_bin}),
                conn.loop,
            )
            fut.result(timeout=10.0)
            if has_bin and binary_payload is not None:
                header = req_id.encode("ascii")[:16].ljust(16, b" ") + b"\x02"
                fut_bin = asyncio.run_coroutine_threadsafe(
                    conn.send_bytes_locked(header + binary_payload),
                    conn.loop,
                )
                fut_bin.result(timeout=20.0)

            deadline = time.monotonic() + timeout_seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Direct tunnel {msg_type} request timed out.")
                try:
                    msg = q.get(timeout=min(remaining, 2.0))
                except queue.Empty:
                    if conn.closed:
                        raise ConnectionError("Direct tunnel disconnected.") from None
                    continue

                mtype = msg.get("type")
                if mtype == "disconnect":
                    raise ConnectionError("Direct tunnel disconnected.")
                if mtype == "done":
                    return
                if mtype == "error":
                    err_text = str(msg.get("message") or "Upstream tunnel error")
                    yield ("unavailable", err_text.encode("utf-8"))
                    return
                if mtype == "status":
                    meta_hdrs = msg.get("headers")
                    if isinstance(meta_hdrs, dict) and meta_hdrs:
                        yield ("headers", json.dumps(meta_hdrs, ensure_ascii=False).encode("utf-8"))
                    yield ("status", str(msg.get("code", 502)).encode("ascii"))
                elif mtype == "bin_chunk":
                    yield ("chunk", msg.get("raw", b""))
                elif mtype == "bin_body":
                    yield ("body", msg.get("raw", b""))
                elif mtype == "event":
                    b64 = msg.get("b64")
                    if isinstance(b64, str):
                        yield ("event", base64.b64decode(b64))
                    else:
                        yield ("event", str(msg.get("data", "")).encode("utf-8"))
                elif mtype == "body":
                    b64 = msg.get("b64")
                    if isinstance(b64, str):
                        yield ("body", base64.b64decode(b64))
                    else:
                        yield ("body", str(msg.get("data", "")).encode("utf-8"))
                elif mtype == "unavailable":
                    yield ("unavailable", str(msg.get("message", "Model unavailable")).encode("utf-8"))
                    return
        finally:
            conn.unregister_pending(req_id)

    def rpc(
        self,
        worker_id: str,
        msg_type: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = 12.0,
    ) -> dict[str, Any]:
        """Execute a lightweight control RPC (monitor / policy) over direct WebSocket."""
        conn = self._get_conn(worker_id)
        if conn is None:
            raise ConnectionError(f"Worker {worker_id} direct tunnel is not connected.")

        req_id = secrets.token_hex(8)
        q = conn.register_pending(req_id)
        try:
            frame: dict[str, Any] = {"type": msg_type, "id": req_id}
            if payload:
                frame.update(payload)
            fut = asyncio.run_coroutine_threadsafe(conn.send_json_locked(frame), conn.loop)
            fut.result(timeout=5.0)

            deadline = time.monotonic() + timeout_seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Direct tunnel RPC '{msg_type}' timed out.")
                try:
                    msg = q.get(timeout=min(remaining, 1.0))
                except queue.Empty:
                    if conn.closed:
                        raise ConnectionError("Direct tunnel disconnected.") from None
                    continue
                if msg.get("type") == "disconnect":
                    raise ConnectionError("Direct tunnel disconnected.")
                if msg.get("type") == "rpc_result":
                    if not msg.get("ok", True):
                        raise RuntimeError(str(msg.get("error") or "RPC failed"))
                    result = msg.get("data")
                    return result if isinstance(result, dict) else {}
        finally:
            conn.unregister_pending(req_id)
