"""Reverse WebSocket tunnel hub for zero-subprocess, true-parallel Colab GPU inference."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import queue
import secrets
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import WebSocket

TUNNEL_TOKEN_TTL_SECONDS = 7 * 24 * 3600  # 7d default + proactive in-band token_refresh for keep-alive workers
TUNNEL_PING_INTERVAL_SECONDS = 20.0
TUNNEL_STALE_TIMEOUT_SECONDS = 55.0
PENDING_QUEUE_MAXSIZE = 256
TCP_QUEUE_MAXSIZE = 512
SSH_FORWARD_PORT_MIN = 22100
SSH_FORWARD_PORT_MAX = 22199
_TERMINAL_MSG_TYPES = frozenset({"disconnect", "done", "error", "tcp_close", "unavailable"})


def _default_tunnel_token_ttl() -> int:
    raw = os.environ.get("COLAB_TUNNEL_TOKEN_TTL_SECONDS", "").strip()
    if raw:
        try:
            return max(60, int(raw))
        except ValueError:
            pass
    return TUNNEL_TOKEN_TTL_SECONDS


def _default_ssh_listen_host() -> str:
    explicit = os.environ.get("COLAB_SSH_LISTEN_HOST", "").strip()
    if explicit:
        return explicit
    panel_host = os.environ.get("COLAB_PANEL_HOST", "").strip()
    if panel_host in ("0.0.0.0", "::") or Path("/.dockerenv").exists():
        return "0.0.0.0"
    return "127.0.0.1"


def _put_priority(q: queue.Queue[dict[str, Any]], msg: dict[str, Any]) -> None:
    """Deliver a terminal/control message even if the bounded queue is full."""
    try:
        q.put_nowait(msg)
        return
    except queue.Full:
        pass
    with suppress(queue.Empty):
        q.get_nowait()
    with suppress(queue.Full):
        q.put_nowait(msg)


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

    async def close_locked(self, code: int = 1000) -> None:
        async with self.send_lock:
            with suppress(Exception):
                await self.websocket.close(code=code)

    def register_pending(self, req_id: str, *, maxsize: int = PENDING_QUEUE_MAXSIZE) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=maxsize)
        with self.pending_lock:
            self.pending[req_id] = q
        return q

    def unregister_pending(self, req_id: str) -> None:
        with self.pending_lock:
            self.pending.pop(req_id, None)

    def deliver(self, req_id: str, msg: dict[str, Any]) -> bool:
        with self.pending_lock:
            q = self.pending.get(req_id)
        if q is None:
            return True
        if msg.get("type") in _TERMINAL_MSG_TYPES:
            _put_priority(q, msg)
            return True
        try:
            q.put_nowait(msg)
            return True
        except queue.Full:
            _put_priority(
                q,
                {"type": "error", "id": req_id, "message": "Stream backpressure buffer exceeded", "detail": "流控缓冲区已满，连接已关闭。"},
            )
            return False

    def notify_all_disconnected(self) -> None:
        with self.pending_lock:
            self.closed = True
            queues = list(self.pending.values())
            self.pending.clear()
        for q in queues:
            _put_priority(q, {"type": "disconnect"})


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
        self._ssh_forwarders: dict[str, tuple[int, socket.socket, threading.Event]] = {}
        self._shutting_down = False
        self._on_connect = on_connect
        self._on_disconnect = on_disconnect
        self._on_telemetry = on_telemetry

    @staticmethod
    def _safe_call(fn: Callable[..., Any], *args: Any) -> None:
        try:
            fn(*args)
        except Exception:
            pass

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
        ttl_seconds: int | None = None,
        now: int | None = None,
    ) -> str:
        eff_ttl = _default_tunnel_token_ttl() if ttl_seconds is None else int(ttl_seconds)
        exp = (int(time.time()) if now is None else now) + eff_ttl
        payload = f"worker-tunnel:{worker_id}:{exp}".encode()
        sig = hmac.new(self._key, payload, hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def verify_token(self, worker_id: str, token: str | None, *, now: int | None = None) -> bool:
        if not worker_id or not token or "." not in token:
            return False
        exp_str, sig = token.split(".", 1)
        if not exp_str.isascii() or not exp_str.isdigit() or len(exp_str) > 12:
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
        self.close_ssh_forwarder(worker_id)
        with self._lock:
            conn = self._conns.pop(worker_id, None)
        if conn is not None:
            conn.notify_all_disconnected()
            try:
                asyncio.run_coroutine_threadsafe(conn.close_locked(code=1000), conn.loop)
            except Exception:
                pass

    def shutdown(self) -> None:
        """Idempotently close all active WebSocket worker tunnels and SSH port forwarders."""
        with self._lock:
            self._shutting_down = True
            conns = list(self._conns.values())
            self._conns.clear()
            forwarders = list(self._ssh_forwarders.values())
            self._ssh_forwarders.clear()
        for _port, srv_sock, stop_ev in forwarders:
            stop_ev.set()
            with suppress(OSError):
                srv_sock.close()
        for conn in conns:
            conn.notify_all_disconnected()
            with suppress(Exception):
                asyncio.run_coroutine_threadsafe(conn.close_locked(code=1001), conn.loop)

    async def handle_websocket(self, worker_id: str, websocket: WebSocket) -> None:
        """Accepts and services an authenticated Colab worker WebSocket until disconnect."""
        await websocket.accept()
        loop = asyncio.get_running_loop()
        conn = _TunnelConn(worker_id=worker_id, websocket=websocket, loop=loop)

        with self._lock:
            self._shutting_down = False
            old = self._conns.get(worker_id)
            self._conns[worker_id] = conn
        if old is not None and old is not conn:
            old.notify_all_disconnected()
            await old.close_locked(code=1000)

        ping_task = asyncio.create_task(self._ping_loop(conn))
        try:
            while True:
                ws_ev = await websocket.receive()
                if ws_ev.get("type") == "websocket.disconnect":
                    break
                conn.last_seen = time.monotonic()
                bin_payload = ws_ev.get("bytes")
                if isinstance(bin_payload, (bytes, bytearray)) and len(bin_payload) >= 17:
                    # Binary tunnel frame: [16-byte ASCII req_id][1-byte kind: 1=chunk, 2=body, 3=tcp_data][raw bytes]
                    req_id = bytes(bin_payload[:16]).decode("ascii", errors="ignore").strip()
                    kind_byte = bin_payload[16]
                    raw_data = bytes(bin_payload[17:])
                    if req_id:
                        if kind_byte == 3:
                            ktype = "tcp_data"
                        elif kind_byte == 1:
                            ktype = "bin_chunk"
                        else:
                            ktype = "bin_body"
                        delivered = conn.deliver(req_id, {"type": ktype, "id": req_id, "raw": raw_data})
                        if not delivered and kind_byte == 3:
                            with suppress(Exception):
                                await conn.send_json_locked({"type": "tcp_close", "id": req_id})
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
                        await asyncio.to_thread(self._safe_call, self._on_connect, worker_id, conn.gpu_name)
                elif mtype == "pong":
                    sent_ts = msg.get("ts")
                    if isinstance(sent_ts, (int, float)):
                        conn.rtt_ms = max(0.0, (time.monotonic() - float(sent_ts)) * 1000.0)
                elif mtype == "telemetry":
                    data = msg.get("data")
                    if isinstance(data, dict) and self._on_telemetry is not None:
                        await asyncio.to_thread(self._safe_call, self._on_telemetry, worker_id, data)
                else:
                    req_id = msg.get("id")
                    if isinstance(req_id, str) and req_id:
                        conn.deliver(req_id, msg)
        except Exception:
            pass
        finally:
            ping_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await ping_task
            conn.notify_all_disconnected()
            removed = False
            shutting_down = False
            with self._lock:
                shutting_down = self._shutting_down
                if self._conns.get(worker_id) is conn:
                    self._conns.pop(worker_id, None)
                    removed = True
            if removed and not shutting_down and self._on_disconnect is not None:
                with suppress(asyncio.CancelledError):
                    await asyncio.to_thread(self._safe_call, self._on_disconnect, worker_id)

    async def _ping_loop(self, conn: _TunnelConn) -> None:
        last_refresh = time.monotonic()
        refresh_interval = max(300.0, min(12 * 3600.0, _default_tunnel_token_ttl() / 2.0))
        try:
            while not conn.closed:
                await asyncio.sleep(TUNNEL_PING_INTERVAL_SECONDS)
                now_mono = time.monotonic()
                if now_mono - conn.last_seen > TUNNEL_STALE_TIMEOUT_SECONDS:
                    await conn.close_locked(code=1001)
                    return
                await conn.send_json_locked({"type": "ping", "ts": now_mono})
                if now_mono - last_refresh >= refresh_interval:
                    await conn.send_json_locked(
                        {"type": "token_refresh", "token": self.issue_token(conn.worker_id)}
                    )
                    last_refresh = now_mono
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
        q = conn.register_pending(req_id, maxsize=PENDING_QUEUE_MAXSIZE)
        finished = False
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
                        finished = True
                        raise ConnectionError("Direct tunnel disconnected.") from None
                    continue

                mtype = msg.get("type")
                if mtype == "disconnect":
                    finished = True
                    raise ConnectionError("Direct tunnel disconnected.")
                if mtype == "done":
                    finished = True
                    return
                if mtype == "error":
                    finished = True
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
                    finished = True
                    yield ("unavailable", str(msg.get("message", "Model unavailable")).encode("utf-8"))
                    return
        finally:
            conn.unregister_pending(req_id)
            if not finished and not conn.closed:
                with suppress(Exception):
                    asyncio.run_coroutine_threadsafe(
                        conn.send_json_locked({"type": "cancel", "id": req_id}),
                        conn.loop,
                    )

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

    # --- Dynamic TCP-over-WebSocket SSH Port Forwarder (Exclusive Worker Lease) ---

    def get_ssh_forwarder_port(self, worker_id: str) -> int | None:
        with self._lock:
            entry = self._ssh_forwarders.get(worker_id)
            return entry[0] if entry is not None else None

    def close_ssh_forwarder(self, worker_id: str) -> None:
        with self._lock:
            entry = self._ssh_forwarders.pop(worker_id, None)
        if entry is None:
            return
        _port, srv_sock, stop_ev = entry
        stop_ev.set()
        try:
            srv_sock.close()
        except OSError:
            pass

    def open_ssh_forwarder(
        self,
        worker_id: str,
        *,
        listen_port: int = 0,
        listen_host: str | None = None,
        target_port: int = 22222,
    ) -> int:
        """Bind a dedicated TCP port on the panel host and proxy raw SSH traffic over the worker WebSocket."""
        with self._lock:
            existing = self._ssh_forwarders.get(worker_id)
            if existing is not None:
                return existing[0]

        eff_host = listen_host if listen_host is not None else _default_ssh_listen_host()
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        bound_port = 0
        if listen_port > 0:
            srv_sock.bind((eff_host, int(listen_port)))
            bound_port = int(srv_sock.getsockname()[1])
        else:
            last_err: OSError | None = None
            for cand in range(SSH_FORWARD_PORT_MIN, SSH_FORWARD_PORT_MAX + 1):
                try:
                    srv_sock.bind((eff_host, cand))
                    bound_port = cand
                    break
                except OSError as exc:
                    last_err = exc
            if bound_port == 0:
                srv_sock.close()
                raise OSError(f"端口段 {SSH_FORWARD_PORT_MIN}-{SSH_FORWARD_PORT_MAX} 已满：{last_err}")

        srv_sock.listen(32)
        srv_sock.settimeout(1.0)
        stop_ev = threading.Event()
        with self._lock:
            self._ssh_forwarders[worker_id] = (bound_port, srv_sock, stop_ev)

        def _bridge_client(client_sock: socket.socket) -> None:
            conn = self._get_conn(worker_id)
            if conn is None:
                try:
                    client_sock.close()
                except OSError:
                    pass
                return
            stream_id = secrets.token_hex(8)
            q = conn.register_pending(stream_id, maxsize=TCP_QUEUE_MAXSIZE)
            done = threading.Event()
            try:
                fut = asyncio.run_coroutine_threadsafe(
                    conn.send_json_locked(
                        {"type": "tcp_open", "id": stream_id, "host": "127.0.0.1", "port": int(target_port)}
                    ),
                    conn.loop,
                )
                fut.result(timeout=8.0)
                opened_ev = threading.Event()

                def _ws_to_tcp() -> None:
                    try:
                        while not stop_ev.is_set() and not done.is_set():
                            try:
                                msg = q.get(timeout=0.5)
                            except queue.Empty:
                                if conn.closed:
                                    break
                                continue
                            mtype = msg.get("type")
                            if mtype == "tcp_opened":
                                opened_ev.set()
                            elif mtype == "tcp_data":
                                opened_ev.set()
                                raw = msg.get("raw")
                                if isinstance(raw, (bytes, bytearray)) and raw:
                                    client_sock.sendall(raw)
                            elif mtype in ("tcp_close", "disconnect", "error"):
                                break
                    except OSError:
                        pass
                    finally:
                        opened_ev.set()
                        done.set()
                        try:
                            client_sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass

                writer_t = threading.Thread(target=_ws_to_tcp, name=f"ssh-w2t-{stream_id[:6]}", daemon=True)
                writer_t.start()
                # Wait briefly for Colab side to connect to 127.0.0.1:22222 so initial SSH packets are never dropped.
                opened_ev.wait(timeout=3.0)
                client_sock.settimeout(1.0)
                hdr = stream_id.encode("ascii")[:16].ljust(16, b" ") + b"\x03"
                while not stop_ev.is_set() and not done.is_set() and not conn.closed:
                    try:
                        chunk = client_sock.recv(16384)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    try:
                        asyncio.run_coroutine_threadsafe(
                            conn.send_bytes_locked(hdr + chunk),
                            conn.loop,
                        ).result(timeout=10.0)
                    except Exception:
                        break
            except Exception:
                pass
            finally:
                done.set()
                conn.unregister_pending(stream_id)
                try:
                    if not conn.closed:
                        asyncio.run_coroutine_threadsafe(
                            conn.send_json_locked({"type": "tcp_close", "id": stream_id}),
                            conn.loop,
                        )
                except Exception:
                    pass
                try:
                    client_sock.close()
                except OSError:
                    pass

        def _accept_loop() -> None:
            try:
                while not stop_ev.is_set():
                    try:
                        csock, _addr = srv_sock.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    threading.Thread(
                        target=_bridge_client,
                        args=(csock,),
                        name=f"ssh-cli-{worker_id[:8]}",
                        daemon=True,
                    ).start()
            finally:
                try:
                    srv_sock.close()
                except OSError:
                    pass

        threading.Thread(target=_accept_loop, name=f"ssh-fwd-{worker_id[:8]}", daemon=True).start()
        return bound_port

    async def open_async_tcp_stream(
        self,
        worker_id: str,
        target_port: int = 18080,
        *,
        timeout_seconds: float = 10.0,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Open a bidirectional asyncio TCP stream tunneled to 127.0.0.1:<target_port> inside the Colab worker."""
        conn = self._get_conn(worker_id)
        if conn is None or conn.closed:
            raise ConnectionError(f"实例 {worker_id} 直连隧道未连接。")

        sock_client, sock_bridge = socket.socketpair()
        sock_client.setblocking(False)
        stream_id = secrets.token_hex(8)
        q = conn.register_pending(stream_id, maxsize=TCP_QUEUE_MAXSIZE)
        done = threading.Event()
        opened_ev = threading.Event()
        open_error: list[str] = []
        cleaned = threading.Event()

        def _cleanup_remote() -> None:
            done.set()
            if not cleaned.is_set():
                cleaned.set()
                conn.unregister_pending(stream_id)
                if not conn.closed:
                    with suppress(Exception):
                        asyncio.run_coroutine_threadsafe(
                            conn.send_json_locked({"type": "tcp_close", "id": stream_id}),
                            conn.loop,
                        )
            with suppress(OSError):
                sock_bridge.shutdown(socket.SHUT_RDWR)
            with suppress(OSError):
                sock_bridge.close()

        def _ws_to_local() -> None:
            try:
                while not done.is_set():
                    try:
                        msg = q.get(timeout=0.5)
                    except queue.Empty:
                        if conn.closed:
                            open_error.append("直连隧道已断开。")
                            break
                        continue
                    mtype = msg.get("type")
                    if mtype == "tcp_opened":
                        opened_ev.set()
                    elif mtype == "tcp_data":
                        opened_ev.set()
                        raw = msg.get("raw")
                        if isinstance(raw, (bytes, bytearray)) and raw:
                            sock_bridge.sendall(raw)
                    elif mtype in ("tcp_close", "disconnect", "error"):
                        if mtype == "error":
                            detail = msg.get("detail") or msg.get("message")
                            if detail:
                                open_error.append(str(detail))
                        break
            except OSError:
                pass
            finally:
                opened_ev.set()
                done.set()
                with suppress(OSError):
                    sock_bridge.shutdown(socket.SHUT_RDWR)

        def _local_to_ws() -> None:
            hdr = stream_id.encode("ascii")[:16].ljust(16, b" ") + b"\x03"
            sock_bridge.settimeout(1.0)
            try:
                while not done.is_set() and not conn.closed:
                    try:
                        chunk = sock_bridge.recv(32768)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    asyncio.run_coroutine_threadsafe(
                        conn.send_bytes_locked(hdr + chunk),
                        conn.loop,
                    ).result(timeout=15.0)
            except Exception:
                pass
            finally:
                _cleanup_remote()

        try:
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    conn.send_json_locked(
                        {"type": "tcp_open", "id": stream_id, "host": "127.0.0.1", "port": int(target_port)}
                    ),
                    conn.loop,
                )
            )
            threading.Thread(target=_ws_to_local, name=f"v2v-w2l-{stream_id[:6]}", daemon=True).start()
            opened = await asyncio.to_thread(opened_ev.wait, timeout_seconds)
            if not opened or open_error or done.is_set():
                detail = open_error[0] if open_error else f"连接远端 127.0.0.1:{target_port} 超时或被拒绝。"
                raise ConnectionError(detail)
            threading.Thread(target=_local_to_ws, name=f"v2v-l2w-{stream_id[:6]}", daemon=True).start()
            return await asyncio.open_connection(sock=sock_client)
        except BaseException:
            _cleanup_remote()
            with suppress(OSError):
                sock_client.close()
            raise
