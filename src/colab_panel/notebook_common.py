"""Shared idle guard, direct tunnel agent and telemetry for all Colab kernels."""

from __future__ import annotations

from textwrap import dedent

# IdleRelease with live keep-alive ("持续在线") and silent monitoring support.
IDLE_GUARD_PY = dedent("""
import contextlib
import math
import threading
import time
from google.colab import runtime


class IdleRelease:
    \"\"\"Arm one timer for this kernel. Supports live keep-alive and silent telemetry cells.\"\"\"

    def __init__(self, seconds, release, keep_alive=False):
        self.release = release
        self.lock = threading.Condition()
        self.active = 0
        self.releasing = False
        self.closed = False
        self.keep_alive = False
        self._silent_cell = False
        self.seconds = 600.0
        self.deadline = time.monotonic() + 600.0
        self.configure(seconds, keep_alive=keep_alive)
        self.worker = threading.Thread(target=self._watch, name="qwen-idle-release", daemon=True)
        self.worker.start()

    def configure(self, seconds, keep_alive=None):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("空闲时间须大于零。")
        with self.lock:
            self.seconds = float(seconds)
            if keep_alive is not None:
                self.keep_alive = bool(keep_alive)
            self.deadline = time.monotonic() + self.seconds
            self.lock.notify_all()

    def set_keep_alive(self, enabled):
        with self.lock:
            self.keep_alive = bool(enabled)
            if not self.keep_alive:
                self.deadline = time.monotonic() + self.seconds
            self.lock.notify_all()

    def status(self):
        with self.lock:
            rem = None if (self.keep_alive or self.active > 0) else max(0.0, self.deadline - time.monotonic())
            return {
                "keep_alive": self.keep_alive,
                "idle_minutes": round(self.seconds / 60.0, 2),
                "active": self.active,
                "remaining_seconds": None if rem is None else round(rem, 1),
            }

    def begin(self, *args, **kwargs):
        with self.lock:
            if self.releasing or self.closed:
                raise RuntimeError("该会话正在释放。请重新连接后再提问。")
            self.active += 1
            self.lock.notify_all()

    def begin_cell(self, info=None, *args, **kwargs):
        with self.lock:
            if self.releasing or self.closed:
                raise RuntimeError("该会话正在释放。请重新连接后再提问。")
            raw = getattr(info, "raw_cell", "") or ""
            self._silent_cell = (
                "os.chdir('/content')" in raw
                or 'os.chdir("/content")' in raw
                or "COLABPANEL_HEARTBEAT" in raw
                or "COLABPANEL_MONITOR" in raw
            )
            self.active += 1
            self.lock.notify_all()

    def mark_silent_cell(self):
        with self.lock:
            self._silent_cell = True

    def end(self, *args, **kwargs):
        with self.lock:
            self.active = max(0, self.active - 1)
            self.deadline = time.monotonic() + self.seconds
            self.lock.notify_all()

    def end_cell(self, *args, **kwargs):
        with self.lock:
            self.active = max(0, self.active - 1)
            if self._silent_cell:
                self._silent_cell = False
            else:
                self.deadline = time.monotonic() + self.seconds
            self.lock.notify_all()

    @contextlib.contextmanager
    def activity(self):
        self.begin()
        try:
            yield
        finally:
            self.end()

    def _watch(self):
        while True:
            with self.lock:
                while self.active or self.keep_alive or time.monotonic() < self.deadline:
                    delay = (
                        None
                        if (self.active or self.keep_alive)
                        else max(0.0, self.deadline - time.monotonic())
                    )
                    self.lock.wait(delay)
                self.releasing = True
            try:
                self.release()
            except Exception as exc:
                print(f"Colab 未确认释放（{type(exc).__name__}），30 秒后重试。", flush=True)
                with self.lock:
                    self.releasing = False
                    self.deadline = time.monotonic() + 30
                    self.lock.notify_all()
            else:
                with self.lock:
                    self.closed = True
                return
""").lstrip()

DIRECT_TUNNEL_AGENT_PY = dedent("""
import base64 as _tb64
import concurrent.futures as _tcf
import hashlib as _thashlib
import json as _tjson
import os as _tos
import re as _tre
import secrets as _tsecrets
import shutil as _tshutil
import socket as _tsocket
import ssl as _tssl
import struct as _tstruct
import subprocess as _tsp
import threading as _tthreading
import time as _ttime
from pathlib import Path as _TPath
from urllib.parse import urlsplit as _turlsplit
import requests as _trequests

_ALLOWED_TCP_HOSTS = frozenset(("127.0.0.1", "localhost"))
_ALLOWED_TCP_PORTS = frozenset((18080, 22222))
_SAFE_SSH_USER_RE = _tre.compile(r"^[a-z_][a-z0-9_-]{0,31}$")


def _collect_local_monitor():
    info = {
        "gpu_name": None,
        "gpu_util_pct": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "temp_c": None,
        "model_ready": False,
        "idle_status": None,
    }
    if _tshutil.which("nvidia-smi"):
        try:
            out = _tsp.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 5:
                info["gpu_name"] = parts[0]
                info["gpu_util_pct"] = int(float(parts[1])) if parts[1] not in ("", "N/A") else None
                info["vram_used_mb"] = int(float(parts[2])) if parts[2] not in ("", "N/A") else None
                info["vram_total_mb"] = int(float(parts[3])) if parts[3] not in ("", "N/A") else None
                info["temp_c"] = int(float(parts[4])) if parts[4] not in ("", "N/A") else None
        except Exception:
            pass
    try:
        kf = _TPath(env["QWEN_KEY_FILE"])
        hdrs = {"Authorization": "Bearer " + kf.read_text().strip().splitlines()[0]} if kf.is_file() else {}
        info["model_ready"] = bool(model_is_ready(hdrs))
    except Exception:
        info["model_ready"] = False
    try:
        info["idle_status"] = qwen_idle.status()
    except Exception:
        pass
    return info


class _MiniWSClient:
    \"\"\"Zero-dependency RFC 6455 client for reverse tunnel to Colab2API control plane.\"\"\"

    def __init__(self, url, token, timeout=15.0):
        parsed = _turlsplit(url)
        scheme = parsed.scheme.lower()
        use_tls = scheme in ("wss", "https")
        host = parsed.hostname
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = path + "?" + parsed.query

        raw_sock = _tsocket.create_connection((host, port), timeout=timeout)
        raw_sock.setsockopt(_tsocket.IPPROTO_TCP, _tsocket.TCP_NODELAY, 1)
        if use_tls:
            ctx = _tssl.create_default_context()
            sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock

        ws_key = _tb64.b64encode(_tos.urandom(16)).decode("ascii")
        host_hdr = f"{host}:{port}" if parsed.port else host
        req = (
            f"GET {path} HTTP/1.1\\r\\n"
            f"Host: {host_hdr}\\r\\n"
            "Upgrade: websocket\\r\\n"
            "Connection: Upgrade\\r\\n"
            f"Sec-WebSocket-Key: {ws_key}\\r\\n"
            "Sec-WebSocket-Version: 13\\r\\n"
            f"X-Worker-Token: {token}\\r\\n"
            "\\r\\n"
        )
        sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\\r\\n\\r\\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ConnectionError("WebSocket handshake closed")
            buf += chunk
            if len(buf) > 16384:
                sock.close()
                raise ConnectionError("WebSocket handshake header too large")
        head, extra = buf.split(b"\\r\\n\\r\\n", 1)
        status_line = head.split(b"\\r\\n", 1)[0].decode("ascii", errors="replace")
        if " 101 " not in status_line:
            sock.close()
            raise ConnectionError(f"WebSocket upgrade rejected: {status_line}")

        sock.settimeout(60.0)
        self._sock = sock
        self._buf = bytearray(extra)
        self._send_lock = _tthreading.Lock()
        self.closed = False

    def _recv_exact(self, n):
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    @staticmethod
    def _mask(data, mask_key):
        n = len(data)
        if n == 0:
            return b""
        full = (mask_key * ((n + 3) // 4))[:n]
        return (int.from_bytes(data, "big") ^ int.from_bytes(full, "big")).to_bytes(n, "big")

    def send_frame(self, opcode, payload=b""):
        mask_key = _tos.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(_tstruct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(_tstruct.pack("!Q", length))
        header.extend(mask_key)
        frame = bytes(header) + self._mask(payload, mask_key)
        with self._send_lock:
            self._sock.sendall(frame)

    def send_json(self, obj):
        self.send_frame(0x1, _tjson.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def send_binary(self, req_id, kind_byte, payload_bytes):
        hdr = str(req_id).encode("ascii", errors="ignore")[:16].ljust(16, b" ") + bytes([int(kind_byte) & 0xFF])
        self.send_frame(0x2, hdr + payload_bytes)

    def recv_message(self):
        chunks = []
        msg_opcode = None
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = _tstruct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = _tstruct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length) if length else b""
            if mask_key is not None:
                payload = self._mask(payload, mask_key)
            if opcode == 0x8:
                raise EOFError("WebSocket close frame")
            if opcode == 0x9:
                self.send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if msg_opcode is None and opcode in (0x1, 0x2):
                msg_opcode = opcode
            chunks.append(payload)
            if fin:
                raw_bytes = b"".join(chunks)
                if msg_opcode == 0x2:
                    return 0x2, raw_bytes
                return 0x1, raw_bytes.decode("utf-8", errors="replace")

    def recv_text(self):
        op, data = self.recv_message()
        if op == 0x2:
            return data.decode("utf-8", errors="replace")
        return data

    def close(self):
        self.closed = True
        try:
            self.send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass


def start_direct_tunnel_agent(tunnel_url, tunnel_token, parallel=1, gpu_name="", local_bases=None):
    prev = globals().get("qwen_tunnel_stop")
    if prev is not None:
        prev.set()
    if not tunnel_url or not tunnel_token:
        return False

    stop_ev = _tthreading.Event()
    ready_ev = _tthreading.Event()
    globals()["qwen_tunnel_stop"] = stop_ev
    targets = [b.rstrip("/") for b in (local_bases or [local_base]) if b]
    if not targets:
        targets = [local_base]
    max_workers = max(12, int(parallel) + 8)
    pool = _tcf.ThreadPoolExecutor(max_workers=max_workers)
    local_sess = _trequests.Session()
    _adapter = _trequests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    local_sess.mount("http://", _adapter)
    local_sess.mount("https://", _adapter)
    _cached_key = [None]
    _lb_lock = _tthreading.Lock()
    _lb_inflight = [0] * len(targets)
    _lb_cursor = [0]
    _active_lock = _tthreading.Lock()
    _active_resps = {}
    _cancelled_ids = set()

    def _register_resp(req_id, resp):
        with _active_lock:
            if req_id in _cancelled_ids:
                _cancelled_ids.discard(req_id)
                try:
                    resp.close()
                except Exception:
                    pass
                return False
            _active_resps[req_id] = resp
            return True

    def _unregister_resp(req_id):
        with _active_lock:
            _active_resps.pop(req_id, None)
            _cancelled_ids.discard(req_id)

    def _cancel_req(req_id):
        with _active_lock:
            resp = _active_resps.pop(req_id, None)
            if resp is None:
                _cancelled_ids.add(req_id)
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    def _pick_target():
        if len(targets) == 1:
            return 0, targets[0]
        with _lb_lock:
            n = len(targets)
            start = _lb_cursor[0] % n
            best_i = start
            best_load = _lb_inflight[start]
            for offset in range(1, n):
                idx = (start + offset) % n
                if _lb_inflight[idx] < best_load:
                    best_load = _lb_inflight[idx]
                    best_i = idx
            _lb_inflight[best_i] += 1
            _lb_cursor[0] = (best_i + 1) % n
            return best_i, targets[best_i]

    def _release_target(idx):
        if len(targets) == 1:
            return
        with _lb_lock:
            _lb_inflight[idx] = max(0, _lb_inflight[idx] - 1)

    def _auth_headers():
        if not _cached_key[0]:
            _cached_key[0] = _TPath(env["QWEN_KEY_FILE"]).read_text().strip().splitlines()[0]
        return {"Authorization": "Bearer " + _cached_key[0]}

    def _handle_chat(ws, req_id, body):
        try:
            with qwen_idle.activity():
                with local_sess.post(
                    local_base + "/v1/chat/completions",
                    json=body,
                    headers=_auth_headers(),
                    stream=True,
                    timeout=(5, 300),
                ) as resp:
                    if not _register_resp(req_id, resp):
                        return
                    ws.send_json({"type": "status", "id": req_id, "code": resp.status_code})
                    if resp.ok and body.get("stream"):
                        for line in resp.iter_lines(chunk_size=1):
                            if line.startswith(b"data:"):
                                ws.send_json({
                                    "type": "event",
                                    "id": req_id,
                                    "b64": _tb64.b64encode(line).decode("ascii"),
                                })
                    else:
                        ws.send_json({
                            "type": "body",
                            "id": req_id,
                            "b64": _tb64.b64encode(resp.content).decode("ascii"),
                        })
                    ws.send_json({"type": "done", "id": req_id})
        except Exception as exc:
            try:
                ws.send_json({"type": "error", "id": req_id, "message": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            _unregister_resp(req_id)

    def _handle_systemone(ws, req_id, body):
        t_idx, t_base = _pick_target()
        try:
            with qwen_idle.activity():
                with local_sess.post(
                    t_base + "/v1/systemone",
                    json=body,
                    headers=_auth_headers(),
                    timeout=(5, 180),
                ) as resp:
                    if not _register_resp(req_id, resp):
                        return
                    ws.send_json({"type": "status", "id": req_id, "code": resp.status_code})
                    ws.send_json({
                        "type": "body",
                        "id": req_id,
                        "b64": _tb64.b64encode(resp.content).decode("ascii"),
                    })
                    ws.send_json({"type": "done", "id": req_id})
        except Exception as exc:
            try:
                ws.send_json({"type": "error", "id": req_id, "message": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            _unregister_resp(req_id)
            _release_target(t_idx)

    def _handle_tts(ws, req_id, body):
        try:
            with qwen_idle.activity():
                with local_sess.post(
                    local_base + "/v1/audio/speech",
                    json=body,
                    headers=_auth_headers(),
                    stream=True,
                    timeout=(5, 180),
                ) as resp:
                    if not _register_resp(req_id, resp):
                        return
                    resp_hdrs = {
                        "Content-Type": resp.headers.get("Content-Type", "audio/pcm"),
                        "X-Sample-Rate": resp.headers.get("X-Sample-Rate", "48000"),
                    }
                    ws.send_json({"type": "status", "id": req_id, "code": resp.status_code, "headers": resp_hdrs})
                    if resp.ok:
                        for chunk in resp.iter_content(chunk_size=16384):
                            if chunk:
                                ws.send_binary(req_id, 1, chunk)
                    else:
                        ws.send_binary(req_id, 2, resp.content)
                    ws.send_json({"type": "done", "id": req_id})
        except Exception as exc:
            try:
                ws.send_json({"type": "error", "id": req_id, "message": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            _unregister_resp(req_id)

    def _handle_avatar(ws, req_id, meta, audio_bytes=b""):
        try:
            with qwen_idle.activity():
                action = str((meta or {}).get("action") or "render")
                if action == "prepare":
                    with local_sess.post(
                        local_base + "/v1/avatar/prepare",
                        json=meta,
                        headers=_auth_headers(),
                        timeout=(5, 180),
                    ) as resp:
                        if not _register_resp(req_id, resp):
                            return
                        ws.send_json({"type": "status", "id": req_id, "code": resp.status_code})
                        ws.send_binary(req_id, 2, resp.content)
                        ws.send_json({"type": "done", "id": req_id})
                    return

                hdrs = {
                    **_auth_headers(),
                    "Content-Type": "application/octet-stream",
                    "X-Avatar-Meta": _tb64.b64encode(_tjson.dumps(meta or {}, ensure_ascii=False).encode("utf-8")).decode("ascii"),
                }
                with local_sess.post(
                    local_base + "/v1/avatar/render",
                    data=audio_bytes,
                    headers=hdrs,
                    stream=True,
                    timeout=(5, 240),
                ) as resp:
                    if not _register_resp(req_id, resp):
                        return
                    resp_hdrs = {
                        "Content-Type": resp.headers.get("Content-Type", "application/octet-stream"),
                        "X-Avatar-FPS": resp.headers.get("X-Avatar-FPS", "25"),
                        "X-Render-FPS": resp.headers.get("X-Render-FPS", ""),
                        "X-Avatar-Format": resp.headers.get("X-Avatar-Format", "mp4"),
                    }
                    ws.send_json({"type": "status", "id": req_id, "code": resp.status_code, "headers": resp_hdrs})
                    if resp.ok:
                        for chunk in resp.iter_content(chunk_size=32768):
                            if chunk:
                                ws.send_binary(req_id, 1, chunk)
                    else:
                        ws.send_binary(req_id, 2, resp.content)
                    ws.send_json({"type": "done", "id": req_id})
        except Exception as exc:
            try:
                ws.send_json({"type": "error", "id": req_id, "message": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            _unregister_resp(req_id)

    def _handle_rpc(ws, msg):
        req_id = msg.get("id", "")
        mtype = msg.get("type")
        try:
            if mtype == "monitor":
                data = _collect_local_monitor()
                ws.send_json({"type": "rpc_result", "id": req_id, "ok": True, "data": data})
            elif mtype == "policy":
                mins = float(msg.get("idle_minutes", 10))
                ka = bool(msg.get("keep_alive", False))
                qwen_idle.configure(mins * 60.0, keep_alive=ka)
                ws.send_json({"type": "rpc_result", "id": req_id, "ok": True, "data": qwen_idle.status()})
            elif mtype == "ssh_set_cred":
                user = str(msg.get("user") or "dev").strip() or "dev"
                if not _SAFE_SSH_USER_RE.fullmatch(user):
                    raise ValueError("Invalid SSH username")
                pw = str(msg.get("password") or "")
                pubkey = str(msg.get("pubkey") or "").strip()
                revoke = bool(msg.get("revoke", False))
                if any(ch in pw for ch in ("\\r", "\\n")):
                    raise ValueError("Invalid SSH password")
                if any(ch in pubkey for ch in ("\\r", "\\n")):
                    raise ValueError("Invalid SSH public key")
                import subprocess as _sp, pwd as _pwd

                def _clear_authorized_keys(username):
                    try:
                        _pw_rec = _pwd.getpwnam(username)
                        _ak = _TPath(_pw_rec.pw_dir) / ".ssh" / "authorized_keys"
                        if _ak.exists():
                            _ak.write_text("", encoding="utf-8")
                    except Exception:
                        pass

                if revoke:
                    _rand_pw = _tsecrets.token_urlsafe(24)
                    _sp.run(["chpasswd"], input=f"{user}:{_rand_pw}\\n", text=True, check=False)
                    _clear_authorized_keys(user)
                    ws.send_json({"type": "rpc_result", "id": req_id, "ok": True, "data": {"revoked": True}})
                else:
                    if pw:
                        _sp.run(["chpasswd"], input=f"{user}:{pw}\\n", text=True, check=True)
                    else:
                        _rand_pw = _tsecrets.token_urlsafe(24)
                        _sp.run(["chpasswd"], input=f"{user}:{_rand_pw}\\n", text=True, check=False)
                    if pubkey:
                        _pw_rec = _pwd.getpwnam(user)
                        _ssh_dir = _TPath(_pw_rec.pw_dir) / ".ssh"
                        _ssh_dir.mkdir(parents=True, exist_ok=True)
                        _ak = _ssh_dir / "authorized_keys"
                        _ak.write_text(pubkey + "\\n", encoding="utf-8")
                        _sp.run(["chown", "-R", f"{user}:{user}", str(_ssh_dir)], check=False)
                        _sp.run(["chmod", "700", str(_ssh_dir)], check=False)
                        _sp.run(["chmod", "600", str(_ak)], check=False)
                    else:
                        _clear_authorized_keys(user)
                    ws.send_json({"type": "rpc_result", "id": req_id, "ok": True, "data": {"user": user, "ok": True}})
            else:
                ws.send_json({"type": "rpc_result", "id": req_id, "ok": False, "error": f"unknown rpc {mtype}"})
        except Exception as exc:
            try:
                ws.send_json({"type": "rpc_result", "id": req_id, "ok": False, "error": str(exc)})
            except Exception:
                pass

    def _run():
        backoff = 1.5
        active_token = tunnel_token
        while not stop_ev.is_set() and not qwen_idle.closed and not qwen_idle.releasing:
            ws = None
            tcp_streams = {}
            tcp_lock = _tthreading.Lock()

            def _close_tcp_stream(sid):
                with tcp_lock:
                    sock = tcp_streams.pop(sid, None)
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
                    qwen_idle.end()

            def _open_tcp_stream(ws_ref, sid, host, port):
                sock = None
                registered = False
                try:
                    req_host = str(host or "127.0.0.1").strip()
                    req_port = int(port)
                    if req_host not in _ALLOWED_TCP_HOSTS or req_port not in _ALLOWED_TCP_PORTS:
                        ws_ref.send_json({"type": "error", "id": sid, "detail": "Disallowed TCP tunnel target"})
                        return
                    sock = _tsocket.create_connection(("127.0.0.1", req_port), timeout=5.0)
                    sock.settimeout(None)
                    qwen_idle.begin()
                    with tcp_lock:
                        tcp_streams[sid] = sock
                    registered = True
                    ws_ref.send_json({"type": "tcp_opened", "id": sid})
                    while not stop_ev.is_set():
                        data = sock.recv(16384)
                        if not data:
                            break
                        ws_ref.send_binary(sid, 3, data)
                except Exception as _exc:
                    if not registered:
                        try:
                            ws_ref.send_json({"type": "error", "id": sid, "detail": f"{type(_exc).__name__}: {_exc}"})
                        except Exception:
                            pass
                finally:
                    if registered:
                        _close_tcp_stream(sid)
                    elif sock is not None:
                        try:
                            sock.close()
                        except Exception:
                            pass
                    try:
                        ws_ref.send_json({"type": "tcp_close", "id": sid})
                    except Exception:
                        pass

            try:
                ws = _MiniWSClient(tunnel_url, active_token, timeout=15.0)
                ws.send_json({"type": "hello", "gpu": gpu_name, "parallel": int(parallel), "version": 1})
                ready_ev.set()
                backoff = 1.5
                pending_bin = {}

                while not stop_ev.is_set() and not qwen_idle.closed and not qwen_idle.releasing:
                    try:
                        op, raw = ws.recv_message()
                    except _tsocket.timeout:
                        continue
                    if op == 0x2:
                        if len(raw) >= 17:
                            rid = raw[:16].decode("ascii", errors="ignore").strip()
                            kind_b = raw[16]
                            bdata = raw[17:]
                            if kind_b == 3:
                                with tcp_lock:
                                    tsock = tcp_streams.get(rid)
                                if tsock is not None:
                                    try:
                                        tsock.sendall(bdata)
                                    except Exception:
                                        _close_tcp_stream(rid)
                                continue
                            pmsg = pending_bin.pop(rid, None)
                            if pmsg is not None and pmsg.get("type") == "avatar":
                                pool.submit(_handle_avatar, ws, rid, pmsg.get("body") or {}, bdata)
                        continue
                    msg = _tjson.loads(raw)
                    mtype = msg.get("type")
                    rid = msg.get("id", "")
                    if mtype == "ping":
                        ws.send_json({"type": "pong", "ts": msg.get("ts")})
                    elif mtype == "token_refresh":
                        new_tok = msg.get("token")
                        if isinstance(new_tok, str) and new_tok:
                            active_token = new_tok
                    elif mtype == "cancel":
                        if isinstance(rid, str) and rid:
                            _cancel_req(rid)
                    elif mtype == "chat":
                        pool.submit(_handle_chat, ws, rid, msg.get("body") or {})
                    elif mtype == "systemone":
                        pool.submit(_handle_systemone, ws, rid, msg.get("body") or {})
                    elif mtype == "tts":
                        pool.submit(_handle_tts, ws, rid, msg.get("body") or {})
                    elif mtype == "avatar":
                        if msg.get("has_binary"):
                            pending_bin[rid] = msg
                        else:
                            pool.submit(_handle_avatar, ws, rid, msg.get("body") or {}, b"")
                    elif mtype == "tcp_open":
                        _tthreading.Thread(
                            target=_open_tcp_stream,
                            args=(ws, rid, msg.get("host") or "127.0.0.1", int(msg.get("port") or 22222)),
                            daemon=True,
                        ).start()
                    elif mtype == "tcp_close":
                        _close_tcp_stream(rid)
                    elif mtype in ("monitor", "policy", "ssh_set_cred"):
                        pool.submit(_handle_rpc, ws, msg)
            except Exception:
                pass
            finally:
                for _sid in list(tcp_streams.keys()):
                    _close_tcp_stream(_sid)
                if ws is not None:
                    ws.close()
            if stop_ev.wait(backoff):
                break
            backoff = min(backoff * 1.5, 10.0)
        pool.shutdown(wait=False)

    t = _tthreading.Thread(target=_run, name="qwen-direct-tunnel", daemon=True)
    t.start()
    return ready_ev.wait(timeout=4.0)
""").lstrip()


def build_monitor_script() -> str:
    """Non-intrusive GPU telemetry probe (VRAM, utilization, temperature, llama-server health, idle countdown)."""
    return dedent("""
import json as _json, shutil as _shutil, subprocess as _sp
from pathlib import Path as _Path

if "qwen_idle" in globals() and hasattr(qwen_idle, "mark_silent_cell"):
    qwen_idle.mark_silent_cell()

_info = {
    "gpu_name": None,
    "gpu_util_pct": None,
    "vram_used_mb": None,
    "vram_total_mb": None,
    "temp_c": None,
    "model_ready": False,
    "idle_status": None,
}
if _shutil.which("nvidia-smi"):
    try:
        _out = _sp.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        _parts = [p.strip() for p in _out.split(",")]
        if len(_parts) >= 5:
            _info["gpu_name"] = _parts[0]
            _info["gpu_util_pct"] = int(float(_parts[1])) if _parts[1] not in ("", "N/A") else None
            _info["vram_used_mb"] = int(float(_parts[2])) if _parts[2] not in ("", "N/A") else None
            _info["vram_total_mb"] = int(float(_parts[3])) if _parts[3] not in ("", "N/A") else None
            _info["temp_c"] = int(float(_parts[4])) if _parts[4] not in ("", "N/A") else None
    except Exception:
        pass

if "model_is_ready" in globals() and "env" in globals():
    try:
        _kf = _Path(env["QWEN_KEY_FILE"])
        _hdrs = {"Authorization": "Bearer " + _kf.read_text().strip().splitlines()[0]} if _kf.is_file() else {}
        _info["model_ready"] = bool(model_is_ready(_hdrs))
    except Exception:
        _info["model_ready"] = False

if "qwen_idle" in globals() and hasattr(qwen_idle, "status"):
    try:
        _info["idle_status"] = qwen_idle.status()
    except Exception:
        pass

print("COLABPANEL_MONITOR " + _json.dumps(_info, ensure_ascii=False), flush=True)
""").lstrip()
