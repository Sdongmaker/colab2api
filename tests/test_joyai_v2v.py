"""Offline regression tests for JoyAI-Video-Edit H100 integration, V2V HTTP/WS proxy, bin-cache and RTMP bridge."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import struct
import sys
import tarfile
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from colab_panel.app import PanelServices, create_app
from colab_panel.bin_cache import BinaryCacheManager
from colab_panel.config import AppConfig
from colab_panel.notebook_joyai import parse_joyai_spec
from colab_panel.storage import CredentialVault
from colab_panel.v2v_proxy import _WS_GUID, _rewrite_joyai_html
from tests.test_panel import MemorySecretStore


def _load_bridge_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "joyai_rtmp_bridge.py"
    spec = importlib.util.spec_from_file_location("joyai_rtmp_bridge", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parse_joyai_spec_variants() -> None:
    assert parse_joyai_spec("480x840@24,pe=none") == (480, 840, 24, "none")
    assert parse_joyai_spec("720x1248@20,pe=api") == (720, 1248, 20, "api")
    assert parse_joyai_spec("") == (480, 840, 24, "none")


def test_bin_cache_supports_joyai_wheel_artifacts(tmp_path: Path) -> None:
    cache = BinaryCacheManager(tmp_path, "secret-key")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        raw = b"PK\x03\x04dummy-wheel-bytes"
        info = tarfile.TarInfo("joyomni_ops-0.1.0-cp310-cp310-linux_x86_64.whl")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))

    meta = cache.save_artifact("joyai_sm_90", buf.getvalue())
    assert meta["filename"] == "joyai_sm_90.tar.gz"
    hit = cache.get_artifact("joyai_sm_90")
    assert hit is not None and hit[0].name == "joyai_sm_90.tar.gz"
    assert any(item["filename"] == "joyai_sm_90.tar.gz" for item in cache.list_cached())

    bad_buf = io.BytesIO()
    with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
        raw = b"nope"
        info = tarfile.TarInfo("not_a_wheel.txt")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    with pytest.raises(ValueError, match="joyomni_ops"):
        cache.save_artifact("joyai_sm_90", bad_buf.getvalue())


def test_v2v_html_rewrite() -> None:
    src = '<head></head><script>const s = new WebSocket(`${p}://${location.host}/ws`); fetch("/health");</script>'
    out = _rewrite_joyai_html(src, "/v1/v2v/auto")
    assert "${location.host}/v1/v2v/auto/ws" in out
    assert "window.fetch=function" in out


def test_v2v_http_and_ws_proxy_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Start a tiny real local asyncio HTTP + RFC 6455 WebSocket server mimicking JoyAI 127.0.0.1:18080.
    ready_ev = threading.Event()
    port_box: list[int] = []
    stop_box: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    def _ws_server_frame(opcode: int, payload: bytes) -> bytes:
        hdr = bytearray([0x80 | opcode])
        if len(payload) < 126:
            hdr.append(len(payload))
        else:
            hdr.append(126)
            hdr.extend(struct.pack("!H", len(payload)))
        return bytes(hdr) + payload

    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("iso-8859-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            hdrs = {ln.split(":", 1)[0].strip().lower(): ln.split(":", 1)[1].strip() for ln in lines[1:] if ":" in ln}
            if path.startswith("/ws") and hdrs.get("upgrade", "").lower() == "websocket":
                accept = base64.b64encode(
                    hashlib.sha1(hdrs["sec-websocket-key"].encode("ascii") + _WS_GUID).digest()
                ).decode("ascii")
                writer.write(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                await writer.drain()
                # Echo 2 frames (text JSON + binary JPEG)
                for _ in range(2):
                    b1, b2 = await reader.readexactly(2)
                    opcode = b1 & 0x0F
                    length = b2 & 0x7F
                    if length == 126:
                        length = struct.unpack("!H", await reader.readexactly(2))[0]
                    mask = await reader.readexactly(4)
                    data = bytes(b ^ mask[i & 3] for i, b in enumerate(await reader.readexactly(length)))
                    if opcode == 0x01:
                        obj = json.loads(data.decode("utf-8"))
                        resp = json.dumps({"type": "started", "echo": obj.get("prompt")}).encode("utf-8")
                        writer.write(_ws_server_frame(0x01, resp))
                    elif opcode == 0x02:
                        writer.write(_ws_server_frame(0x02, b"EDITED:" + data))
                    await writer.drain()
            elif path == "/health":
                body = b'{"status":"ok","engine":"joyai"}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(body)).encode("ascii")
                    + b"\r\n\r\n"
                    + body
                )
                await writer.drain()
            elif path == "/":
                body = b"<head></head>const socket = new WebSocket(`${protocol}://${location.host}/ws`);"
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: "
                    + str(len(body)).encode("ascii")
                    + b"\r\n\r\n"
                    + body
                )
                await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    def _run_srv() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _main() -> None:
            stop_ev = asyncio.Event()
            stop_box.append((loop, stop_ev))
            srv = await asyncio.start_server(_handle_client, "127.0.0.1", 0)
            port_box.append(srv.sockets[0].getsockname()[1])
            ready_ev.set()
            async with srv:
                await stop_ev.wait()

        try:
            loop.run_until_complete(_main())
        finally:
            loop.close()

    t = threading.Thread(target=_run_srv, daemon=True)
    t.start()
    assert ready_ev.wait(5)
    mock_port = port_box[0]

    cfg = AppConfig(data_root=tmp_path, access_key="panel-secret", use_wsl=False, gateway_port=0)
    vault = CredentialVault(tmp_path, store=MemorySecretStore())
    channel_key = vault.get_or_create_channel_key()
    svc = PanelServices(cfg, vault=vault)
    svc.db.upsert_account("primary", "test@example.com", "a" * 24)
    svc.db.create_worker(
        worker_id="w_joyai1",
        account_id="primary",
        session_name="v2v-h100-joyai1",
        requested_gpu="H100",
        engine="joyai",
        model_alias="joyai-v2v-480p",
        in_pool=True,
    )
    svc.runtime.mark_worker_ready_for_test("w_joyai1")
    monkeypatch.setattr(svc.tunnel_hub, "is_connected", lambda wid: wid == "w_joyai1")

    async def _fake_open(worker_id: str, target_port: int = 18080, *, timeout_seconds: float = 10.0):
        assert worker_id == "w_joyai1" and target_port == 18080
        return await asyncio.open_connection("127.0.0.1", mock_port)

    monkeypatch.setattr(svc.tunnel_hub, "open_async_tcp_stream", _fake_open)

    try:
        with TestClient(create_app(svc)) as client:
            # 1. Unauthorized rejected
            assert client.get("/v1/v2v/auto/health").status_code == 401
            # 2. Channel key authorized HTTP /health & rewritten HTML /
            r_h = client.get("/v1/v2v/auto/health", headers={"Authorization": f"Bearer {channel_key}"})
            assert r_h.status_code == 200 and r_h.json()["engine"] == "joyai"
            r_html = client.get("/v1/v2v/w_joyai1/", headers={"X-Panel-Key": "panel-secret"})
            assert r_html.status_code == 200 and "${location.host}/v1/v2v/w_joyai1/ws" in r_html.text
            assert "JoyAI 实时视频编辑 Pro" in r_html.text and "character-replacement" in r_html.text
            r_classic = client.get("/v1/v2v/w_joyai1/classic", headers={"X-Panel-Key": "panel-secret"})
            assert r_classic.status_code == 200 and "${location.host}/v1/v2v/w_joyai1/ws" in r_classic.text
            assert "window.fetch=function" in r_classic.text
            r_meta = client.get("/v1/v2v/w_joyai1/studio-meta", headers={"X-Panel-Key": "panel-secret"})
            assert r_meta.status_code == 200 and r_meta.json()["worker_id"] == "w_joyai1" and r_meta.json()["ready"] is True
            # 3. Full-duplex WebSocket text + binary JPEG relay
            with client.websocket_connect(f"/v1/v2v/auto/ws?token={channel_key}") as ws:
                ws.send_text(json.dumps({"type": "start", "prompt": "红色汉服"}))
                started = json.loads(ws.receive_text())
                assert started == {"type": "started", "echo": "红色汉服"}
                ws.send_bytes(b"\xff\xd8FRAME1\xff\xd9")
                assert ws.receive_bytes() == b"EDITED:\xff\xd8FRAME1\xff\xd9"
    finally:
        if stop_box:
            lp, sev = stop_box[0]
            lp.call_soon_threadsafe(sev.set)
        t.join(timeout=3)


def test_rtmp_bridge_jpeg_splitter_and_ffmpeg_audio_delay(tmp_path: Path) -> None:
    mod = _load_bridge_module()

    buf = bytearray(b"junk\xff\xd8IMG1\xff\xd9\xff\xd8IMG2\xff\xd9\xff\xd8PARTIAL")
    frames = mod.extract_jpegs(buf)
    assert frames == [b"\xff\xd8IMG1\xff\xd9", b"\xff\xd8IMG2\xff\xd9"]
    assert buf == bytearray(b"\xff\xd8PARTIAL")

    ref_img = tmp_path / "outfit.png"
    ref_img.write_bytes(b"\x89PNG\r\n\x1a\nFAKE")
    cfg = mod.parse_args(
        [
            "--ws-url", "wss://example.invalid/v1/v2v/auto/ws",
            "--preset", "720p-v",
            "--input", "rtmp://127.0.0.1:1935/live/obs",
            "--audio-delay-ms", "1050",
            "--output", "rtmp://push.example.invalid/live/key",
            "--ref-image", str(ref_img),
            "--prompt", "赛博朋克夹克",
        ]
    )
    assert (cfg.width, cfg.height, cfg.fps) == (720, 1248, 20)
    start = mod.build_start_payload(cfg)
    assert start["type"] == "start" and start["ref_image"].startswith("data:image/png;base64,")

    ingest_cmd = mod.build_ingest_ffmpeg_cmd(cfg)
    assert "scale=720:1248:force_original_aspect_ratio=increase,crop=720:1248,fps=20" in ingest_cmd

    out_cmd = mod.build_output_ffmpeg_cmd(cfg)
    assert "adelay=1050|1050" in out_cmd
    assert "flv" in out_cmd and "rtmp://push.example.invalid/live/key" in out_cmd

    stats = mod.LatencyStats()
    now_ms = time.time() * 1000.0
    stats.record_frame(now_ms - 920.0, 0.31)
    stats.record_frame(now_ms - 980.0, 0.33)
    summary = stats.summary()
    assert summary["recv_frames"] == 2
    assert 850 <= summary["recommended_audio_delay_ms"] <= 1150
