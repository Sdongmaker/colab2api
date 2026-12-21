#!/usr/bin/env python3
"""OBS / RTMP / Camera real-time streaming & audio-delay sync bridge for JoyAI-Video-Edit via Colab2API.

Architecture:
  [OBS / RTMP / Camera / MP4]
     ├── Video frames (FFmpeg -> MJPEG @ WxH FPS) ──► WS /v1/v2v/auto/ws (H100 JoyAI v1.1)
     │                                                        │ edited JPEG frames + t_capture_ms
     └── Audio track ──► FFmpeg adelay (Audio Sync Delay) ────┴──► FFmpeg H.264/AAC -> RTMP / FLV / MP4

Live prompt / reference-image hot-swap:
  curl -X POST http://127.0.0.1:8099/prompt \
       -H "Content-Type: application/json" \
       -d '{"prompt": "把主播的衣服换成红色汉服，背景换成赛博朋克夜景"}'
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import queue
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_CONTROL_BODY_BYTES = 64 * 1024
MAX_JPEG_BUFFER_BYTES = 16 * 1024 * 1024
OUTPUT_QUEUE_MAXSIZE = 64

PRESETS: dict[str, tuple[int, int, int]] = {
    "480p-v": (480, 840, 24),
    "480p-h": (840, 480, 24),
    "720p-v": (720, 1248, 20),
    "720p-h": (1248, 720, 20),
}


@dataclass
class BridgeConfig:
    ws_url: str
    token: str = ""
    input_source: str = ""
    input_format: str = ""
    output_target: str = ""
    width: int = 480
    height: int = 840
    fps: int = 24
    prompt: str = "Transform the background into a warm modern studio."
    ref_image_path: str = ""
    audio_input: str = ""
    audio_delay_ms: int = 950
    no_audio: bool = False
    output_quality: int = 85
    kv_reset_frames: int = 0
    use_pe: bool = False
    detection_mode: str = "off"
    control_port: int = 8099
    benchmark: bool = False
    benchmark_frames: int = 96
    ffmpeg_bin: str = "ffmpeg"


@dataclass
class LatencyStats:
    sent_frames: int = 0
    recv_frames: int = 0
    dropped_frames: int = 0
    started_at: float = field(default_factory=time.monotonic)
    first_frame_at: float | None = None
    rtt_ms_window: deque[float] = field(default_factory=lambda: deque(maxlen=240))
    server_elapsed_window: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_sent(self, count: int) -> None:
        with self._lock:
            self.sent_frames = count

    def add_dropped(self, count: int) -> None:
        with self._lock:
            self.dropped_frames += count

    def snapshot_counts(self) -> tuple[int, int, int]:
        with self._lock:
            return self.sent_frames, self.recv_frames, self.dropped_frames

    def record_frame(self, t_capture_ms: float | None, server_elapsed: float | None = None) -> int:
        now = time.monotonic()
        with self._lock:
            if self.first_frame_at is None:
                self.first_frame_at = now
            self.recv_frames += 1
            if t_capture_ms is not None:
                rtt = max(0.0, time.time() * 1000.0 - float(t_capture_ms))
                if rtt < 30_000.0:
                    self.rtt_ms_window.append(rtt)
            if server_elapsed is not None and server_elapsed > 0:
                self.server_elapsed_window.append(float(server_elapsed))
            return self.recv_frames

    def summary(self) -> dict[str, Any]:
        with self._lock:
            sent = self.sent_frames
            recv = self.recv_frames
            dropped = self.dropped_frames
            anchor = self.first_frame_at or self.started_at
            rtts = sorted(self.rtt_ms_window)
        elapsed = max(0.001, time.monotonic() - anchor)
        fps = recv / elapsed if recv > 1 else 0.0
        p50 = statistics.median(rtts) if rtts else None
        p95 = rtts[min(len(rtts) - 1, int(len(rtts) * 0.95))] if rtts else None
        rec_audio_delay = int(round(p50)) if p50 is not None else None
        return {
            "sent_frames": sent,
            "recv_frames": recv,
            "dropped_frames": dropped,
            "effective_fps": round(fps, 2),
            "p50_rtt_ms": round(p50, 1) if p50 is not None else None,
            "p95_rtt_ms": round(p95, 1) if p95 is not None else None,
            "recommended_audio_delay_ms": rec_audio_delay,
        }


def encode_ref_image_data_uri(path_str: str) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"找不到参考图文件：{p}")
    ext = p.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/webp" if ext == "webp" else "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_start_payload(cfg: BridgeConfig, *, prompt: str | None = None, ref_image_path: str | None = None) -> dict[str, Any]:
    ref_uri = encode_ref_image_data_uri(cfg.ref_image_path if ref_image_path is None else ref_image_path)
    payload: dict[str, Any] = {
        "type": "start",
        "prompt": cfg.prompt if prompt is None else prompt,
        "input_codec": "mjpeg",
        "output_codec": "mjpeg",
        "output_quality": max(1, min(100, int(cfg.output_quality))),
        "kv_reset_frames": max(0, int(cfg.kv_reset_frames)),
        "use_pe": bool(cfg.use_pe),
        "detection_mode": cfg.detection_mode,
    }
    if ref_uri:
        payload["ref_image"] = ref_uri
    return payload


def build_ingest_ffmpeg_cmd(cfg: BridgeConfig) -> list[str]:
    cmd = [cfg.ffmpeg_bin, "-hide_banner", "-loglevel", "warning"]
    if cfg.benchmark and not cfg.input_source:
        cmd.extend([
            "-re",
            "-f", "lavfi",
            "-i", f"testsrc2=size={cfg.width}x{cfg.height}:rate={cfg.fps}",
            "-frames:v", str(max(8, int(cfg.benchmark_frames))),
        ])
    else:
        if cfg.input_format:
            cmd.extend(["-f", cfg.input_format])
        if cfg.input_source and Path(cfg.input_source).is_file():
            cmd.append("-re")
        cmd.extend(["-i", cfg.input_source])
        if cfg.benchmark and cfg.benchmark_frames > 0:
            cmd.extend(["-frames:v", str(int(cfg.benchmark_frames))])

    vf = f"scale={cfg.width}:{cfg.height}:force_original_aspect_ratio=increase,crop={cfg.width}:{cfg.height},fps={cfg.fps}"
    cmd.extend(["-an", "-vf", vf, "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"])
    return cmd


def _has_audio_stream(source: str, ffmpeg_bin: str = "ffmpeg") -> bool:
    """Probe local files with ffprobe to avoid applying -af adelay to video-only clips."""
    if not source or not Path(source).is_file():
        return True  # Assume live RTMP/RTSP/device inputs carry audio unless --no-audio is passed.
    ffprobe = shutil.which("ffprobe") or str(Path(ffmpeg_bin).with_name("ffprobe" + Path(ffmpeg_bin).suffix))
    if not shutil.which(ffprobe) and not Path(ffprobe).is_file():
        return False
    try:
        res = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", source],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return "audio" in (res.stdout or "")
    except Exception:
        return False


def build_output_ffmpeg_cmd(cfg: BridgeConfig) -> list[str]:
    cmd = [
        cfg.ffmpeg_bin,
        "-hide_banner",
        "-loglevel", "warning",
        "-y",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-framerate", str(cfg.fps),
        "-i", "pipe:0",
    ]
    audio_src = "" if cfg.no_audio else (cfg.audio_input or cfg.input_source)
    has_audio = bool(audio_src) and not (cfg.benchmark and not cfg.input_source) and _has_audio_stream(audio_src, cfg.ffmpeg_bin)
    if has_audio:
        if cfg.input_format and not cfg.audio_input:
            cmd.extend(["-f", cfg.input_format])
        cmd.extend(["-i", audio_src])
        delay_ms = max(0, int(cfg.audio_delay_ms))
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0?"])
        if delay_ms > 0:
            cmd.extend(["-af", f"adelay={delay_ms}|{delay_ms}"])
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-ar", "44100"])
        if Path(cfg.input_source).is_file():
            cmd.append("-shortest")
    else:
        cmd.extend(["-map", "0:v:0", "-an"])

    gop = max(cfg.fps, cfg.fps * 2)
    cmd.extend([
        "-vf", "format=yuv420p",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-tune", "zerolatency",
        "-pix_fmt", "yuv420p",
        "-g", str(gop),
    ])
    out = cfg.output_target
    if out.startswith(("rtmp://", "rtmps://")):
        cmd.extend(["-f", "flv", out])
    else:
        cmd.extend(["-movflags", "+faststart", out])
    return cmd


def extract_jpegs(buffer: bytearray, *, max_buffer_bytes: int = MAX_JPEG_BUFFER_BYTES) -> list[bytes]:
    """Extract complete SOI (FFD8) .. EOI (FFD9) JPEG frames from a streaming byte buffer."""
    frames: list[bytes] = []
    while True:
        start = buffer.find(b"\xff\xd8")
        if start < 0:
            buffer.clear()
            break
        if start > 0:
            del buffer[:start]
        end = buffer.find(b"\xff\xd9", 2)
        if end < 0:
            if len(buffer) > max_buffer_bytes:
                buffer.clear()
            break
        frames.append(bytes(buffer[: end + 2]))
        del buffer[: end + 2]
    return frames


def _start_control_server(
    port: int,
    stats: LatencyStats,
    loop: asyncio.AbstractEventLoop,
    prompt_queue: asyncio.Queue[dict[str, Any]],
    cfg: BridgeConfig,
    cfg_lock: threading.Lock,
) -> ThreadingHTTPServer | None:
    if port <= 0:
        return None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/stats":
                with cfg_lock:
                    cur_prompt = cfg.prompt
                self._send_json(200, {"ok": True, "prompt": cur_prompt, **stats.summary()})
                return
            self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/prompt":
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                self._send_json(400, {"ok": False, "error": "无效的 Content-Length"})
                return
            if length <= 0:
                self._send_json(400, {"ok": False, "error": "请求体不能为空"})
                return
            if length > MAX_CONTROL_BODY_BYTES:
                self._send_json(413, {"ok": False, "error": f"请求体超过上限（{MAX_CONTROL_BODY_BYTES} 字节）"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON 对象格式无效")
                new_prompt = str(body.get("prompt") or "").strip()
                new_ref = body.get("ref_image_path")
                if not new_prompt:
                    raise ValueError("prompt 不能为空")
                with cfg_lock:
                    eff_ref = str(new_ref) if new_ref is not None else cfg.ref_image_path
                    payload = build_start_payload(
                        cfg,
                        prompt=new_prompt,
                        ref_image_path=eff_ref,
                    )
                    cfg.prompt = new_prompt
                    if new_ref is not None:
                        cfg.ref_image_path = str(new_ref)
                loop.call_soon_threadsafe(prompt_queue.put_nowait, payload)
                self._send_json(200, {"ok": True, "prompt": new_prompt})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    threading.Thread(target=server.serve_forever, name="joyai-bridge-ctrl", daemon=True).start()
    return server


def _drain_stderr(stream: Any) -> None:
    """Drain FFmpeg stderr continuously to prevent OS pipe-buffer deadlock."""
    try:
        for raw_line in iter(stream.readline, b""):
            if not raw_line:
                break
            text = raw_line.decode("utf-8", errors="replace").rstrip()
            if text:
                print(f"[FFmpeg] {text}", file=sys.stderr, flush=True)
    except Exception:
        pass
    finally:
        with suppress(Exception):
            stream.close()


async def run_bridge(cfg: BridgeConfig) -> dict[str, Any]:
    import websockets

    if not shutil.which(cfg.ffmpeg_bin):
        raise RuntimeError(f"未找到 FFmpeg 可执行文件：{cfg.ffmpeg_bin}，请先安装 FFmpeg 并加入 PATH。")

    stats = LatencyStats()
    cfg_lock = threading.Lock()
    prompt_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    ctrl = _start_control_server(cfg.control_port, stats, loop, prompt_queue, cfg, cfg_lock)

    ingest_cmd = build_ingest_ffmpeg_cmd(cfg)
    ingest_proc = subprocess.Popen(ingest_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if ingest_proc.stderr is not None:
        threading.Thread(target=_drain_stderr, args=(ingest_proc.stderr,), name="joyai-ingest-stderr", daemon=True).start()

    out_proc: subprocess.Popen[bytes] | None = None
    out_queue: queue.Queue[bytes | None] | None = None
    out_failed = threading.Event()
    out_writer_thread: threading.Thread | None = None
    if cfg.output_target:
        out_cmd = build_output_ffmpeg_cmd(cfg)
        out_proc = subprocess.Popen(out_cmd, stdin=subprocess.PIPE)
        out_queue = queue.Queue(maxsize=OUTPUT_QUEUE_MAXSIZE)

        def _write_output_loop() -> None:
            assert out_proc is not None and out_proc.stdin is not None and out_queue is not None
            try:
                while True:
                    frame = out_queue.get()
                    if frame is None:
                        break
                    out_proc.stdin.write(frame)
                    out_proc.stdin.flush()
            except (BrokenPipeError, OSError):
                out_failed.set()
            finally:
                with suppress(Exception):
                    out_proc.stdin.close()

        out_writer_thread = threading.Thread(target=_write_output_loop, name="joyai-out-writer", daemon=True)
        out_writer_thread.start()

    headers: dict[str, str] = {}
    if cfg.token:
        headers["Authorization"] = f"Bearer {cfg.token}"

    session_id = ""
    session_ready = asyncio.Event()
    recv_closed = asyncio.Event()
    ingest_done = asyncio.Event()

    try:
        async with websockets.connect(
            cfg.ws_url,
            additional_headers=headers,
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        ) as ws:
            await ws.send(json.dumps(build_start_payload(cfg), ensure_ascii=False))

            async def _recv_loop() -> None:
                nonlocal session_id
                pending_meta: dict[str, Any] | None = None
                try:
                    while True:
                        sent, recv, dropped = stats.snapshot_counts()
                        if ingest_done.is_set() and sent > 0 and (recv + dropped) >= sent:
                            break
                        if out_failed.is_set():
                            break
                        wait_s = 2.5 if ingest_done.is_set() else 15.0
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=wait_s)
                        except TimeoutError:
                            if ingest_done.is_set():
                                break
                            continue
                        except Exception:
                            break
                        if isinstance(msg, str):
                            data = json.loads(msg)
                            mtype = data.get("type")
                            if mtype == "started":
                                session_id = str(data.get("session_id") or "")
                                session_ready.set()
                                print(f"[JoyAI] 会话已启动 session_id={session_id}", flush=True)
                            elif mtype == "output_frame":
                                pending_meta = data
                            elif mtype == "flow_drop":
                                stats.add_dropped(int(data.get("count") or 0))
                            elif mtype == "error":
                                print(f"[JoyAI][ERR] {data.get('message')}", file=sys.stderr, flush=True)
                        elif isinstance(msg, bytes):
                            meta = pending_meta or {}
                            pending_meta = None
                            recv_count = stats.record_frame(meta.get("t_capture_ms"), meta.get("server_elapsed"))
                            if out_queue is not None:
                                if out_failed.is_set():
                                    break
                                try:
                                    out_queue.put_nowait(msg)
                                except queue.Full:
                                    with suppress(queue.Empty):
                                        out_queue.get_nowait()
                                    stats.add_dropped(1)
                                    with suppress(queue.Full):
                                        out_queue.put_nowait(msg)
                            if recv_count % 4 == 0 and session_id:
                                await ws.send(json.dumps({"type": "ack", "session_id": session_id, "recv": recv_count}))
                            if recv_count % max(1, cfg.fps * 2) == 0:
                                print(f"[JoyAI][STATS] {json.dumps(stats.summary(), ensure_ascii=False)}", flush=True)
                finally:
                    recv_closed.set()

            async def _send_loop() -> None:
                assert ingest_proc.stdout is not None
                ready_wait = asyncio.create_task(session_ready.wait())
                closed_wait = asyncio.create_task(recv_closed.wait())
                try:
                    done, pending = await asyncio.wait(
                        {ready_wait, closed_wait},
                        timeout=60.0,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    if not session_ready.is_set():
                        if recv_closed.is_set():
                            raise ConnectionError("WebSocket 在会话就绪前已断开。")
                        raise TimeoutError("等待 JoyAI 会话就绪超时（60s）。")
                except BaseException:
                    for task in (ready_wait, closed_wait):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(ready_wait, closed_wait, return_exceptions=True)
                    raise

                buf = bytearray()
                seq = 0
                while not recv_closed.is_set() and not out_failed.is_set():
                    while not prompt_queue.empty():
                        new_start = prompt_queue.get_nowait()
                        await ws.send(json.dumps(new_start, ensure_ascii=False))
                        print(f"[JoyAI] 已热切换提示词：{new_start.get('prompt')}", flush=True)
                    chunk = await asyncio.to_thread(ingest_proc.stdout.read, 65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    for jpg in extract_jpegs(buf):
                        seq += 1
                        stats.set_sent(seq)
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "frame_meta",
                                    "session_id": session_id,
                                    "seq": seq,
                                    "t_capture_ms": time.time() * 1000.0,
                                }
                            )
                        )
                        await ws.send(jpg)
                ingest_done.set()

            recv_task = asyncio.create_task(_recv_loop())
            send_task = asyncio.create_task(_send_loop())
            try:
                done, _pending = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
                if send_task in done:
                    send_exc = send_task.exception() if not send_task.cancelled() else None
                    if send_exc is not None:
                        recv_task.cancel()
                        await asyncio.gather(recv_task, return_exceptions=True)
                        raise send_exc
                    if not recv_task.done():
                        try:
                            await asyncio.wait_for(recv_task, timeout=20.0)
                        except TimeoutError:
                            recv_task.cancel()
                            await asyncio.gather(recv_task, return_exceptions=True)
                else:
                    send_task.cancel()
                    await asyncio.gather(send_task, return_exceptions=True)
                    recv_exc = recv_task.exception() if not recv_task.cancelled() else None
                    if recv_exc is not None:
                        raise recv_exc
            except BaseException:
                for task in (send_task, recv_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(send_task, recv_task, return_exceptions=True)
                raise
    finally:
        if ctrl is not None:
            with suppress(Exception):
                ctrl.shutdown()
            with suppress(Exception):
                ctrl.server_close()
        if out_queue is not None:
            try:
                out_queue.put_nowait(None)
            except queue.Full:
                with suppress(queue.Empty):
                    out_queue.get_nowait()
                with suppress(queue.Full):
                    out_queue.put_nowait(None)
        if out_writer_thread is not None:
            out_writer_thread.join(timeout=5.0)
        if out_proc is not None:
            try:
                if out_proc.stdin and not out_proc.stdin.closed:
                    out_proc.stdin.close()
                out_proc.wait(timeout=10)
            except Exception:
                try:
                    out_proc.terminate()
                    out_proc.wait(timeout=3)
                except Exception:
                    out_proc.kill()
        try:
            ingest_proc.terminate()
            ingest_proc.wait(timeout=5)
        except Exception:
            with suppress(Exception):
                ingest_proc.kill()
        if ingest_proc.stdout is not None:
            with suppress(Exception):
                ingest_proc.stdout.close()
        if ingest_proc.stderr is not None:
            with suppress(Exception):
                ingest_proc.stderr.close()

    final = stats.summary()
    print(f"[JoyAI][FINAL] {json.dumps(final, ensure_ascii=False)}", flush=True)
    return final


def parse_args(argv: list[str] | None = None) -> BridgeConfig:
    p = argparse.ArgumentParser(description="JoyAI-Video-Edit OBS/RTMP 实时推流与音画同步桥接工具")
    p.add_argument("--ws-url", required=True, help="Colab2API V2V WebSocket 地址，如 ws://127.0.0.1:38542/v1/v2v/auto/ws")
    p.add_argument("--token", default=os.environ.get("COLAB_CHANNEL_KEY", ""), help="渠道 Key 或面板 Access Key（可设环境变量 COLAB_CHANNEL_KEY）")
    p.add_argument("--preset", choices=tuple(PRESETS.keys()), default="480p-v", help="分辨率预设：480p-v / 720p-v / 480p-h / 720p-h")
    p.add_argument("--width", type=int, default=0, help="自定义宽度（覆盖 preset）")
    p.add_argument("--height", type=int, default=0, help="自定义高度（覆盖 preset）")
    p.add_argument("--fps", type=int, default=0, help="自定义帧率（覆盖 preset）")
    p.add_argument("--input", dest="input_source", default="", help="输入源（RTMP/RTSP/本地视频/设备名；--benchmark 模式可留空用合成源）")
    p.add_argument("--input-format", default="", help="FFmpeg 输入格式（如 dshow / v4l2 / flv）")
    p.add_argument("--audio-input", default="", help="独立音频输入源（默认复用 --input 的音轨）")
    p.add_argument("--audio-delay-ms", type=int, default=950, help="音频延迟对齐毫秒数（建议按 --benchmark 实测 P50 RTT 设置）")
    p.add_argument("--no-audio", action="store_true", help="禁用音频混流（纯视频输出）")
    p.add_argument("--output", dest="output_target", default="", help="输出目标（如 rtmp://推流地址 或 out.mp4；压测模式可留空）")
    p.add_argument("--prompt", default="把主播衣服换成现代商务西装，背景换成明亮现代直播间。", help="实时换装/换背景指令")
    p.add_argument("--ref-image", dest="ref_image_path", default="", help="可选参考图路径（用于 RV2V 参考图换装/换人）")
    p.add_argument("--quality", type=int, default=85, help="输出 JPEG 质量 1-100（默认 85）")
    p.add_argument("--kv-reset-frames", type=int, default=0, help="每隔 N 帧自动重置 KV 防长播漂移（0 为关闭，如 7200 ≈ 5分钟@24fps）")
    p.add_argument("--use-pe", action="store_true", help="启用服务端 Prompt Enhancement（需服务端配置 PE）")
    p.add_argument("--detection-mode", choices=("off", "face", "full"), default="off", help="在场门控模式：off / face / full")
    p.add_argument("--control-port", type=int, default=8099, help="本地热切换提示词 HTTP 控制端口（0 关闭）")
    p.add_argument("--benchmark", action="store_true", help="压测模式：统计实测 FPS、P50/P95 延迟并给出音频对齐建议")
    p.add_argument("--benchmark-frames", type=int, default=96, help="压测总帧数（默认 96 帧）")
    p.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg 路径")
    ns = p.parse_args(argv)
    pw, ph, pfps = PRESETS[ns.preset]
    return BridgeConfig(
        ws_url=ns.ws_url,
        token=ns.token,
        input_source=ns.input_source,
        input_format=ns.input_format,
        output_target=ns.output_target,
        width=ns.width or pw,
        height=ns.height or ph,
        fps=ns.fps or pfps,
        prompt=ns.prompt,
        ref_image_path=ns.ref_image_path,
        audio_input=ns.audio_input,
        audio_delay_ms=ns.audio_delay_ms,
        no_audio=ns.no_audio,
        output_quality=ns.quality,
        kv_reset_frames=ns.kv_reset_frames,
        use_pe=ns.use_pe,
        detection_mode=ns.detection_mode,
        control_port=ns.control_port,
        benchmark=ns.benchmark,
        benchmark_frames=ns.benchmark_frames,
        ffmpeg_bin=ns.ffmpeg,
    )


def main() -> None:
    cfg = parse_args()
    asyncio.run(run_bridge(cfg))


if __name__ == "__main__":
    main()
