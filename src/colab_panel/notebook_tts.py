"""Build the VoxCPM2 speech synthesis bootstrap program for a Colab GPU kernel."""

from __future__ import annotations

import json
from textwrap import dedent

from .model_config import ModelProfile
from .notebook_common import DIRECT_TUNNEL_AGENT_PY, IDLE_GUARD_PY, build_monitor_script


def build_tts_bootstrap_script(
    *,
    requested_gpu: str,
    idle_minutes: int,
    keep_alive: bool,
    max_concurrency: int = 4,
    tunnel_url: str = "",
    tunnel_token: str = "",
    model_profile: ModelProfile | None = None,
) -> str:
    """Build Colab GPU bootstrap script for OpenBMB VoxCPM2 streaming multilingual voice-cloning TTS."""
    profile = model_profile or ModelProfile(preset_id="voxcpm2-2b", engine="tts", alias="voxcpm2", repo="openbmb/VoxCPM2")
    parallel = max(1, int(max_concurrency))
    repo_id = profile.repo or "openbmb/VoxCPM2"
    monitor_inline = build_monitor_script()

    tts_server_py = dedent(f"""
import asyncio
import base64
import binascii
import hashlib
import io
import os
import re
import threading
from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

KEY = os.environ["QWEN_API_KEY"]
REPO_ID = {repo_id!r}
VOICES_DIR = (Path(os.environ["QWEN_DIR"]) / "voices").resolve()
VOICES_DIR.mkdir(parents=True, exist_ok=True)
_SAFE_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{{1,64}}$")

from voxcpm import VoxCPM

_model_lock = threading.Lock()
model = VoxCPM.from_pretrained(REPO_ID, load_denoiser=False)
NATIVE_SR = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000) or 48000)

app = FastAPI(title="Colab2API VoxCPM2 TTS Worker")


def _check_key(req: Request) -> None:
    auth = req.headers.get("Authorization", "")
    if auth != f"Bearer {{KEY}}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _resample_f32(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if target_sr <= 0 or target_sr == orig_sr or wav.size == 0:
        return wav
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(orig_sr, target_sr)
        return resample_poly(wav, target_sr // g, orig_sr // g).astype(np.float32)
    except Exception:
        new_len = max(1, int(round(wav.shape[0] * (target_sr / float(orig_sr)))))
        x_old = np.linspace(0.0, 1.0, num=wav.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, wav).astype(np.float32)


def _resolve_ref_wav(body: dict) -> tuple[str | None, str | None]:
    prompt_text = (body.get("prompt_text") or "").strip() or None
    ref_b64 = body.get("reference_audio_b64")
    voice_id = str(body.get("voice_id") or "").strip()
    if voice_id and not _SAFE_VOICE_ID_RE.fullmatch(voice_id):
        raise HTTPException(status_code=400, detail="Invalid 'voice_id' (allowed: [A-Za-z0-9_-]{{1,64}}).")
    if isinstance(ref_b64, str) and ref_b64.strip():
        try:
            raw = base64.b64decode(ref_b64.strip(), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 in 'reference_audio_b64'.") from exc
        vid = voice_id or hashlib.sha256(raw).hexdigest()[:16]
        vpath = (VOICES_DIR / f"{{vid}}.wav").resolve()
        if vpath.parent != VOICES_DIR:
            raise HTTPException(status_code=400, detail="Invalid 'voice_id'.")
        if not vpath.exists():
            vpath.write_bytes(raw)
        return str(vpath), prompt_text
    if voice_id:
        vpath = (VOICES_DIR / f"{{voice_id}}.wav").resolve()
        if vpath.parent != VOICES_DIR:
            raise HTTPException(status_code=400, detail="Invalid 'voice_id'.")
        if vpath.exists():
            return str(vpath), prompt_text
    return None, None


def _synthesize_wav_bytes(gen_kwargs: dict, target_sr: int) -> bytes:
    with _model_lock:
        pieces = [np.asarray(c, dtype=np.float32).reshape(-1) for c in model.generate_streaming(**gen_kwargs)]
    full = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    full = _resample_f32(full, NATIVE_SR, target_sr)
    buf = io.BytesIO()
    sf.write(buf, full, target_sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@app.get("/health")
def health():
    return {{"status": "ok", "model": REPO_ID, "sample_rate": NATIVE_SR}}


@app.post("/v1/audio/speech")
async def speech(req: Request):
    _check_key(req)
    body = await req.json()
    text = str(body.get("input") or body.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'input' text.")
    fmt = str(body.get("response_format") or "pcm").lower()
    target_sr = int(body.get("sample_rate") or NATIVE_SR)
    cfg_val = float(body.get("cfg_value") or 2.0)
    steps = int(body.get("inference_timesteps") or 10)
    ref_path, prompt_text = await asyncio.to_thread(_resolve_ref_wav, body)

    gen_kwargs = {{"text": text, "cfg_value": cfg_val, "inference_timesteps": steps}}
    if ref_path:
        gen_kwargs["reference_wav_path"] = ref_path
        if prompt_text:
            gen_kwargs["prompt_wav_path"] = ref_path
            gen_kwargs["prompt_text"] = prompt_text

    if fmt == "wav":
        wav_bytes = await asyncio.to_thread(_synthesize_wav_bytes, gen_kwargs, target_sr)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={{"X-Sample-Rate": str(target_sr)}},
        )

    def _iter_pcm():
        with _model_lock:
            for chunk in model.generate_streaming(**gen_kwargs):
                arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                arr = _resample_f32(arr, NATIVE_SR, target_sr)
                pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype("<i2")
                yield pcm16.tobytes()

    return StreamingResponse(
        _iter_pcm(),
        media_type="audio/pcm",
        headers={{"X-Sample-Rate": str(target_sr)}},
    )
""").lstrip()

    server_literal = json.dumps(tts_server_py)
    return dedent(f"""
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
import requests

requested_gpu = {requested_gpu!r}
idle_minutes = {int(idle_minutes)!r}
keep_alive_enabled = {bool(keep_alive)!r}

{IDLE_GUARD_PY}

if globals().get("qwen_idle") is None:
    qwen_idle = IdleRelease(idle_minutes * 60, runtime.unassign, keep_alive=keep_alive_enabled)
else:
    qwen_idle.configure(idle_minutes * 60, keep_alive=keep_alive_enabled)

root = Path("/content/voxcpm2-serve")
root.mkdir(exist_ok=True, parents=True)
if not shutil.which("nvidia-smi"):
    raise RuntimeError("当前运行时没有 NVIDIA GPU。请重新选择 GPU 后启动。")
hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
print("COLABPANEL_HARDWARE " + hardware, flush=True)

key_file = root / "upstream.key"
if not key_file.exists() or not key_file.read_text(encoding="utf-8").strip():
    key_file.write_text(secrets.token_urlsafe(24) + "\\n", encoding="utf-8")
local_key = key_file.read_text(encoding="utf-8").strip().splitlines()[0]
local_base = "http://127.0.0.1:18080"
log_path = root / "server.log"
server_py_path = root / "tts_server.py"
server_py_path.write_text({server_literal}, encoding="utf-8")

env = {{
    **os.environ,
    "QWEN_DIR": str(root),
    "QWEN_KEY_FILE": str(key_file),
    "QWEN_API_KEY": local_key,
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
}}


def model_is_ready(headers=None):
    try:
        return requests.get(local_base + "/health", headers=headers or {{}}, timeout=3).ok
    except requests.RequestException:
        return False


def ensure_tts_server():
    global qwen_process
    headers = {{"Authorization": "Bearer " + local_key}}
    if model_is_ready(headers):
        return headers
    print("COLABPANEL_STAGE preparing", flush=True)
    if importlib.util.find_spec("voxcpm") is None:
        print("正在安装 voxcpm 流式语音克隆引擎…", flush=True)
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "voxcpm", "soundfile", "scipy", "fastapi", "uvicorn"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            print((proc.stdout or "")[-2500:], flush=True)
            raise RuntimeError("voxcpm 安装失败，请查看上方日志。")

    _prev = globals().get("qwen_process")
    if _prev is not None and _prev.poll() is None:
        _prev.terminate()
        try:
            _prev.wait(timeout=8)
        except Exception:
            _prev.kill()
    subprocess.run(["pkill", "-f", "tts_server:app"], check=False)
    time.sleep(0.5)

    print("COLABPANEL_STAGE loading", flush=True)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 18080)) == 0:
            raise RuntimeError("18080 端口已被占用，请检查 server.log。")

    cmd = [sys.executable, "-m", "uvicorn", "tts_server:app", "--app-dir", str(root), "--host", "127.0.0.1", "--port", "18080"]
    with log_path.open("wb") as log:
        qwen_process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if qwen_process.poll() is not None:
            print(log_path.read_text(errors="replace")[-3500:].replace(local_key, "[已隐藏]"), flush=True)
            raise RuntimeError("服务启动失败，请查看上方日志。")
        if model_is_ready(headers):
            return headers
        time.sleep(1.0)
    raise TimeoutError("VoxCPM2 加载超过 15 分钟。")


{DIRECT_TUNNEL_AGENT_PY}

print("COLABPANEL_POLICY " + json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
with qwen_idle.activity():
    _hdrs = ensure_tts_server()
    _r = requests.post(
        local_base + "/v1/audio/speech",
        headers=_hdrs,
        json={{"input": "你好，语音服务已就绪。", "response_format": "pcm", "sample_rate": 16000}},
        timeout=(5, 120),
    )
    _r.raise_for_status()
    print("COLABPANEL_REPLY " + json.dumps({{"reply": f"VoxCPM2 自检通过（生成 {{len(_r.content)}} 字节 PCM 音频）"}}, ensure_ascii=False), flush=True)

if {tunnel_url!r} and {tunnel_token!r}:
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel={parallel!r}, gpu_name=hardware, local_bases=[local_base])
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()
