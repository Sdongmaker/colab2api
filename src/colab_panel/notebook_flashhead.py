"""Build the SoulX-FlashHead bootstrap program for a Colab GPU kernel."""

from __future__ import annotations

import json
from textwrap import dedent

from .model_config import ModelProfile
from .notebook_common import DIRECT_TUNNEL_AGENT_PY, IDLE_GUARD_PY, build_monitor_script


def build_flashhead_bootstrap_script(
    *,
    requested_gpu: str,
    idle_minutes: int,
    keep_alive: bool,
    max_concurrency: int = 1,
    tunnel_url: str = "",
    tunnel_token: str = "",
    model_profile: ModelProfile | None = None,
) -> str:
    """Build Colab H100/A100/L4 bootstrap script for SoulX-FlashHead (Pro/Lite) real-time talking-head rendering."""
    profile = model_profile or ModelProfile(
        preset_id="flashhead-pro",
        engine="flashhead",
        alias="flashhead-pro",
        repo="Soul-AILab/SoulX-FlashHead-1_3B",
        laya_models="pro",
    )
    model_type = "lite" if str(profile.laya_models or "").lower() == "lite" else "pro"
    parallel = max(1, int(max_concurrency))
    ckpt_repo = profile.repo or "Soul-AILab/SoulX-FlashHead-1_3B"
    monitor_inline = build_monitor_script()

    avatar_server_py = dedent(f"""
import asyncio
import base64
import binascii
from collections import deque
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

ROOT = Path(os.environ["QWEN_DIR"])
REPO_DIR = ROOT / "SoulX-FlashHead"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
# SoulX-FlashHead opens "flash_head/configs/infer_params.yaml" via relative path at import time.
os.chdir(str(REPO_DIR))

# Python 3.13 / single-GPU compatibility shims:
# 1) mediapipe lacks Python 3.13 wheels on Colab; facecrop imports it at top-level even when use_face_crop=False.
if importlib.util.find_spec("mediapipe") is None and "mediapipe" not in sys.modules:
    sys.modules["mediapipe"] = types.ModuleType("mediapipe")
if importlib.util.find_spec("pyloudnorm") is None and "pyloudnorm" not in sys.modules:
    sys.modules["pyloudnorm"] = types.ModuleType("pyloudnorm")

# 2) xfuser is only used when world_size > 1 (USP multi-GPU); stub top-level imports for single-GPU workers.
if importlib.util.find_spec("xfuser") is None and "xfuser" not in sys.modules:
    _xf = types.ModuleType("xfuser")
    _xf_core = types.ModuleType("xfuser.core")
    _xf_dist = types.ModuleType("xfuser.core.distributed")
    _xf_dist.get_sequence_parallel_rank = lambda: 0
    _xf_dist.get_sequence_parallel_world_size = lambda: 1
    _xf_dist.get_sp_group = lambda: None
    _xf_attn = types.ModuleType("xfuser.core.long_ctx_attention")
    _xf_attn.xFuserLongContextAttention = object
    sys.modules["xfuser"] = _xf
    sys.modules["xfuser.core"] = _xf_core
    sys.modules["xfuser.core.distributed"] = _xf_dist
    sys.modules["xfuser.core.long_ctx_attention"] = _xf_attn

KEY = os.environ["QWEN_API_KEY"]
MODEL_TYPE = {model_type!r}
CKPT_DIR = str(ROOT / "models" / "SoulX-FlashHead-1_3B")
WAV2VEC_DIR = str(ROOT / "models" / "wav2vec2-base-960h")
AVATARS_DIR = ROOT / "avatars"
AVATARS_DIR.mkdir(parents=True, exist_ok=True)

import flash_head.src.pipeline.flash_head_pipeline as _fhp

_cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
# Avoid importing vllm._custom_ops unless vllm is installed on Ada/Hopper (sm_89+), and skip multi-minute max-autotune / WanVAE Triton autotune hangs on non-H100.
_fhp.USE_FP8_GEMM = bool(importlib.util.find_spec("vllm") is not None and _cap >= (8, 9))
_fhp.COMPILE_MODEL = False
_fhp.COMPILE_VAE = False
_fhp.USE_FP16_VAE_ACCUM = bool(_cap >= (9, 0))

if _cap[0] < 8:
    # Turing (e.g. Tesla T4 sm_75) has native FP16 Tensor Cores rather than BF16.
    _orig_fh_init = _fhp.FlashHeadPipeline.__init__

    def _patched_fh_init(self, *args, **kwargs):
        kwargs.setdefault("param_dtype", torch.float16)
        return _orig_fh_init(self, *args, **kwargs)

    _fhp.FlashHeadPipeline.__init__ = _patched_fh_init

from flash_head.inference import (
    get_audio_embedding,
    get_base_data,
    get_infer_params,
    get_pipeline,
    run_pipeline,
)

_pipe_lock = threading.Lock()
pipeline = get_pipeline(world_size=1, ckpt_dir=CKPT_DIR, model_type=MODEL_TYPE, wav2vec_dir=WAV2VEC_DIR)

# Transformers 4.50+/5.x moved Wav2Vec2 hidden_states collection to @check_model_inputs hooks on PreTrainedModel.forward,
# which SoulX-FlashHead's custom Wav2Vec2Model.forward override lacks (leaving embeddings.hidden_states as None).
_orig_ae_fwd = pipeline.audio_encoder.forward


def _compat_ae_fwd(*args, **kwargs):
    want_hs = bool(kwargs.get("output_hidden_states", False))
    captured = []
    handles = []
    if want_hs:
        for _lyr in pipeline.audio_encoder.encoder.layers:
            handles.append(
                _lyr.register_forward_hook(
                    lambda _m, _inp, out: captured.append(out[0] if isinstance(out, tuple) else out)
                )
            )
    try:
        res = _orig_ae_fwd(*args, **kwargs)
    finally:
        for _h in handles:
            _h.remove()
    if want_hs and getattr(res, "hidden_states", None) is None and captured:
        res.hidden_states = (captured[0], *captured)
    return res


pipeline.audio_encoder.forward = _compat_ae_fwd
_avatar_cache: dict[str, dict] = {{}}

app = FastAPI(title="Colab2API SoulX-FlashHead Worker")


def _check_key(req: Request) -> None:
    if req.headers.get("Authorization", "") != f"Bearer {{KEY}}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _prepare_avatar_entry(avatar_id: str, img_bytes: bytes, use_face_crop: bool = False) -> Path:
    safe_id = "".join(c if (c.isalnum() or c in "-_") else "_" for c in avatar_id) or "default"
    img_path = AVATARS_DIR / f"{{safe_id}}.png"
    img_path.write_bytes(img_bytes)
    with _pipe_lock:
        get_base_data(
            pipeline,
            cond_image_path_or_dir=str(img_path),
            base_seed=42,
            use_face_crop=use_face_crop,
        )
        person_key = pipeline.person_name
        _avatar_cache[avatar_id] = {{
            "path": img_path,
            "person_name": person_key,
            "cond_tensor": pipeline.cond_image_tensor_dict[person_key].clone(),
            "ref_latent": pipeline.ref_img_latent_dict[person_key].clone(),
        }}
    return img_path


@app.get("/health")
def health():
    return {{
        "status": "ok",
        "model_type": MODEL_TYPE,
        "dtype": str(pipeline.param_dtype),
        "compute_capability": list(_cap),
        "cached_avatars": list(_avatar_cache.keys()),
    }}


@app.post("/v1/avatar/prepare")
async def prepare_avatar(req: Request):
    _check_key(req)
    body = await req.json()
    img_b64 = body.get("image_b64") or ""
    if not img_b64:
        raise HTTPException(status_code=400, detail="Missing image_b64")
    try:
        raw = base64.b64decode(img_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 in 'image_b64'") from exc
    aid = str(body.get("avatar_id") or hashlib.sha256(raw).hexdigest()[:16])
    use_crop = bool(body.get("use_face_crop", False))
    p = await asyncio.to_thread(_prepare_avatar_entry, aid, raw, use_crop)
    return {{"ok": True, "avatar_id": aid, "path": str(p), "model_type": MODEL_TYPE}}


def _decode_audio(raw_audio: bytes, input_sr: int = 16000) -> tuple[np.ndarray, int, np.ndarray]:
    if raw_audio[:4] == b"RIFF":
        arr, sr = sf.read(io.BytesIO(raw_audio), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
    else:
        arr = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32) / 32768.0
        sr = input_sr
    orig_arr = arr.astype(np.float32)
    if sr != 16000 and orig_arr.size > 0:
        import librosa
        arr_16k = librosa.resample(orig_arr, orig_sr=sr, target_sr=16000).astype(np.float32)
    else:
        arr_16k = orig_arr
    return orig_arr, int(sr), arr_16k


_CACHED_VCODEC: list[str] | None = None


def _pick_vcodec() -> list[str]:
    global _CACHED_VCODEC
    if _CACHED_VCODEC is not None:
        return _CACHED_VCODEC
    # Probe h264_nvenc once on startup; avoid wasting ~0.5s failing on every single render in containers without libnvidia-encode.
    try:
        probe = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
                "-c:v", "h264_nvenc", "-preset", "p1", "-f", "null", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=6,
        )
        if probe.returncode == 0:
            _CACHED_VCODEC = ["-c:v", "h264_nvenc", "-preset", "p1", "-b:v", "4M"]
            return _CACHED_VCODEC
    except Exception:
        pass
    _CACHED_VCODEC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    return _CACHED_VCODEC


def _encode_frames_to_mp4(frames_rgb: list[np.ndarray], audio_arr: np.ndarray, audio_sr: int, fps: int) -> bytes:
    if not frames_rgb:
        return b""
    h, w = frames_rgb[0].shape[:2]
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    vcodec = _pick_vcodec()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        wav_p = td_p / "a.wav"
        out_p = td_p / "out.mp4"
        sf.write(str(wav_p), audio_arr, audio_sr, format="WAV", subtype="PCM_16")
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{{w2}}x{{h2}}", "-r", str(fps), "-i", "pipe:0",
            "-i", str(wav_p),
            *vcodec, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(out_p),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in frames_rgb:
                arr = np.asarray(fr, dtype=np.uint8)
                if arr.shape[0] != h2 or arr.shape[1] != w2:
                    arr = arr[:h2, :w2]
                proc.stdin.write(arr.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        if proc.wait() == 0 and out_p.exists() and out_p.stat().st_size > 0:
            return out_p.read_bytes()
    return b""


@app.post("/v1/audio/speech")
async def proxy_sidecar_tts(req: Request):
    \"\"\"Proxy /v1/audio/speech to co-located high-speed VoxCPM2 sidecar on 127.0.0.1:18081 when running on H100.\"\"\"
    _check_key(req)
    body = await req.body()
    import requests as _rq

    def _open_sidecar():
        return _rq.post(
            "http://127.0.0.1:18081/v1/audio/speech",
            data=body,
            headers={{"Authorization": f"Bearer {{KEY}}", "Content-Type": "application/json"}},
            stream=True,
            timeout=(5, 120),
        )

    try:
        upstream = await asyncio.to_thread(_open_sidecar)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Co-located TTS sidecar unavailable: {{exc}}")
    if not upstream.ok:
        content = await asyncio.to_thread(lambda: upstream.content)
        upstream.close()
        return Response(content=content, status_code=upstream.status_code, media_type="application/json")
    resp_hdrs = {{
        "X-Sample-Rate": upstream.headers.get("X-Sample-Rate", "48000"),
    }}
    ct = upstream.headers.get("Content-Type", "audio/pcm")

    def _stream():
        try:
            for ch in upstream.iter_content(chunk_size=16384):
                if ch:
                    yield ch
        finally:
            upstream.close()

    return StreamingResponse(_stream(), media_type=ct, headers=resp_hdrs)


def _render_avatar_sync(
    meta: dict, raw_audio: bytes
) -> tuple[str, int, float, list[np.ndarray] | bytes]:
    avatar_id = str(meta.get("avatar_id") or "default")
    if avatar_id not in _avatar_cache:
        img_b64 = meta.get("image_b64")
        if not img_b64:
            raise HTTPException(status_code=404, detail=f"Avatar '{{avatar_id}}' not prepared; call /v1/avatar/prepare or pass image_b64.")
        try:
            img_raw = base64.b64decode(img_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 in 'image_b64'") from exc
        _prepare_avatar_entry(avatar_id, img_raw, use_face_crop=bool(meta.get("use_face_crop", False)))

    entry = _avatar_cache[avatar_id]
    input_sr = int(meta.get("sample_rate") or 16000)
    out_fmt = str(meta.get("output_format") or "mp4").lower()
    seed = int(meta.get("seed") or 42)
    orig_audio, orig_sr, audio_16k = _decode_audio(raw_audio, input_sr=input_sr)
    if audio_16k.size == 0:
        raise HTTPException(status_code=400, detail="Decoded audio has 0 samples")

    t0 = time.monotonic()
    frames_np: list[np.ndarray] = []
    with _pipe_lock:
        infer_params = get_infer_params()
        sr_16k = int(infer_params["sample_rate"])
        tgt_fps = int(infer_params["tgt_fps"])
        cached_dur = int(infer_params["cached_audio_duration"])
        frame_num = int(infer_params["frame_num"])
        motion_frames_num = int(infer_params["motion_frames_num"])
        slice_len = frame_num - motion_frames_num
        slice_samples = slice_len * sr_16k // tgt_fps
        target_frame_count = max(1, int(round(len(audio_16k) * tgt_fps / sr_16k)))

        # Bind this avatar's pre-encoded latents cleanly (supports multi-room outfits sharing one GPU without bleed).
        pipeline.original_color_reference = entry["cond_tensor"]
        pipeline.ref_img_latent = entry["ref_latent"]
        pipeline.latent_motion_frames = entry["ref_latent"][:, :1].clone()
        pipeline.generator = torch.Generator(device=pipeline.device).manual_seed(seed)

        padded_16k = audio_16k
        rem = len(padded_16k) % slice_samples
        if rem > 0 or len(padded_16k) == 0:
            pad_len = slice_samples - rem if rem > 0 else slice_samples
            padded_16k = np.concatenate([padded_16k, np.zeros(pad_len, dtype=np.float32)])

        cached_len = sr_16k * cached_dur
        audio_end_idx = cached_dur * tgt_fps
        audio_start_idx = audio_end_idx - frame_num
        audio_dq = deque([0.0] * cached_len, maxlen=cached_len)

        for speech_slice in padded_16k.reshape(-1, slice_samples):
            audio_dq.extend(speech_slice.tolist())
            audio_emb = get_audio_embedding(
                pipeline,
                np.asarray(audio_dq, dtype=np.float32),
                audio_start_idx,
                audio_end_idx,
            )
            chunk_video = run_pipeline(pipeline, audio_emb)
            chunk_np = chunk_video[motion_frames_num:].detach().cpu().numpy().astype(np.uint8)
            for idx in range(chunk_np.shape[0]):
                frames_np.append(chunk_np[idx])
                if len(frames_np) >= target_frame_count:
                    break
            if len(frames_np) >= target_frame_count:
                break

    fps = int(meta.get("fps") or tgt_fps)
    elapsed = max(0.001, time.monotonic() - t0)
    eff_fps = round(len(frames_np) / elapsed, 1)
    if out_fmt == "frame_stream":
        return out_fmt, fps, eff_fps, frames_np
    mp4_bytes = _encode_frames_to_mp4(frames_np, orig_audio, orig_sr, fps=fps)
    return out_fmt, fps, eff_fps, mp4_bytes


@app.post("/v1/avatar/render")
async def render_avatar(req: Request):
    _check_key(req)
    meta_b64 = req.headers.get("X-Avatar-Meta", "")
    if meta_b64:
        try:
            meta = json.loads(base64.b64decode(meta_b64).decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid X-Avatar-Meta header") from exc
    else:
        meta = {{}}
    raw_audio = await req.body()
    if not raw_audio:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    out_fmt, fps, eff_fps, payload = await asyncio.to_thread(_render_avatar_sync, meta, raw_audio)

    if out_fmt == "frame_stream":
        frames_np = payload
        def _iter_jpegs():
            for idx, fr in enumerate(frames_np):
                bgr = cv2.cvtColor(np.asarray(fr, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if ok:
                    jb = enc.tobytes()
                    yield len(jb).to_bytes(4, "big") + idx.to_bytes(4, "big") + jb

        return StreamingResponse(
            _iter_jpegs(),
            media_type="application/x-flashhead-frames",
            headers={{"X-Avatar-FPS": str(fps), "X-Render-FPS": str(eff_fps), "X-Avatar-Format": "frame_stream"}},
        )

    return Response(
        content=payload,
        media_type="video/mp4",
        headers={{"X-Avatar-FPS": str(fps), "X-Render-FPS": str(eff_fps), "X-Avatar-Format": "mp4"}},
    )
""").lstrip()

    server_literal = json.dumps(avatar_server_py)
    return dedent(f"""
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

root = Path("/content/flashhead-serve")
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
(root / "avatar_server.py").write_text({server_literal}, encoding="utf-8")

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
env = {{
    **os.environ,
    "QWEN_DIR": str(root),
    "QWEN_KEY_FILE": str(key_file),
    "QWEN_API_KEY": local_key,
    "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor_cache"),
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
}}
if {model_type!r} == "pro":
    env["FLASHHEAD_LOSSY_ACCEL"] = "1"


def model_is_ready(headers=None):
    try:
        return requests.get(local_base + "/health", headers=headers or {{}}, timeout=3).ok
    except requests.RequestException:
        return False


def ensure_flashhead_server():
    global qwen_process
    headers = {{"Authorization": "Bearer " + local_key}}
    if model_is_ready(headers):
        return headers

    print("COLABPANEL_STAGE preparing", flush=True)
    repo_dir = root / "SoulX-FlashHead"
    if not (repo_dir / "flash_head").exists():
        print("正在拉取 SoulX-FlashHead 源码…", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Soul-AILab/SoulX-FlashHead.git", str(repo_dir)], check=True)
    try:
        import loguru as _lg  # noqa: F401
        import diffusers as _df  # noqa: F401
        import pyloudnorm as _pln  # noqa: F401
    except ImportError:
        print("正在安装实时口型渲染 Python 运行时依赖…", flush=True)
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-q", "-U",
            "huggingface_hub", "fastapi", "uvicorn", "soundfile", "librosa",
            "einops", "easydict", "ftfy", "opencv-python-headless", "loguru",
            "pyloudnorm", "pyyaml", "imageio", "imageio-ffmpeg", "scikit-image",
            "diffusers", "accelerate",
        ], check=True)

    ckpt_dir = root / "models" / "SoulX-FlashHead-1_3B"
    w2v_dir = root / "models" / "wav2vec2-base-960h"
    _needed_sub = "Model_Lite/diffusion_pytorch_model.safetensors" if {model_type!r} == "lite" else "Model_Pro/diffusion_pytorch_model.safetensors"
    _allow = ["Model_Lite/*", "VAE_LTX/*", "*.json"] if {model_type!r} == "lite" else ["Model_Pro/*", "VAE_Wan/*", "*.json"]
    if not (ckpt_dir / _needed_sub).exists() or not (w2v_dir / "config.json").exists():
        print(f"正在按需高速拉取 {ckpt_repo} ({model_type}) 与 wav2vec2 权重…", flush=True)
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id={ckpt_repo!r}, local_dir=str(ckpt_dir), allow_patterns=_allow)
        snapshot_download(
            repo_id="facebook/wav2vec2-base-960h",
            local_dir=str(w2v_dir),
            ignore_patterns=["*.h5", "*.msgpack", "*.ot"],
        )

    _prev = globals().get("qwen_process")
    if _prev is not None and _prev.poll() is None:
        _prev.terminate()
        try:
            _prev.wait(timeout=8)
        except Exception:
            _prev.kill()
    subprocess.run(["pkill", "-f", "avatar_server:app"], check=False)
    time.sleep(0.5)

    print("COLABPANEL_STAGE loading", flush=True)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 18080)) == 0:
            raise RuntimeError("18080 端口已被占用，请检查 server.log。")

    cmd = [sys.executable, "-m", "uvicorn", "avatar_server:app", "--app-dir", str(root), "--host", "127.0.0.1", "--port", "18080"]
    with log_path.open("wb") as log:
        qwen_process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        if qwen_process.poll() is not None:
            print(log_path.read_text(errors="replace")[-3500:].replace(local_key, "[已隐藏]"), flush=True)
            raise RuntimeError("FlashHead 服务启动失败，请查看上方日志。")
        if model_is_ready(headers):
            return headers
        time.sleep(1.5)
    raise TimeoutError("FlashHead 加载超过 20 分钟。")


{DIRECT_TUNNEL_AGENT_PY}

print("COLABPANEL_POLICY " + json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
with qwen_idle.activity():
    _hdrs = ensure_flashhead_server()
    _h = requests.get(local_base + "/health", headers=_hdrs, timeout=10).json()
    print("COLABPANEL_REPLY " + json.dumps({{"reply": f"SoulX-FlashHead ({{_h.get('model_type')}}) 渲染服务就绪"}}, ensure_ascii=False), flush=True)

if {tunnel_url!r} and {tunnel_token!r}:
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel={parallel!r}, gpu_name=hardware, local_bases=[local_base])
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()
