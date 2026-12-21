"""Build the JoyAI-Video-Edit real-time streaming V2V bootstrap program for a Colab H100/G4 kernel."""

from __future__ import annotations

import re
from textwrap import dedent

from .model_config import ModelProfile
from .notebook_common import DIRECT_TUNNEL_AGENT_PY, IDLE_GUARD_PY, build_monitor_script


def parse_joyai_spec(spec: str | None) -> tuple[int, int, int, str]:
    """Parse profile.laya_models spec like '480x840@24,pe=none' or '720x1248@20,pe=api'."""
    raw = str(spec or "").strip()
    width, height, fps, pe_backend = 480, 840, 24, "none"
    m_res = re.search(r"(\d{3,4})x(\d{3,4})(?:@(\d{1,2}))?", raw)
    if m_res:
        width = max(256, min(1920, int(m_res.group(1))))
        height = max(256, min(1920, int(m_res.group(2))))
        if m_res.group(3):
            fps = max(8, min(30, int(m_res.group(3))))
    m_pe = re.search(r"pe=(none|api)", raw, flags=re.IGNORECASE)
    if m_pe:
        pe_backend = m_pe.group(1).lower()
    return width, height, fps, pe_backend


def build_joyai_bootstrap_script(
    *,
    requested_gpu: str,
    idle_minutes: int,
    keep_alive: bool,
    max_concurrency: int = 1,
    bin_cache_url: str = "",
    bin_cache_token: str = "",
    tunnel_url: str = "",
    tunnel_token: str = "",
    model_profile: ModelProfile | None = None,
) -> str:
    """Build self-contained Colab H100/G4 bootstrap script for JoyAI-Video-Edit v1.1 streaming V2V."""
    profile = model_profile or ModelProfile(
        preset_id="joyai-v2v-480p",
        engine="joyai",
        alias="joyai-v2v-480p",
        repo="jdopensource/JoyAI-Video-Edit",
        laya_models="480x840@24,pe=none",
    )
    width, height, fps, pe_backend = parse_joyai_spec(profile.laya_models)
    ckpt_repo = profile.repo or "jdopensource/JoyAI-Video-Edit"
    dit_rel = "dit/joyai_video_edit_dit_1101_face++.pth"
    monitor_inline = build_monitor_script()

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
import tarfile
import time
import requests

requested_gpu = {requested_gpu!r}
idle_minutes = {int(idle_minutes)!r}
keep_alive_enabled = {bool(keep_alive)!r}
joyai_width = {int(width)!r}
joyai_height = {int(height)!r}
joyai_fps = {int(fps)!r}
joyai_pe_backend = {pe_backend!r}
joyai_repo = {ckpt_repo!r}
joyai_dit_rel = {dit_rel!r}
bin_cache_url = {bin_cache_url!r}
bin_cache_token = {bin_cache_token!r}

{IDLE_GUARD_PY}

if globals().get("qwen_idle") is None:
    qwen_idle = IdleRelease(idle_minutes * 60, runtime.unassign, keep_alive=keep_alive_enabled)
else:
    qwen_idle.configure(idle_minutes * 60, keep_alive=keep_alive_enabled)

if not shutil.which("nvidia-smi"):
    raise RuntimeError("当前运行时没有 NVIDIA GPU。请重新选择 H100 或 G4 后启动。")
hardware = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True,
).strip()
print("COLABPANEL_HARDWARE " + hardware, flush=True)
if requested_gpu in ("A100", "H100", "L4", "T4") and requested_gpu not in hardware:
    raise RuntimeError(f"当前运行时为 {{hardware}}，与所选 {{requested_gpu}} 不同。请检查现有会话。")

try:
    vram_mib = int(float(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]))
except Exception:
    vram_mib = 0

try:
    compute_cap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0].replace(".", "").strip()
except Exception:
    compute_cap = "90"
if not compute_cap.isascii() or not compute_cap.isdigit():
    compute_cap = "90"

if vram_mib > 0 and vram_mib < 28000:
    raise RuntimeError(f"JoyAI-Video-Edit 至少需要 32GB+ 显存（推荐 H100 80GB / G4 96GB），当前仅 {{vram_mib}} MiB。")

root = Path("/content/joyai-v2v")
root.mkdir(parents=True, exist_ok=True)
free_gib = shutil.disk_usage(root).free / 2**30
print(
    f"部署引擎：JoyAI-Video-Edit v1.1（{{joyai_width}}x{{joyai_height}}@{{joyai_fps}}fps · PE={{joyai_pe_backend}} · 显存 {{vram_mib}} MiB · sm_{{compute_cap}}）· 本地磁盘可用 {{free_gib:.1f}} GiB",
    flush=True,
)
if free_gib < 60.0:
    raise RuntimeError(f"磁盘可用空间不足（当前 {{free_gib:.1f}} GiB，JoyAI 权重+缓存需至少 60 GiB）。")

key_file = root / "upstream.key"
if not key_file.exists() or not key_file.read_text(encoding="utf-8").strip():
    key_file.write_text(secrets.token_urlsafe(24) + "\\n", encoding="utf-8")
local_key = key_file.read_text(encoding="utf-8").strip().splitlines()[0]
local_base = "http://127.0.0.1:18080"
log_path = root / "server.log"

low_vram_flag = "0" if vram_mib >= 60000 else "1"
cache_root = root / "cache" / f"sm_{{compute_cap}}"
cache_root.mkdir(parents=True, exist_ok=True)

env = {{
    **os.environ,
    "QWEN_DIR": str(root),
    "QWEN_KEY_FILE": str(key_file),
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
    "TRITON_CACHE_DIR": str(cache_root / "triton"),
    "CUDA_CACHE_PATH": str(cache_root / "nv_compute"),
    "JOYOMNI_CACHE_ROOT": str(cache_root),
    "JOYOMNI_FP8_IMG": "1",
    "JOYOMNI_FP8_TXT": "1",
    "JOYOMNI_CUDA_GRAPH": "1",
    "JOYOMNI_FA4_ATTN": "0",
    "JOYOMNI_SAGE_ATTN": "0",
    "JOYOMNI_FP8_FAST_ACCUM": "0",
    "JOYOMNI_LOW_VRAM": low_vram_flag,
    "JOYOMNI_PE_BACKEND": joyai_pe_backend,
    "JOYOMNI_WIDTH": str(joyai_width),
    "JOYOMNI_HEIGHT": str(joyai_height),
    "JOYOMNI_FPS": str(joyai_fps),
}}


def model_is_ready(headers=None):
    try:
        return requests.get(local_base + "/health", headers=headers or {{}}, timeout=3).ok
    except requests.RequestException:
        return False


def _safe_extract_tar(tgz_path, dest_dir):
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz_path, "r:gz") as tf:
        members = tf.getmembers()
        if len(members) > 256:
            raise ValueError("缓存压缩包条目数过多。")
        safe_members = []
        total_bytes = 0
        for member in members:
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f"缓存压缩包包含不允许的特殊文件：{{member.name}}")
            norm_name = member.name.replace("\\\\", "/")
            if norm_name.startswith("/") or ".." in Path(norm_name).parts:
                raise ValueError(f"缓存压缩包包含非法路径：{{member.name}}")
            target = (dest_root / norm_name).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"缓存压缩包路径越界：{{member.name}}")
            total_bytes += max(0, int(member.size))
            if total_bytes > 512 * 1024 * 1024:
                raise ValueError("缓存压缩包解压体积超限。")
            safe_members.append(member)
        try:
            tf.extractall(dest_root, members=safe_members, filter="data")
        except TypeError:
            tf.extractall(dest_root, members=safe_members)


def _ensure_joyomni_ops(repo_dir):
    nofp8_marker = root / "joyomni_ops.nofp8"
    if importlib.util.find_spec("joyomni_ops") is not None:
        if nofp8_marker.is_file():
            env["JOYOMNI_FP8_IMG"] = "0"
            env["JOYOMNI_FP8_TXT"] = "0"
            return False
        return True
    arch_key = f"joyai_sm_{{compute_cap}}"
    wheel_dir = root / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    cache_tgz = root / f"{{arch_key}}.tar.gz"

    if bin_cache_url and bin_cache_token:
        try:
            print(f"检查线上 joyomni_ops 二进制缓存（{{arch_key}}）…", flush=True)
            r = requests.get(
                f"{{bin_cache_url}}/{{arch_key}}",
                headers={{"X-Cache-Token": bin_cache_token}},
                timeout=(10, 90),
            )
            if r.ok and len(r.content) > 1024:
                cache_tgz.write_bytes(r.content)
                _safe_extract_tar(cache_tgz, wheel_dir)
                whls = sorted(wheel_dir.glob("joyomni_ops*.whl"))
                if whls:
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(whls[-1])],
                        check=True,
                    )
                    nofp8_marker.unlink(missing_ok=True)
                    print(f"命中服务端 joyomni_ops 缓存（{{arch_key}}），免编译安装完成！", flush=True)
                    return True
        except Exception as exc:
            print(f"joyomni_ops 缓存读取跳过：{{exc}}", flush=True)
        finally:
            cache_tgz.unlink(missing_ok=True)

    ops_dir = repo_dir / "deploy" / "joyomni_ops"
    # PyTorch >= 2.13 / CUDA 13.0 headers require C++20; patch upstream setup.py (-std=c++17 -> -std=c++20).
    setup_py = ops_dir / "setup.py"
    if setup_py.is_file():
        _setup_txt = setup_py.read_text(encoding="utf-8")
        _patched_setup = _setup_txt.replace('"-std=c++17"', '"-std=c++20"').replace("'-std=c++17'", "'-std=c++20'")
        if _patched_setup != _setup_txt:
            setup_py.write_text(_patched_setup, encoding="utf-8")
            print("已自动适配 PyTorch C++20：将 joyomni_ops/setup.py 编译标准更新为 -std=c++20。", flush=True)

    cutlass_dir = root / "cutlass"
    if not (cutlass_dir / "include").is_dir():
        shutil.rmtree(cutlass_dir, ignore_errors=True)
        print("正在拉取 CUTLASS (dcf215af) 用于编译 joyomni_ops FP8 算子…", flush=True)
        subprocess.run(["git", "clone", "--quiet", "https://github.com/NVIDIA/cutlass.git", str(cutlass_dir)], check=True)
        subprocess.run(["git", "-C", str(cutlass_dir), "checkout", "--quiet", "dcf215af"], check=True)

    cuda_arch = f"{{compute_cap}}a" if int(compute_cap) >= 90 else compute_cap
    try:
        _nvcc_ver = subprocess.check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1]
        print(f"检测到 CUDA 编译环境：{{_nvcc_ver}} · 目标架构 sm_{{cuda_arch}}", flush=True)
    except Exception:
        pass
    build_env = {{
        **env,
        "JOYOMNI_OPS_CUTLASS_DIR": str(cutlass_dir),
        "JOYOMNI_OPS_CUDA_ARCHS": cuda_arch,
        "MAX_JOBS": str(os.cpu_count() or 8),
    }}
    print(f"开始编译 joyomni_ops（sm_{{cuda_arch}}，首次完成后将自动回传缓存）…", flush=True)
    wheel_res = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "-v", "--no-build-isolation", "--no-deps", "-w", str(wheel_dir), str(ops_dir)],
        env=build_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if wheel_res.returncode == 0:
        whls = sorted(wheel_dir.glob("joyomni_ops*.whl"))
        if whls:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(whls[-1])],
                check=True,
            )
            nofp8_marker.unlink(missing_ok=True)
            if bin_cache_url and bin_cache_token:
                try:
                    with tarfile.open(cache_tgz, "w:gz") as tf:
                        tf.add(whls[-1], arcname=whls[-1].name)
                    up = requests.put(
                        f"{{bin_cache_url}}/{{arch_key}}",
                        headers={{"X-Cache-Token": bin_cache_token}},
                        data=cache_tgz.read_bytes(),
                        timeout=(10, 180),
                    )
                    if up.ok:
                        print(f"joyomni_ops 预编译 wheel 已回传服务端缓存（{{arch_key}}）。", flush=True)
                except Exception:
                    pass
                finally:
                    cache_tgz.unlink(missing_ok=True)
            return True

    print("FP8 算子编译未成功，降级为 BF16 轻量版 joyomni_ops（JOYOMNI_OPS_NO_FP8=1）…", flush=True)
    _wout = wheel_res.stdout or ""
    _eidx = _wout.lower().find("error:")
    print((_wout[max(0, _eidx - 300):_eidx + 2500] if _eidx >= 0 else _wout[-2500:]), flush=True)
    shutil.rmtree(ops_dir / "build", ignore_errors=True)
    nofp8_env = {{**env, "JOYOMNI_OPS_NO_FP8": "1", "JOYOMNI_OPS_CUDA_ARCHS": cuda_arch, "MAX_JOBS": str(os.cpu_count() or 8)}}
    nofp8_res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation", "--no-deps", str(ops_dir)],
        env=nofp8_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if nofp8_res.returncode != 0:
        _nout = nofp8_res.stdout or ""
        _nidx = _nout.lower().find("error:")
        print((_nout[max(0, _nidx - 300):_nidx + 2500] if _nidx >= 0 else _nout[-2500:]), flush=True)
        raise RuntimeError(f"BF16 轻量版 joyomni_ops 编译失败（rc={{nofp8_res.returncode}}）。")
    nofp8_marker.write_text("1\\n", encoding="utf-8")
    env["JOYOMNI_FP8_IMG"] = "0"
    env["JOYOMNI_FP8_TXT"] = "0"
    return False


def ensure_joyai_server():
    global qwen_process
    headers = {{}}
    sig_file = root / "serve-config.sig"
    want_sig = f"joyai:{{joyai_repo}}:{{joyai_dit_rel}}:{{joyai_width}}x{{joyai_height}}@{{joyai_fps}}:{{joyai_pe_backend}}"
    if sig_file.exists() and sig_file.read_text(encoding="utf-8").strip() == want_sig and model_is_ready(headers):
        return headers

    print("COLABPANEL_STAGE preparing", flush=True)
    repo_dir = root / "JoyAI-Video-Edit"
    if not (repo_dir / "deploy" / "xvideo" / "serving" / "serve_joyomni_streaming.py").is_file():
        print("正在拉取 JoyAI-Video-Edit 官方推理代码…", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/jd-opensource/JoyAI-Video-Edit.git", str(repo_dir)],
            check=True,
        )

    need_pkgs = []
    for mod, pkg in (
        ("diffusers", "diffusers>=0.34.0"),
        ("accelerate", "accelerate>=1.4.0"),
        ("peft", "peft>=0.15.0"),
        ("einops", "einops>=0.8.0"),
        ("cv2", "opencv-python-headless"),
        ("av", "av>=13.0.0"),
        ("imageio_ffmpeg", "imageio-ffmpeg>=0.5.0"),
        ("fastapi", "fastapi>=0.115.0"),
        ("uvicorn", "uvicorn[standard]>=0.34.0"),
        ("websockets", "websockets>=14.0"),
        ("httpx", "httpx>=0.27.0"),
        ("loguru", "loguru>=0.7.0"),
        ("ninja", "ninja"),
        ("huggingface_hub", "huggingface_hub>=0.28.0"),
    ):
        if importlib.util.find_spec(mod) is None:
            need_pkgs.append(pkg)
    if need_pkgs:
        print(f"正在安装 JoyAI 推理依赖（{{', '.join(need_pkgs)}}）…", flush=True)
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *need_pkgs],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            print((proc.stdout or "")[-2500:], flush=True)
            raise RuntimeError("JoyAI-Video-Edit 依赖安装失败。")

    _ensure_joyomni_ops(repo_dir)

    ckpt_root = repo_dir / "deploy" / "deps" / "checkpoints"
    joyai_dir = ckpt_root / "JoyAI-Video-Edit"
    te_dir = ckpt_root / "MiMo-VL-7B-RL-2508"
    face_onnx = ckpt_root / "face_detection_yunet_2023mar.onnx"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    if not (joyai_dir / joyai_dit_rel).is_file() or not (joyai_dir / "vae" / "config.json").is_file():
        print("正在下载 JoyAI-Video-Edit v1.1 权重（DiT 30.3 GiB + xVAE 1.4 GiB）…", flush=True)
        snapshot_download(
            joyai_repo,
            local_dir=str(joyai_dir),
            allow_patterns=[joyai_dit_rel, "vae/*"],
            max_workers=16,
        )
    if not (te_dir / "config.json").is_file():
        print("正在下载条件编码器 XiaomiMiMo/MiMo-VL-7B-RL-2508（~15 GiB）…", flush=True)
        snapshot_download(
            "XiaomiMiMo/MiMo-VL-7B-RL-2508",
            local_dir=str(te_dir),
            max_workers=16,
        )
    if not face_onnx.is_file():
        try:
            r_face = requests.get(
                "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                timeout=30,
            )
            if r_face.ok and len(r_face.content) > 50000:
                face_onnx.write_bytes(r_face.content)
        except Exception:
            pass

    _prev = globals().get("qwen_process")
    if _prev is not None and _prev.poll() is None:
        _prev.terminate()
        try:
            _prev.wait(timeout=8)
        except Exception:
            _prev.kill()
    subprocess.run(["pkill", "-f", "serve_joyomni_streaming.py"], check=False)
    time.sleep(0.5)

    print("COLABPANEL_STAGE loading", flush=True)
    sig_file.write_text(want_sig, encoding="utf-8")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 18080)) == 0:
            raise RuntimeError("18080 端口已被占用，请检查 server.log。")

    serve_env = {{**env, "PYTHONPATH": str(repo_dir / "deploy")}}
    cmd = [
        sys.executable,
        str(repo_dir / "deploy" / "xvideo" / "serving" / "serve_joyomni_streaming.py"),
        "--dit-ckpt", str(joyai_dir / joyai_dit_rel),
        "--vae-ckpt", str(joyai_dir / "vae"),
        "--text-encoder-ckpt", str(te_dir),
        "--device", "cuda:0",
        "--vae-encode-device", "cuda:0",
        "--vae-decode-device", "cuda:0",
        "--vae-pseudo-device", "cuda:0",
        "--postprocess-device", "cuda:0",
        "--width", str(joyai_width),
        "--height", str(joyai_height),
        "--fps", str(joyai_fps),
        "--pe-backend", joyai_pe_backend,
        "--host", "127.0.0.1",
        "--port", "18080",
    ]
    if joyai_pe_backend == "none":
        cmd.append("--no-use-pe")
    if face_onnx.is_file():
        cmd.extend(["--face-detector-onnx", str(face_onnx)])

    with log_path.open("wb") as log:
        qwen_process = subprocess.Popen(cmd, cwd=str(repo_dir / "deploy"), env=serve_env, stdout=log, stderr=subprocess.STDOUT)

    deadline = time.monotonic() + 1500
    while time.monotonic() < deadline:
        if qwen_process.poll() is not None:
            print(log_path.read_text(errors="replace")[-3500:], flush=True)
            raise RuntimeError("JoyAI-Video-Edit 服务启动失败，请查看上方日志。")
        if model_is_ready(headers):
            return headers
        time.sleep(2.0)
    raise TimeoutError("JoyAI-Video-Edit 加载与 CUDA Graph 预热超过 25 分钟。")


{DIRECT_TUNNEL_AGENT_PY}

print("COLABPANEL_POLICY " + json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
with qwen_idle.activity():
    ensure_joyai_server()
    _health = {{}}
    try:
        _health = requests.get(local_base + "/health", timeout=5).json()
    except Exception:
        pass
    print(
        "COLABPANEL_REPLY "
        + json.dumps(
            {{"reply": f"JoyAI-Video-Edit v1.1 就绪（{{joyai_width}}x{{joyai_height}}@{{joyai_fps}}fps · FP8={{env.get('JOYOMNI_FP8_IMG')}} · PE={{joyai_pe_backend}}）", "health": _health}},
            ensure_ascii=False,
        ),
        flush=True,
    )

if {tunnel_url!r} and {tunnel_token!r}:
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel=1, gpu_name=hardware, local_bases=[local_base])
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()
