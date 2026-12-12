"""Build the Laya bootstrap program for a Colab GPU kernel."""

from __future__ import annotations

from textwrap import dedent

from .model_config import ModelProfile
from .notebook_common import DIRECT_TUNNEL_AGENT_PY, IDLE_GUARD_PY, build_monitor_script


def build_laya_bootstrap_script(
    *,
    requested_gpu: str,
    idle_minutes: int,
    keep_alive: bool,
    max_concurrency: int = 1,
    tunnel_url: str = "",
    tunnel_token: str = "",
    model_profile: ModelProfile | None = None,
) -> str:
    """Build the self-contained Python program executed inside a Colab GPU kernel for Laya (laya-serve)."""
    profile = model_profile or ModelProfile(preset_id="laya-vega-top", engine="laya", alias="laya", laya_models="auto")
    parallel = max(1, int(max_concurrency))
    laya_models_cfg = "" if (not profile.laya_models or profile.laya_models == "auto") else profile.laya_models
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

root = Path("/content/laya-serve")
root.mkdir(exist_ok=True, parents=True)
if not shutil.which("nvidia-smi"):
    raise RuntimeError("当前运行时没有 NVIDIA GPU。请重新选择 GPU 后启动。")
hardware = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True,
).strip()
print("COLABPANEL_HARDWARE " + hardware, flush=True)
if requested_gpu in ("A100", "H100", "L4", "T4") and requested_gpu not in hardware:
    raise RuntimeError(f"当前运行时为 {{hardware}}，与所选 {{requested_gpu}} 不同。请检查现有会话。")

vram_mib = 0
try:
    vram_mib = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0].strip()
    )
except Exception:
    vram_mib = 0

if vram_mib >= 70000:
    laya_replicas = 6
elif vram_mib >= 36000:
    laya_replicas = 4
elif vram_mib >= 21000:
    laya_replicas = 3
elif vram_mib >= 13000:
    laya_replicas = 2
else:
    laya_replicas = 1

free_gib = shutil.disk_usage(root).free / 2**30
print(f"部署引擎：Laya（别名 {profile.alias}，模型配置 {profile.laya_models or 'auto'}，卡内自适应 {{laya_replicas}} 副本 · 显存 {{vram_mib}} MiB）· 本地磁盘可用 {{free_gib:.1f}} GiB", flush=True)

key_file = root / "upstream.key"
if not key_file.exists() or not key_file.read_text(encoding="utf-8").strip():
    key_file.write_text(secrets.token_urlsafe(24) + "\\n", encoding="utf-8")
local_key = key_file.read_text(encoding="utf-8").strip().splitlines()[0]
base_port = 18080
local_base = f"http://127.0.0.1:{{base_port}}"
local_bases = [f"http://127.0.0.1:{{base_port + i}}" for i in range(laya_replicas)]
log_path = root / "server.log"

env = {{
    **os.environ,
    "QWEN_DIR": str(root),
    "QWEN_KEY_FILE": str(key_file),
    "LAYA_HOST": "127.0.0.1",
    "LAYA_PORT": "18080",
    "LAYA_DEVICE": "cuda",
    "LAYA_PRELOAD": "1",
    "LAYA_IDLE_UNLOAD_SECONDS": "0",
    "LAYA_API_KEY": local_key,
}}
if {laya_models_cfg!r}:
    env["LAYA_MODELS"] = {laya_models_cfg!r}
else:
    env.pop("LAYA_MODELS", None)


def model_is_ready(headers=None, base=None):
    try:
        r = requests.get((base or local_base) + "/health", headers=headers or {{}}, timeout=3)
        return r.ok
    except requests.RequestException:
        return False


def _spawn_laya_replica(port, replica_idx):
    rep_env = dict(env)
    rep_env["LAYA_PORT"] = str(port)
    serve_bin = shutil.which("laya-serve")
    if serve_bin:
        cmd = [serve_bin]
    else:
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "laya.serve:create_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    rep_log = log_path if replica_idx == 0 else (root / f"server_{{port}}.log")
    with rep_log.open("wb") as log:
        return subprocess.Popen(cmd, env=rep_env, stdout=log, stderr=subprocess.STDOUT)


def ensure_laya_server():
    global qwen_process, qwen_processes, local_bases
    headers = {{"Authorization": "Bearer " + local_key}}
    sig_file = root / "serve-config.sig"
    want_sig = f"laya:{profile.alias}:{laya_models_cfg}:r{{laya_replicas}}"
    if (
        sig_file.exists()
        and sig_file.read_text(encoding="utf-8").strip() == want_sig
        and all(model_is_ready(headers, b) for b in local_bases)
    ):
        return headers

    print("COLABPANEL_STAGE preparing", flush=True)
    need_install = importlib.util.find_spec("laya") is None
    if need_install:
        print("正在安装 laya[serve] 运行时（复用 Colab CUDA PyTorch）…", flush=True)
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "laya[serve]"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            print((proc.stdout or "")[-2500:], flush=True)
            raise RuntimeError("laya[serve] 安装失败，请查看上方日志。")
    try:
        import importlib.metadata as _im
        _ver = _im.version("laya")
        print(f"Laya 运行时已就绪：v{{_ver}}（CUDA 加速 · 目标 {{laya_replicas}} 副本）", flush=True)
    except Exception:
        pass

    for _old in list(globals().get("qwen_processes") or []):
        if _old is not None and _old.poll() is None:
            _old.terminate()
            try:
                _old.wait(timeout=5)
            except Exception:
                _old.kill()
    _prev = globals().get("qwen_process")
    if _prev is not None and _prev.poll() is None:
        _prev.terminate()
        try:
            _prev.wait(timeout=5)
        except Exception:
            _prev.kill()
    subprocess.run(["pkill", "-f", "laya-serve"], check=False)
    time.sleep(0.5)

    print("COLABPANEL_STAGE loading", flush=True)
    sig_file.write_text(want_sig, encoding="utf-8")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", base_port)) == 0:
            raise RuntimeError(f"{{base_port}} 端口已被占用，请检查 server.log。")

    # 1) Start primary replica first so HuggingFace weights download/cache once with zero race.
    qwen_process = _spawn_laya_replica(base_port, 0)
    qwen_processes = [qwen_process]

    deadline = time.monotonic() + 600
    primary_ok = False
    while time.monotonic() < deadline:
        if qwen_process.poll() is not None:
            print(log_path.read_text(errors="replace")[-3500:].replace(local_key, "[已隐藏]"), flush=True)
            raise RuntimeError("主副本启动失败，请查看上方日志。")
        if model_is_ready(headers, local_base):
            primary_ok = True
            break
        time.sleep(0.8)
    if not primary_ok:
        raise TimeoutError(f"Laya 加载超过 10 分钟，日志在 {{log_path}}。")

    # 2) Spawn additional VRAM-matched replicas in parallel (warm disk cache -> fast load).
    ready_bases = [local_base]
    if laya_replicas > 1:
        print(f"主副本已就绪，正在并行拉起其余 {{laya_replicas - 1}} 个卡内副本（端口 {{base_port + 1}}..{{base_port + laya_replicas - 1}}）…", flush=True)
        extra = []
        for idx in range(1, laya_replicas):
            p = base_port + idx
            proc = _spawn_laya_replica(p, idx)
            qwen_processes.append(proc)
            extra.append((p, f"http://127.0.0.1:{{p}}", proc))
        extra_deadline = time.monotonic() + 180
        pending = list(extra)
        while pending and time.monotonic() < extra_deadline:
            still = []
            for p, b, proc in pending:
                if proc.poll() is not None:
                    print(f"提示：副本端口 {{p}} 提前退出（可能显存逼近上限），已跳过并保留其余副本。", flush=True)
                    continue
                if model_is_ready(headers, b):
                    ready_bases.append(b)
                else:
                    still.append((p, b, proc))
            pending = still
            if pending:
                time.sleep(0.6)
    local_bases = ready_bases
    print(f"Laya 卡内多副本池就绪：{{len(local_bases)}}/{{laya_replicas}} 个实例在线（{{', '.join(local_bases)}}）", flush=True)
    return headers


{DIRECT_TUNNEL_AGENT_PY}

print("COLABPANEL_POLICY " + json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
with qwen_idle.activity():
    _hdrs = ensure_laya_server()
    _probe_resp = requests.post(
        local_base + "/v1/systemone",
        headers=_hdrs,
        json={{
            "state": {{"text": "Service startup health check: everything is operational."}},
            "questions": {{
                "status": {{
                    "type": "choice",
                    "instructions": "Is the service operational?",
                    "criteria": {{"ready": "operational and healthy", "error": "broken or failing"}},
                }}
            }},
        }},
        timeout=(5, 120),
    )
    _probe_resp.raise_for_status()
    _probe_json = _probe_resp.json()
    _ans = ((_probe_json.get("answers") or {{}}).get("status") or {{}})
    _preview = f"Laya 自检通过：choice={{_ans.get('choice')}} noul={{_ans.get('noul')}}"
    print("COLABPANEL_REPLY " + json.dumps({{"reply": _preview}}, ensure_ascii=False), flush=True)

if {tunnel_url!r} and {tunnel_token!r}:
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel={parallel!r}, gpu_name=hardware, local_bases=local_bases)
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()
