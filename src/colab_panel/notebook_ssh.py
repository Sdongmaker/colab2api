"""Build the SSH development environment bootstrap program for a Colab GPU kernel."""

from __future__ import annotations

from textwrap import dedent

from .model_config import ModelProfile
from .notebook_common import DIRECT_TUNNEL_AGENT_PY, IDLE_GUARD_PY, build_monitor_script


def build_ssh_bootstrap_script(
    *,
    requested_gpu: str,
    idle_minutes: int,
    keep_alive: bool,
    max_concurrency: int = 1,
    tunnel_url: str = "",
    tunnel_token: str = "",
    model_profile: ModelProfile | None = None,
) -> str:
    """Build a clean, isolated Ubuntu + GPU + OpenSSH dev-box bootstrap script (zero panel/Google secrets inside VM)."""
    monitor_inline = build_monitor_script()
    return dedent(f"""
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import time

requested_gpu = {requested_gpu!r}
idle_minutes = {int(idle_minutes)!r}
keep_alive_enabled = {bool(keep_alive)!r}

{IDLE_GUARD_PY}

if globals().get("qwen_idle") is None:
    qwen_idle = IdleRelease(idle_minutes * 60, runtime.unassign, keep_alive=keep_alive_enabled)
else:
    qwen_idle.configure(idle_minutes * 60, keep_alive=keep_alive_enabled)

if not shutil.which("nvidia-smi"):
    raise RuntimeError("当前运行时没有 NVIDIA GPU。请重新选择 GPU 后启动。")
hardware = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True,
).strip()
print("COLABPANEL_HARDWARE " + hardware, flush=True)
if requested_gpu in ("A100", "H100", "L4", "T4") and requested_gpu not in hardware:
    raise RuntimeError(f"当前运行时为 {{hardware}}，与所选 {{requested_gpu}} 不同。请检查现有会话。")

root = Path("/content/ssh-dev")
root.mkdir(parents=True, exist_ok=True)
local_base = "http://127.0.0.1:18080"
env = {{**os.environ, "QWEN_DIR": str(root), "QWEN_KEY_FILE": str(root / "unused.key")}}


def model_is_ready(_headers=None):
    try:
        with socket.socket() as _s:
            _s.settimeout(2.0)
            return _s.connect_ex(("127.0.0.1", 22222)) == 0
    except Exception:
        return False

def ensure_sshd():
    print("COLABPANEL_STAGE preparing", flush=True)
    if not shutil.which("sshd"):
        print("正在安装 OpenSSH Server（仅监听 127.0.0.1:22222）…", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-server", "sudo"], check=True)
    subprocess.run(["mkdir", "-p", "/run/sshd"], check=True)
    # Create clean non-root dev user with sudo & GPU access
    if subprocess.run(["id", "dev"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        subprocess.run(["useradd", "-m", "-s", "/bin/bash", "dev"], check=True)
        subprocess.run(["usermod", "-aG", "sudo", "dev"], check=True)
        Path("/etc/sudoers.d/dev").write_text("dev ALL=(ALL) NOPASSWD:ALL\\n", encoding="utf-8")
    # Expose Colab NVIDIA driver & CUDA libraries globally so non-root SSH shells can run nvidia-smi & CUDA
    Path("/etc/ld.so.conf.d/colab-nvidia.conf").write_text(
        "/usr/lib64-nvidia\\n/usr/local/nvidia/lib\\n/usr/local/nvidia/lib64\\n/usr/local/cuda/lib64\\n",
        encoding="utf-8",
    )
    subprocess.run(["ldconfig"], check=False)
    Path("/etc/profile.d/colab-gpu.sh").write_text(
        "export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH\\n"
        "export LD_LIBRARY_PATH=/usr/lib64-nvidia:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}\\n",
        encoding="utf-8",
    )
    # Lock with a random password until admin creates an SSH lease via ssh_set_cred RPC
    _init_pw = secrets.token_urlsafe(24)
    subprocess.run(["chpasswd"], input=f"dev:{{_init_pw}}\\n", text=True, check=True)
    subprocess.run(["ssh-keygen", "-A"], check=True)
    cfg = Path("/etc/ssh/colab_dev_sshd_config")
    cfg.write_text(
        "Port 22222\\n"
        "ListenAddress 127.0.0.1\\n"
        "PidFile /run/colab_dev_sshd.pid\\n"
        "HostKey /etc/ssh/ssh_host_ed25519_key\\n"
        "HostKey /etc/ssh/ssh_host_rsa_key\\n"
        "PermitRootLogin no\\n"
        "AllowUsers dev\\n"
        "PasswordAuthentication yes\\n"
        "PubkeyAuthentication yes\\n"
        "UsePAM no\\n"
        "ClientAliveInterval 30\\n"
        "ClientAliveCountMax 6\\n"
        "Subsystem sftp /usr/lib/openssh/sftp-server\\n",
        encoding="utf-8",
    )
    subprocess.run(["pkill", "-f", "colab_dev_sshd_config"], check=False)
    time.sleep(0.2)
    _sshd_res = subprocess.run(["/usr/sbin/sshd", "-f", str(cfg)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if _sshd_res.returncode != 0:
        raise RuntimeError(f"sshd 启动失败 (rc={{_sshd_res.returncode}}): {{_sshd_res.stdout}}")
    print("COLABPANEL_STAGE loading", flush=True)
    for _ in range(20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", 22222)) == 0:
                return
        time.sleep(0.3)
    raise RuntimeError("sshd 未能在 127.0.0.1:22222 启动。")

{DIRECT_TUNNEL_AGENT_PY}

print("COLABPANEL_POLICY " + json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
with qwen_idle.activity():
    ensure_sshd()
    print('COLABPANEL_REPLY ' + json.dumps({{"reply": "SSH 独立开发机已就绪（127.0.0.1:22222），请在面板点击「分配成员」发放专属端口与凭据。"}}, ensure_ascii=False), flush=True)

if {tunnel_url!r} and {tunnel_token!r}:
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel=4, gpu_name=hardware)
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()
