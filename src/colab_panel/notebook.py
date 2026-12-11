"""Single source of truth for fast Colab remote runtime bootstrap, idle guard, and model deployment."""
from __future__ import annotations

import json
from textwrap import dedent

from .config import MODEL_ALIAS
from .model_config import ModelProfile

# Fast deployment script for soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed (MXFP4 GGUF):
# - Pinned revision 2f5b36ccd9a25adb785059b2128309831f3fb795 & llama.cpp b13019
# - Parallel engine preparation & 16-thread model download
# - Optional signed server binary cache per CUDA SM arch (1-2s reuse vs 3-5min compile)
# - Uses all vCPUs (-j $(nproc)) when compiling from source
# - Fast integrity check (TLS + exact byte size + GGUF magic header); strict sha256 optional
DEPLOY_QWEN4_SH = dedent(r"""
#!/usr/bin/env bash
# Linux x86_64 + NVIDIA GPU. Run "bash deploy-qwen4.sh help" for usage.
set -euo pipefail
umask 077

root=${QWEN_DIR:-"${HOME}/qwen4-ja"}
alias_name=${QWEN_MODEL_ALIAS:-"qwen4-ja-fixed"}
file=${QWEN_MODEL_FILE:-"Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF.gguf"}
local_file=$(basename "$file")
repo=${QWEN_MODEL_REPO:-"soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF"}
revision=${QWEN_MODEL_REV:-"2f5b36ccd9a25adb785059b2128309831f3fb795"}
size=${QWEN_MODEL_SIZE:-33025704448}
digest=${QWEN_MODEL_DIGEST:-"9eecff9fb72e34b2a8980a7ca1ed6bc319de6d4a6b035b55ac392b9c64e3de58"}
offload_pattern=${QWEN_OFFLOAD_PATTERN:-'per_layer_token_embd\.weight=CPU'}
tag=b13019
commit=7f6ead10de4fdc3ddd5028db4de6d1dd3d8694b2
src="$root/llama.cpp-$tag"
bindir="$src/build/bin"
server="$bindir/llama-server"
keyfile=${QWEN_KEY_FILE:-"$root/upstream.key"}
verify_mode=${QWEN_VERIFY_MODE:-"fast"}
cache_url=${QWEN_CACHE_URL:-""}
cache_token=${QWEN_CACHE_TOKEN:-""}
model_url="https://huggingface.co/$repo/resolve/$revision/$file?download=true"

resolve_remote_size() {
    if [[ "$size" =~ ^[1-9][0-9]*$ ]]; then
        return 0
    fi
    size=$(python3 - "$model_url" <<'PY'
import sys, requests
r = requests.get(sys.argv[1], headers={"Range": "bytes=0-0"}, allow_redirects=True, stream=True, timeout=25)
cr = r.headers.get("Content-Range", "")
cl = r.headers.get("Content-Length", "0")
r.close()
if "/" in cr:
    print(cr.rsplit("/", 1)[-1].strip())
else:
    print(cl.strip() or "0")
PY
)
    [[ "$size" =~ ^[1-9][0-9]*$ ]] || fail "无法从 HuggingFace 获取模型体积，请检查仓库与文件名：$repo / $file"
}

usage() {
    cat <<'HELP'
面向 Linux + NVIDIA GPU 的高速文本推理脚本
  bash deploy-qwen4.sh prepare   并行准备 CUDA 引擎（优先命中二进制缓存）与多线程下载权重
  bash deploy-qwen4.sh serve     在前台启动已准备好的模型
HELP
}
fail() { echo "$*" >&2; exit 1; }

verify_model_file() {
    local target="$1"
    local actual_size
    actual_size=$(stat -c %s "$target")
    if [[ "$actual_size" != "$size" ]]; then
        echo "文件大小不匹配（实得 $actual_size，预期 $size）。" >&2
        return 1
    fi
    python3 - "$target" <<'PY'
import sys
with open(sys.argv[1], "rb") as f:
    magic = f.read(4)
if magic != b"GGUF":
    raise SystemExit("文件头不是有效 GGUF 格式。")
PY
    if [[ "$verify_mode" == "strict" && -n "$digest" ]]; then
        local actual
        actual=$(sha256sum "$target")
        if [[ "${actual%% *}" != "$digest" ]]; then
            echo "SHA-256 严格校验未通过。" >&2
            return 1
        fi
    fi
    return 0
}

download_model() {
    local part="$root/$local_file.part"
    if [[ -f "$root/$local_file" ]]; then
        if verify_model_file "$root/$local_file"; then
            echo "模型权重已就绪（复用本地文件：$local_file）。"
            return 0
        fi
        fail "已有模型校验失败，请移走 $root/$local_file 后重试。"
    fi

    if [[ ! -f "$part" || "$(stat -c %s "$part")" != "$size" ]]; then
        if command -v aria2c >/dev/null 2>&1; then
            echo "使用 aria2c 16 线程高速拉取权重（$local_file）…"
            aria2c -x 16 -s 16 -k 16M --file-allocation=none --continue=true \
                --summary-interval=15 --console-log-level=warn \
                -d "$root" -o "$local_file.part" "$model_url"
        else
            echo "使用 16 线程 HTTP Range 高速拉取权重（$local_file）…"
            python3 - "$model_url" "$part" "$size" <<'PY' || \
                curl --fail --silent --show-error --location --retry 4 --connect-timeout 25 --continue-at - \
                    --output "$part" "$model_url"
import concurrent.futures
import os
import sys
import time
import requests

url, dest, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.monotonic()

head = requests.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, stream=True, timeout=25)
final_url = head.url
accept_ranges = head.headers.get("Accept-Ranges", "").lower()
content_range = head.headers.get("Content-Range", "")
head.close()

if head.status_code != 206 or f"/{expected}" not in content_range:
    raise SystemExit(2)

fd = os.open(dest, os.O_CREAT | os.O_RDWR, 0o600)
try:
    os.ftruncate(fd, expected)
    workers = 16
    part_size = (expected + workers - 1) // workers
    ranges = [(i * part_size, min(expected - 1, (i + 1) * part_size - 1)) for i in range(workers)]

    def fetch_range(bounds):
        start, end = bounds
        pos = start
        for attempt in range(5):
            try:
                with requests.get(
                    final_url,
                    headers={"Range": f"bytes={pos}-{end}"},
                    stream=True,
                    timeout=(15, 60),
                ) as r:
                    r.raise_for_status()
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        os.pwrite(fd, chunk, pos)
                        pos += len(chunk)
                if pos == end + 1:
                    return end - start + 1
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"chunk {start}-{end} incomplete at {pos}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        total = sum(ex.map(fetch_range, ranges))
    if total != expected:
        raise RuntimeError(f"total bytes {total} != {expected}")
finally:
    os.close(fd)

elapsed = max(0.1, time.monotonic() - t0)
print(f"33.03 GB 权重下载完成，用时 {elapsed:.1f}s（均值 {expected / 1048576 / elapsed:.0f} MiB/s）。", flush=True)
PY
        fi
    fi

    if ! verify_model_file "$part"; then
        rm -f -- "$part"
        fail '模型下载校验失败，已清理临时文件，请重试。'
    fi
    mv -- "$part" "$root/$local_file"
    echo "模型权重校验通过（模式：$verify_mode）。"
}

prepare_engine() {
    local arch="$1"
    local jobs="${QWEN_JOBS:-$(nproc 2>/dev/null || echo 4)}"
    local cache_tgz="$root/llama-$tag-sm_$arch.tar.gz"

    if [[ -x "$server" ]]; then
        echo "CUDA 引擎已存在，跳过构建。"
        if [[ -n "$cache_url" && -n "$cache_token" ]]; then
            if ! curl --fail --silent --head --connect-timeout 8 --max-time 15 \
                -H "X-Cache-Token: $cache_token" "$cache_url/sm_$arch" >/dev/null 2>&1; then
                echo "补充回传已有引擎至服务端缓存（sm_$arch）…"
                if tar -czf "$cache_tgz" -C "$bindir" .; then
                    curl --fail --silent --show-error --connect-timeout 10 --max-time 180 \
                        -X PUT -H "X-Cache-Token: $cache_token" \
                        --data-binary @"$cache_tgz" "$cache_url/sm_$arch" >/dev/null \
                        && echo "引擎二进制已缓存至服务端（sm_$arch）。" \
                        || echo "缓存回传失败（不影响本次推理）。"
                    rm -f -- "$cache_tgz"
                fi
            fi
        fi
        return 0
    fi

    if [[ -n "$cache_url" && -n "$cache_token" ]]; then
        echo "检查线上二进制缓存（sm_$arch）…"
        if curl --fail --silent --show-error --connect-timeout 10 --max-time 60 \
            -H "X-Cache-Token: $cache_token" \
            -o "$cache_tgz" "$cache_url/sm_$arch"; then
            mkdir -p "$bindir"
            if tar -xzf "$cache_tgz" -C "$bindir" && [[ -x "$server" ]]; then
                rm -f -- "$cache_tgz"
                echo "命中服务端引擎二进制缓存（sm_$arch），免编译启动！"
                return 0
            fi
            rm -f -- "$cache_tgz"
        else
            echo "未命中 sm_$arch 缓存，首次编译完成后将自动回传缓存。"
        fi
    fi

    if [[ ! -d "$src" ]]; then
        git clone --quiet --depth 1 --branch "$tag" https://github.com/ggml-org/llama.cpp.git "$src"
    fi
    [[ "$(git -C "$src" rev-parse HEAD)" == "$commit" ]] || fail 'llama.cpp 版本校验未通过。'
    echo "开始编译 llama-server（sm_$arch，并行线程 $jobs）…"
    cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" \
        -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF >/dev/null
    cmake --build "$src/build" --config Release --target llama-server -j "$jobs"

    if [[ -n "$cache_url" && -n "$cache_token" && -x "$server" ]]; then
        echo "正在回传编译产物至服务端缓存（sm_$arch）以便后续秒开…"
        if tar -czf "$cache_tgz" -C "$bindir" .; then
            curl --fail --silent --show-error --connect-timeout 10 --max-time 180 \
                -X PUT -H "X-Cache-Token: $cache_token" \
                --data-binary @"$cache_tgz" "$cache_url/sm_$arch" >/dev/null \
                && echo "引擎二进制已缓存至服务端（sm_$arch）。" \
                || echo "缓存回传失败（不影响本次推理）。"
            rm -f -- "$cache_tgz"
        fi
    fi
}

prepare() {
    local cmd gpu arch storage already part dl_pid eng_pid dl_rc eng_rc
    for cmd in git curl cmake c++ nvidia-smi python3 flock tar; do
        command -v "$cmd" >/dev/null || fail "缺少命令 $cmd，请先安装再运行。"
    done
    if ! command -v nvcc >/dev/null && [[ -x /usr/local/cuda/bin/nvcc ]]; then
        export PATH="/usr/local/cuda/bin:$PATH"
    fi
    command -v nvcc >/dev/null || fail '没有找到 nvcc。请选择带 CUDA Toolkit 的 GPU 运行时或 devel 镜像。'
    gpu=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader)
    echo "GPU: $gpu"
    arch=$(awk -F, 'NR==1 {gsub(/[.[:space:]]/, "", $3); print $3}' <<< "$gpu")
    [[ "$arch" =~ ^[0-9]+$ ]] || fail '无法取得 GPU 计算能力。'

    mkdir -p "$root"
    exec 9>"$root/prepare.lock"
    if ! flock -n 9; then
        echo "检测到已有准备任务正在后台运行，等待其完成…"
        flock 9
    fi
    resolve_remote_size
    part="$root/$local_file.part"
    already=0
    if [[ -f "$root/$local_file" ]]; then
        already=$(stat -c %s "$root/$local_file")
    elif [[ -f "$part" ]]; then
        already=$(stat -c %s "$part")
    fi
    storage=$(df -B1 --output=avail "$root" | tail -1)
    (( storage >= size - already + 5*1024*1024*1024 )) || fail '磁盘不足。请为剩余下载量及至少 5 GiB 编译空间留出余量。'

    # Run model download and engine cache/build concurrently!
    download_model &
    dl_pid=$!
    prepare_engine "$arch" &
    eng_pid=$!

    dl_rc=0
    eng_rc=0
    wait "$dl_pid" || dl_rc=$?
    wait "$eng_pid" || eng_rc=$?
    (( dl_rc == 0 )) || fail "模型权重下载失败（退出码 $dl_rc）。"
    (( eng_rc == 0 )) || fail "CUDA 引擎准备失败（退出码 $eng_rc）。"

    if [[ ! -e "$keyfile" ]]; then
        python3 - "$keyfile" <<'PY'
import secrets
import sys
with open(sys.argv[1], "x", encoding="ascii") as f:
    f.write(secrets.token_urlsafe(40) + "\n")
PY
    fi
    test -s "$keyfile" || fail '上游密钥文件为空。'
    echo "模型和 CUDA 引擎已就绪。密钥文件保存在 $keyfile"
}

serve() {
    [[ -x "$server" && -f "$root/$local_file" && -s "$keyfile" ]] || fail '请先运行 prepare。'
    export LD_LIBRARY_PATH="$bindir:${LD_LIBRARY_PATH:-}"
    local kv_type="${QWEN_KV_TYPE:-q8_0}"
    local parallel="${QWEN_PARALLEL:-1}"
    local kv_unified="${QWEN_KV_UNIFIED:-auto}"
    local extra_args=()
    if [[ -n "$offload_pattern" ]]; then
        extra_args+=(-ot "$offload_pattern")
    fi
    if [[ "$kv_unified" == "1" || ( "$kv_unified" == "auto" && "$parallel" -gt 1 ) ]]; then
        extra_args+=(--kv-unified)
    fi
    if [[ "${QWEN_REASONING:-on}" == "on" ]]; then
        extra_args+=(
            --reasoning on
            --reasoning-effort "${QWEN_REASONING_EFFORT:-low}"
            --reasoning-format "${QWEN_REASONING_FORMAT:-deepseek}"
        )
    else
        extra_args+=(--reasoning off)
    fi
    exec "$server" -m "$root/$local_file" -a "$alias_name" \
        -ngl auto -fa on -ctk "$kv_type" -ctv "$kv_type" \
        -c "${QWEN_CTX:-1048576}" -np "$parallel" --jinja \
        "${extra_args[@]}" \
        --host "${QWEN_BIND:-127.0.0.1}" --port "${QWEN_PORT:-18080}" \
        --api-key-file "$keyfile"
}

case "${1:-help}" in
    prepare) prepare ;;
    serve) serve ;;
    help|-h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
""").lstrip()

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

SESSION_INFERENCE_PY = dedent(f"""
import socket
import requests

local_base = "http://127.0.0.1:18080"
alias = env.get("QWEN_MODEL_ALIAS", {MODEL_ALIAS!r})
log_path = root / "server.log"


def model_is_ready(headers):
    try:
        if not requests.get(local_base + "/health", timeout=2).ok:
            return False
        response = requests.get(local_base + "/v1/models", headers=headers, timeout=2)
        return response.ok and any(m["id"] == alias for m in response.json()["data"])
    except (requests.RequestException, KeyError, ValueError):
        return False


def ensure_model():
    global qwen_process
    marker = root / env.get("QWEN_PREPARE_MARKER", "prepared-7f6ead10-2f5b36cc-v2")
    if not marker.exists():
        print("COLABPANEL_STAGE preparing", flush=True)
        _prep = subprocess.Popen(
            ["bash", str(installer), "prepare"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert _prep.stdout is not None
        for _ln in _prep.stdout:
            print(_ln, end="", flush=True)
        if _prep.wait() != 0:
            raise RuntimeError("prepare 执行失败，请查看上方日志。")
        marker.touch()
    local_key = Path(env["QWEN_KEY_FILE"]).read_text().strip().splitlines()[0]
    headers = {{"Authorization": f"Bearer {{local_key}}"}}
    if model_is_ready(headers):
        try:
            _cur_ctx = int((requests.get(local_base + "/props", headers=headers, timeout=3).json().get("default_generation_settings") or {{}}).get("n_ctx") or 0)
        except Exception:
            _cur_ctx = 0
        _want_ctx = int(env.get("QWEN_CTX", "1048576"))
        _cfg_sig = f"{{env.get('QWEN_MODEL_ALIAS', '')}}:{{env.get('QWEN_MODEL_FILE', '')}}:{{_want_ctx}}:{{env.get('QWEN_KV_TYPE', 'q8_0')}}:{{env.get('QWEN_PARALLEL', '1')}}:{{env.get('QWEN_REASONING', 'on')}}:{{env.get('QWEN_REASONING_EFFORT', 'low')}}"
        _sig_file = root / "serve-config.sig"
        _cur_sig = _sig_file.read_text().strip() if _sig_file.exists() else ""
        if _cur_ctx >= _want_ctx and _cur_sig == _cfg_sig:
            return headers
        print(f"检测到推理引擎配置变更（上下文 {{_cur_ctx}} → {{_want_ctx}}），正在原地重启生效…", flush=True)
        _prev = globals().get("qwen_process")
        if _prev is not None and _prev.poll() is None:
            _prev.terminate()
            try:
                _prev.wait(timeout=10)
            except Exception:
                _prev.kill()
        subprocess.run(["pkill", "-f", "llama-server"], check=False)
        time.sleep(1.0)
    print("COLABPANEL_STAGE loading", flush=True)
    (root / "serve-config.sig").write_text(
        f"{{env.get('QWEN_MODEL_ALIAS', '')}}:{{env.get('QWEN_MODEL_FILE', '')}}:{{env.get('QWEN_CTX', '1048576')}}:{{env.get('QWEN_KV_TYPE', 'q8_0')}}:{{env.get('QWEN_PARALLEL', '1')}}:{{env.get('QWEN_REASONING', 'on')}}:{{env.get('QWEN_REASONING_EFFORT', 'low')}}",
        encoding="utf-8",
    )
    previous = globals().get("qwen_process")
    if previous is None or previous.poll() is not None:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", 18080)) == 0:
                raise RuntimeError("18080 端口已被占用，请检查 server.log。")
        with log_path.open("wb") as log:
            qwen_process = subprocess.Popen(
                ["bash", str(installer), "serve"],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if qwen_process.poll() is not None:
            print(log_path.read_text(errors="replace")[-3500:].replace(local_key, "[已隐藏]"), flush=True)
            raise RuntimeError("服务启动失败，请查看上方日志。")
        if model_is_ready(headers):
            return headers
        time.sleep(0.5)
    raise TimeoutError(f"模型加载超过 10 分钟，日志在 {{log_path}}。")


def ask(question):
    if not question.strip():
        raise ValueError("请输入问题。")
    with qwen_idle.activity():
        headers = ensure_model()
        response = requests.post(
            local_base + "/v1/chat/completions",
            headers=headers,
            json={{
                "model": alias,
                "messages": [{{"role": "user", "content": question}}],
                "max_tokens": 512,
                "stream": False,
            }},
            timeout=(10, 240),
        )
        response.raise_for_status()
        answer = response.json()
        msg = answer["choices"][0]["message"]
        reply_text = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()[:120]
        print("COLABPANEL_REPLY " + json.dumps({{"reply": reply_text, "usage": answer.get("usage", {{}})}}, ensure_ascii=False), flush=True)
        return reply_text
""").lstrip()

DIRECT_TUNNEL_AGENT_PY = dedent("""
import base64 as _tb64
import concurrent.futures as _tcf
import hashlib as _thashlib
import json as _tjson
import os as _tos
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
                pw = str(msg.get("password") or "")
                pubkey = str(msg.get("pubkey") or "").strip()
                revoke = bool(msg.get("revoke", False))
                import subprocess as _sp, pwd as _pwd
                if revoke:
                    _rand_pw = _tsecrets.token_urlsafe(24)
                    _sp.run(["chpasswd"], input=f"{user}:{_rand_pw}\\n", text=True, check=False)
                    try:
                        _pw_rec = _pwd.getpwnam(user)
                        _ak = _TPath(_pw_rec.pw_dir) / ".ssh" / "authorized_keys"
                        if _ak.exists():
                            _ak.write_text("", encoding="utf-8")
                    except Exception:
                        pass
                    ws.send_json({"type": "rpc_result", "id": req_id, "ok": True, "data": {"revoked": True}})
                else:
                    if pw:
                        _sp.run(["chpasswd"], input=f"{user}:{pw}\\n", text=True, check=True)
                    if pubkey:
                        _pw_rec = _pwd.getpwnam(user)
                        _ssh_dir = _TPath(_pw_rec.pw_dir) / ".ssh"
                        _ssh_dir.mkdir(parents=True, exist_ok=True)
                        _ak = _ssh_dir / "authorized_keys"
                        _ak.write_text(pubkey + "\\n", encoding="utf-8")
                        _sp.run(["chown", "-R", f"{user}:{user}", str(_ssh_dir)], check=False)
                        _sp.run(["chmod", "700", str(_ssh_dir)], check=False)
                        _sp.run(["chmod", "600", str(_ak)], check=False)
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
        while not stop_ev.is_set() and not qwen_idle.closed and not qwen_idle.releasing:
            ws = None
            try:
                ws = _MiniWSClient(tunnel_url, tunnel_token, timeout=15.0)
                ws.send_json({"type": "hello", "gpu": gpu_name, "parallel": int(parallel), "version": 1})
                ready_ev.set()
                backoff = 1.5
                pending_bin = {}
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
                    try:
                        sock = _tsocket.create_connection((host, int(port)), timeout=5.0)
                        sock.settimeout(None)
                        qwen_idle.begin()
                        with tcp_lock:
                            tcp_streams[sid] = sock
                        ws_ref.send_json({"type": "tcp_opened", "id": sid})
                        while not stop_ev.is_set():
                            data = sock.recv(16384)
                            if not data:
                                break
                            ws_ref.send_binary(sid, 3, data)
                    except Exception:
                        pass
                    finally:
                        _close_tcp_stream(sid)
                        try:
                            ws_ref.send_json({"type": "tcp_close", "id": sid})
                        except Exception:
                            pass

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
                try:
                    for _sid in list(tcp_streams.keys()):
                        _close_tcp_stream(_sid)
                except Exception:
                    pass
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
import base64
import hashlib
import io
import os
import threading
from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

KEY = os.environ["QWEN_API_KEY"]
REPO_ID = {repo_id!r}
VOICES_DIR = Path(os.environ["QWEN_DIR"]) / "voices"
VOICES_DIR.mkdir(parents=True, exist_ok=True)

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
    voice_id = (body.get("voice_id") or "").strip()
    if isinstance(ref_b64, str) and ref_b64.strip():
        raw = base64.b64decode(ref_b64)
        vid = voice_id or hashlib.sha256(raw).hexdigest()[:16]
        vpath = VOICES_DIR / f"{{vid}}.wav"
        if not vpath.exists():
            vpath.write_bytes(raw)
        return str(vpath), prompt_text
    if voice_id:
        vpath = VOICES_DIR / f"{{voice_id}}.wav"
        if vpath.exists():
            return str(vpath), prompt_text
    return None, None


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
    ref_path, prompt_text = _resolve_ref_wav(body)

    gen_kwargs = {{"text": text, "cfg_value": cfg_val, "inference_timesteps": steps}}
    if ref_path:
        gen_kwargs["reference_wav_path"] = ref_path
        if prompt_text:
            gen_kwargs["prompt_wav_path"] = ref_path
            gen_kwargs["prompt_text"] = prompt_text

    if fmt == "wav":
        with _model_lock:
            pieces = [np.asarray(c, dtype=np.float32).reshape(-1) for c in model.generate_streaming(**gen_kwargs)]
        full = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        full = _resample_f32(full, NATIVE_SR, target_sr)
        buf = io.BytesIO()
        sf.write(buf, full, target_sr, format="WAV", subtype="PCM_16")
        return Response(
            content=buf.getvalue(),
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
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel={parallel!r}, gpu_name=hardware, local_bases=local_bases)
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()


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
import base64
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
    raw = base64.b64decode(img_b64)
    aid = str(body.get("avatar_id") or hashlib.sha256(raw).hexdigest()[:16])
    use_crop = bool(body.get("use_face_crop", False))
    p = _prepare_avatar_entry(aid, raw, use_face_crop=use_crop)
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
    try:
        upstream = _rq.post(
            "http://127.0.0.1:18081/v1/audio/speech",
            data=body,
            headers={{"Authorization": f"Bearer {{KEY}}", "Content-Type": "application/json"}},
            stream=True,
            timeout=(5, 120),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Co-located TTS sidecar unavailable: {{exc}}")
    if not upstream.ok:
        content = upstream.content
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


@app.post("/v1/avatar/render")
async def render_avatar(req: Request):
    _check_key(req)
    meta_b64 = req.headers.get("X-Avatar-Meta", "")
    meta = json.loads(base64.b64decode(meta_b64).decode("utf-8")) if meta_b64 else {{}}
    raw_audio = await req.body()
    if not raw_audio:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    avatar_id = str(meta.get("avatar_id") or "default")
    if avatar_id not in _avatar_cache:
        img_b64 = meta.get("image_b64")
        if not img_b64:
            raise HTTPException(status_code=404, detail=f"Avatar '{{avatar_id}}' not prepared; call /v1/avatar/prepare or pass image_b64.")
        _prepare_avatar_entry(avatar_id, base64.b64decode(img_b64), use_face_crop=bool(meta.get("use_face_crop", False)))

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

    mp4_bytes = _encode_frames_to_mp4(frames_np, orig_audio, orig_sr, fps=fps)
    return Response(
        content=mp4_bytes,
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
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel={parallel!r}, gpu_name=hardware, local_bases=local_bases)
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()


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
        print("正在安装 OpenSSH Server（仅监听 127.0.0.1:2222）…", flush=True)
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


def build_remote_bootstrap_script(
    *,
    requested_gpu: str,
    idle_minutes: int,
    keep_alive: bool,
    max_concurrency: int = 1,
    probe_question: str = "请只回复就绪。",
    bin_cache_url: str = "",
    bin_cache_token: str = "",
    tunnel_url: str = "",
    tunnel_token: str = "",
    verify_mode: str = "fast",
    model_profile: ModelProfile | None = None,
) -> str:
    """Build the self-contained Python program executed inside the Colab kernel on startup."""
    profile = model_profile or ModelProfile()
    if profile.engine == "laya":
        return build_laya_bootstrap_script(
            requested_gpu=requested_gpu,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            max_concurrency=max_concurrency,
            tunnel_url=tunnel_url,
            tunnel_token=tunnel_token,
            model_profile=profile,
        )
    if profile.engine == "tts":
        return build_tts_bootstrap_script(
            requested_gpu=requested_gpu,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            max_concurrency=max_concurrency,
            tunnel_url=tunnel_url,
            tunnel_token=tunnel_token,
            model_profile=profile,
        )
    if profile.engine == "flashhead":
        return build_flashhead_bootstrap_script(
            requested_gpu=requested_gpu,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            max_concurrency=max_concurrency,
            tunnel_url=tunnel_url,
            tunnel_token=tunnel_token,
            model_profile=profile,
        )
    if profile.engine == "ssh":
        return build_ssh_bootstrap_script(
            requested_gpu=requested_gpu,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            max_concurrency=max_concurrency,
            tunnel_url=tunnel_url,
            tunnel_token=tunnel_token,
            model_profile=profile,
        )
    script_literal = json.dumps(DEPLOY_QWEN4_SH)
    parallel = max(1, int(max_concurrency))
    fallback_ctx = 1048576 if requested_gpu in ("A100", "H100") else 131072
    monitor_inline = build_monitor_script()
    return dedent(f"""
import json
import os
from pathlib import Path
import shutil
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

root = Path("/content/qwen4-ja")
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

try:
    _vram_mib = int(float(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]))
except Exception:
    _vram_mib = 0

if _vram_mib >= 70000:
    _auto_ctx = 1048576
    _kv_type = "q8_0"
elif _vram_mib >= 38000:
    _auto_ctx = 1048576
    _kv_type = "q4_0"
elif _vram_mib >= 22000:
    _auto_ctx = 131072
    _kv_type = "q4_0"
elif _vram_mib > 0:
    _auto_ctx = 32768
    _kv_type = "q4_0"
else:
    _auto_ctx = {int(fallback_ctx)!r}
    _kv_type = "q4_0"

_parallel = {parallel!r}
_kv_mode = "kv-unified" if _parallel > 1 else "single-slot"
print(f"默认模型：{profile.alias}（{profile.repo}），上下文 {{_auto_ctx}} tokens（KV={{_kv_type}} · {{_kv_mode}}，并发槽位 {{_parallel}}，思考={profile.reasoning}/{profile.reasoning_effort}）", flush=True)

free_gib = shutil.disk_usage(root).free / 2**30
print(f"本地磁盘可用 {{free_gib:.1f}} GiB", flush=True)
env = {{
    **os.environ,
    "QWEN_DIR": str(root),
    "QWEN_BIND": "127.0.0.1",
    "QWEN_PORT": "18080",
    "QWEN_MODEL_ALIAS": {profile.alias!r},
    "QWEN_MODEL_REPO": {profile.repo!r},
    "QWEN_MODEL_FILE": {profile.filename!r},
    "QWEN_MODEL_REV": {profile.revision!r},
    "QWEN_MODEL_SIZE": {str(profile.size_bytes)!r},
    "QWEN_MODEL_DIGEST": {profile.sha256!r},
    "QWEN_OFFLOAD_PATTERN": {profile.offload_pattern!r},
    "QWEN_PREPARE_MARKER": {profile.cache_marker!r},
    "QWEN_CTX": str(_auto_ctx),
    "QWEN_KV_TYPE": _kv_type,
    "QWEN_KV_UNIFIED": "auto",
    "QWEN_REASONING": {profile.reasoning!r},
    "QWEN_REASONING_EFFORT": {profile.reasoning_effort!r},
    "QWEN_REASONING_FORMAT": "deepseek",
    "QWEN_PARALLEL": str(_parallel),
    "QWEN_VERIFY_MODE": {verify_mode!r},
    "QWEN_CACHE_URL": {bin_cache_url!r},
    "QWEN_CACHE_TOKEN": {bin_cache_token!r},
    "QWEN_KEY_FILE": str(root / "upstream.key"),
}}
installer = root / "deploy-qwen4.sh"
installer.write_text({script_literal}, encoding="utf-8")

{SESSION_INFERENCE_PY}

{DIRECT_TUNNEL_AGENT_PY}

print("COLABPANEL_POLICY " + json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
ask({probe_question!r})
if {tunnel_url!r} and {tunnel_token!r}:
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel={parallel!r}, gpu_name=hardware, local_bases=local_bases)
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()


def build_policy_update_script(*, idle_minutes: int, keep_alive: bool) -> str:
    """Lightweight cell script to toggle keep-alive or update idle minutes on a live kernel."""
    return dedent(f"""
import json as _json
if "qwen_idle" in globals():
    if hasattr(qwen_idle, "set_keep_alive"):
        qwen_idle.configure({int(idle_minutes) * 60}, keep_alive={bool(keep_alive)!r})
        print("COLABPANEL_POLICY " + _json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
    else:
        qwen_idle.configure(365 * 86400 if {bool(keep_alive)!r} else {int(idle_minutes) * 60})
        print("COLABPANEL_POLICY " + _json.dumps({{"keep_alive": {bool(keep_alive)!r}, "idle_minutes": {int(idle_minutes)}}}, ensure_ascii=False), flush=True)
else:
    print("COLABPANEL_NO_GUARD", flush=True)
""").lstrip()


def build_heartbeat_script(*, restore_remaining_seconds: float | None = None) -> str:
    """Silent Jupyter kernel heartbeat to prevent Google Colab's ~20m headless idle kill without resetting IdleRelease."""
    restore_val = None if restore_remaining_seconds is None else round(max(0.0, float(restore_remaining_seconds)), 1)
    return dedent(f"""
import json as _json
import time as _time
from pathlib import Path as _Path
_hb_meta = {{"ready": False, "keep_alive": None, "deadline_in": None, "unhooked_legacy": False}}
if "qwen_idle" in globals():
    if hasattr(qwen_idle, "mark_silent_cell"):
        qwen_idle.mark_silent_cell()
    # Self-heal legacy kernels: detach IPython cell hooks so colab-cli's hidden os.chdir('/content') preamble never resets IdleRelease.
    try:
        _ip = get_ipython()
        _cbs = getattr(getattr(_ip, "events", None), "callbacks", {{}})
        _removed = False
        for _ev_name in ("pre_run_cell", "post_run_cell"):
            _lst = _cbs.get(_ev_name)
            if isinstance(_lst, list):
                _before = len(_lst)
                _lst[:] = [fn for fn in _lst if getattr(fn, "__self__", None) is not qwen_idle]
                if len(_lst) < _before:
                    _removed = True
        if _removed:
            _hb_meta["unhooked_legacy"] = True
            with qwen_idle.lock:
                # Undo active increment from pre_run_cell of this very cell since post_run_cell was just detached.
                qwen_idle.active = max(0, qwen_idle.active - 1)
                _restore_rem = {restore_val!r}
                if (not qwen_idle.keep_alive) and _restore_rem is not None:
                    qwen_idle.deadline = min(qwen_idle.deadline, _time.monotonic() + float(_restore_rem))
                qwen_idle.lock.notify_all()
    except Exception:
        pass
    try:
        with qwen_idle.lock:
            _hb_meta["keep_alive"] = bool(qwen_idle.keep_alive)
            if not qwen_idle.keep_alive:
                _hb_meta["deadline_in"] = round(max(0.0, qwen_idle.deadline - _time.monotonic()), 1)
    except Exception:
        pass
if "model_is_ready" in globals() and "env" in globals():
    try:
        _key = _Path(env["QWEN_KEY_FILE"]).read_text().strip().splitlines()[0]
        _hb_meta["ready"] = bool(model_is_ready({{"Authorization": "Bearer " + _key}}))
    except Exception:
        _hb_meta["ready"] = False
print("COLABPANEL_HEARTBEAT " + _json.dumps(_hb_meta, ensure_ascii=False), flush=True)
""").lstrip()
