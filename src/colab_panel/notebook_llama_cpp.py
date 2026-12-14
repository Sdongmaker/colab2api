"""Build the llama.cpp bootstrap program for a Colab GPU kernel."""

from __future__ import annotations

import json
from textwrap import dedent

from .config import MODEL_ALIAS
from .model_config import ModelProfile
from .notebook_common import DIRECT_TUNNEL_AGENT_PY, IDLE_GUARD_PY, build_monitor_script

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
shard2_size=${QWEN_SHARD2_SIZE:-0}
shard2_digest=${QWEN_SHARD2_DIGEST:-""}
lora_file=${QWEN_LORA_FILE:-""}
local_lora_file=""
if [[ -n "$lora_file" ]]; then
    local_lora_file=$(basename "$lora_file")
fi
lora_size=${QWEN_LORA_SIZE:-0}
lora_digest=${QWEN_LORA_DIGEST:-""}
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

DL_REL_FILES=()
DL_LOCAL_FILES=()
DL_SIZES=()
DL_DIGESTS=()

resolve_remote_size_for() {
    local url="$1"
    local label="$2"
    local resolved
    resolved=$(python3 - "$url" <<'PY'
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
    [[ "$resolved" =~ ^[1-9][0-9]*$ ]] || fail "无法从 HuggingFace 获取模型体积，请检查仓库与文件名：$repo / $label"
    echo "$resolved"
}

build_download_manifest() {
    DL_REL_FILES=()
    DL_LOCAL_FILES=()
    DL_SIZES=()
    DL_DIGESTS=()
    local s1="$size"
    if [[ ! "$s1" =~ ^[1-9][0-9]*$ ]]; then
        s1=$(resolve_remote_size_for "$model_url" "$file")
        size="$s1"
    fi
    DL_REL_FILES+=("$file")
    DL_LOCAL_FILES+=("$local_file")
    DL_SIZES+=("$s1")
    DL_DIGESTS+=("$digest")

    if [[ "$file" =~ ^(.*)-00001-of-([0-9]{5})\.gguf$ ]]; then
        local prefix="${BASH_REMATCH[1]}"
        local total_str="${BASH_REMATCH[2]}"
        local total_num=$((10#$total_str))
        local idx shard_rel shard_local shard_url s_sz s_dg
        for (( idx=2; idx<=total_num; idx++ )); do
            printf -v shard_rel "%s-%05d-of-%s.gguf" "$prefix" "$idx" "$total_str"
            shard_local=$(basename "$shard_rel")
            shard_url="https://huggingface.co/$repo/resolve/$revision/$shard_rel?download=true"
            s_sz=0
            s_dg=""
            if (( idx == 2 )) && [[ "$shard2_size" =~ ^[1-9][0-9]*$ ]]; then
                s_sz="$shard2_size"
                s_dg="$shard2_digest"
            else
                s_sz=$(resolve_remote_size_for "$shard_url" "$shard_rel")
            fi
            DL_REL_FILES+=("$shard_rel")
            DL_LOCAL_FILES+=("$shard_local")
            DL_SIZES+=("$s_sz")
            DL_DIGESTS+=("$s_dg")
        done
    fi

    if [[ -n "$lora_file" ]]; then
        local lora_url="https://huggingface.co/$repo/resolve/$revision/$lora_file?download=true"
        local l_sz="$lora_size"
        if [[ ! "$l_sz" =~ ^[1-9][0-9]*$ ]]; then
            l_sz=$(resolve_remote_size_for "$lora_url" "$lora_file")
            lora_size="$l_sz"
        fi
        DL_REL_FILES+=("$lora_file")
        DL_LOCAL_FILES+=("$local_lora_file")
        DL_SIZES+=("$l_sz")
        DL_DIGESTS+=("$lora_digest")
    fi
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
    local expected_size="${2:-$size}"
    local expected_digest="${3:-$digest}"
    local actual_size
    actual_size=$(stat -c %s "$target")
    if [[ "$actual_size" != "$expected_size" ]]; then
        echo "文件大小不匹配（$target：实得 $actual_size，预期 $expected_size）。" >&2
        return 1
    fi
    python3 - "$target" <<'PY'
import sys
with open(sys.argv[1], "rb") as f:
    magic = f.read(4)
if magic != b"GGUF":
    raise SystemExit("文件头不是有效 GGUF 格式。")
PY
    if [[ "$verify_mode" == "strict" && -n "$expected_digest" ]]; then
        local actual
        actual=$(sha256sum "$target")
        if [[ "${actual%% *}" != "$expected_digest" ]]; then
            echo "SHA-256 严格校验未通过（$target）。" >&2
            return 1
        fi
    fi
    return 0
}

download_single_file() {
    local item_rel="$1"
    local item_local="$2"
    local item_size="$3"
    local item_digest="$4"
    local item_url="https://huggingface.co/$repo/resolve/$revision/$item_rel?download=true"
    local part="$root/$item_local.part"
    if [[ -f "$root/$item_local" ]]; then
        if verify_model_file "$root/$item_local" "$item_size" "$item_digest"; then
            echo "权重文件已就绪（复用本地文件：$item_local）。"
            return 0
        fi
        fail "已有权重校验失败，请移走 $root/$item_local 后重试。"
    fi

    if [[ ! -f "$part" || "$(stat -c %s "$part")" != "$item_size" ]]; then
        if command -v aria2c >/dev/null 2>&1; then
            echo "使用 aria2c 16 线程高速拉取权重（$item_local）…"
            aria2c -x 16 -s 16 -k 16M --file-allocation=none --continue=true \
                --summary-interval=15 --console-log-level=warn \
                -d "$root" -o "$item_local.part" "$item_url"
        else
            echo "使用多线程 HTTP Range 高速拉取权重（$item_local）…"
            python3 - "$item_url" "$part" "$item_size" <<'PY' || \
                curl --fail --silent --show-error --location --retry 4 --connect-timeout 25 --continue-at - \
                    --output "$part" "$item_url"
import concurrent.futures
import os
import sys
import time
import requests

url, dest, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.monotonic()

head = requests.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, stream=True, timeout=25)
final_url = head.url
content_range = head.headers.get("Content-Range", "")
head.close()

if head.status_code != 206 or f"/{expected}" not in content_range:
    raise SystemExit(2)

fd = os.open(dest, os.O_CREAT | os.O_RDWR, 0o600)
try:
    os.ftruncate(fd, expected)
    workers = min(16, max(1, (expected + 1048575) // 1048576))
    part_size = (expected + workers - 1) // workers
    ranges = [
        (i * part_size, min(expected - 1, (i + 1) * part_size - 1))
        for i in range(workers)
        if i * part_size <= expected - 1
    ]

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
label = os.path.basename(dest)[:-5] if dest.endswith(".part") else os.path.basename(dest)
print(f"{label}（{expected / 1073741824:.2f} GiB）下载完成，用时 {elapsed:.1f}s（均值 {expected / 1048576 / elapsed:.0f} MiB/s）。", flush=True)
PY
        fi
    fi

    if ! verify_model_file "$part" "$item_size" "$item_digest"; then
        rm -f -- "$part"
        fail "权重下载校验失败（$item_local），已清理临时文件，请重试。"
    fi
    mv -- "$part" "$root/$item_local"
    echo "权重文件校验通过：$item_local（模式：$verify_mode）。"
}

download_model() {
    local idx
    for idx in "${!DL_REL_FILES[@]}"; do
        download_single_file "${DL_REL_FILES[$idx]}" "${DL_LOCAL_FILES[$idx]}" "${DL_SIZES[$idx]}" "${DL_DIGESTS[$idx]}"
    done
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
    build_download_manifest
    local idx item_local item_size item_part item_already remaining=0
    for idx in "${!DL_LOCAL_FILES[@]}"; do
        item_local="${DL_LOCAL_FILES[$idx]}"
        item_size="${DL_SIZES[$idx]}"
        item_part="$root/$item_local.part"
        item_already=0
        if [[ -f "$root/$item_local" ]]; then
            item_already=$(stat -c %s "$root/$item_local")
        elif [[ -f "$item_part" ]]; then
            item_already=$(stat -c %s "$item_part")
        fi
        if (( item_size > item_already )); then
            remaining=$(( remaining + item_size - item_already ))
        fi
    done
    storage=$(df -B1 --output=avail "$root" | tail -1)
    (( storage >= remaining + 5*1024*1024*1024 )) || fail '磁盘不足。请为剩余下载量及至少 5 GiB 编译空间留出余量。'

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
    if [[ "$file" =~ ^(.*)-00001-of-([0-9]{5})\.gguf$ ]]; then
        local prefix="${BASH_REMATCH[1]}"
        local total_str="${BASH_REMATCH[2]}"
        local total_num=$((10#$total_str))
        local idx shard_rel shard_local
        for (( idx=2; idx<=total_num; idx++ )); do
            printf -v shard_rel "%s-%05d-of-%s.gguf" "$prefix" "$idx" "$total_str"
            shard_local=$(basename "$shard_rel")
            [[ -f "$root/$shard_local" ]] || fail "缺少分片文件 $shard_local，请先运行 prepare。"
        done
    fi
    export LD_LIBRARY_PATH="$bindir:${LD_LIBRARY_PATH:-}"
    local kv_type="${QWEN_KV_TYPE:-q8_0}"
    local parallel="${QWEN_PARALLEL:-1}"
    local kv_unified="${QWEN_KV_UNIFIED:-auto}"
    local extra_args=()
    if [[ -n "$lora_file" ]]; then
        [[ -f "$root/$local_lora_file" ]] || fail "缺少 LoRA 文件 $local_lora_file，请先运行 prepare。"
        extra_args+=(--lora "$root/$local_lora_file")
    fi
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
        _cfg_sig = f"{{env.get('QWEN_MODEL_ALIAS', '')}}:{{env.get('QWEN_MODEL_FILE', '')}}:{{env.get('QWEN_LORA_FILE', '')}}:{{_want_ctx}}:{{env.get('QWEN_KV_TYPE', 'q8_0')}}:{{env.get('QWEN_PARALLEL', '1')}}:{{env.get('QWEN_REASONING', 'on')}}:{{env.get('QWEN_REASONING_EFFORT', 'low')}}"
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
        f"{{env.get('QWEN_MODEL_ALIAS', '')}}:{{env.get('QWEN_MODEL_FILE', '')}}:{{env.get('QWEN_LORA_FILE', '')}}:{{env.get('QWEN_CTX', '1048576')}}:{{env.get('QWEN_KV_TYPE', 'q8_0')}}:{{env.get('QWEN_PARALLEL', '1')}}:{{env.get('QWEN_REASONING', 'on')}}:{{env.get('QWEN_REASONING_EFFORT', 'low')}}",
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


def build_llama_cpp_bootstrap_script(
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
    script_literal = json.dumps(DEPLOY_QWEN4_SH)
    parallel = max(1, int(max_concurrency))
    fallback_ctx = 1048576 if requested_gpu in ("A100", "H100") else 131072
    monitor_inline = build_monitor_script()
    lora_note = f"，LoRA={profile.lora_file.rsplit('/', 1)[-1]}" if profile.lora_file else ""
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
print(f"默认模型：{profile.alias}（{profile.repo}{lora_note}），上下文 {{_auto_ctx}} tokens（KV={{_kv_type}} · {{_kv_mode}}，并发槽位 {{_parallel}}，思考={profile.reasoning}/{profile.reasoning_effort}）", flush=True)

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
    "QWEN_SHARD2_SIZE": {str(profile.shard2_size_bytes)!r},
    "QWEN_SHARD2_DIGEST": {profile.shard2_sha256!r},
    "QWEN_LORA_FILE": {profile.lora_file!r},
    "QWEN_LORA_SIZE": {str(profile.lora_size_bytes)!r},
    "QWEN_LORA_DIGEST": {profile.lora_sha256!r},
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
    _tunnel_ok = start_direct_tunnel_agent({tunnel_url!r}, {tunnel_token!r}, parallel={parallel!r}, gpu_name=hardware, local_bases=[local_base])
    print("COLABPANEL_TUNNEL " + ("connected" if _tunnel_ok else "pending"), flush=True)
print("COLABPANEL_STAGE ready", flush=True)
{monitor_inline}
""").lstrip()
