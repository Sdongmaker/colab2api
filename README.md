<div align="center">

# Colab2API

**Turn Multi-Account Google Colab GPUs into a Unified, Load-Balanced OpenAI-Compatible LLM API Gateway**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

**English** | [简体中文](README.zh-CN.md)

</div>

---

## Overview

**Colab2API** orchestrates GPUs (H100 / A100 / G4 / L4 / T4) across multiple Google Colab accounts and exposes them as a unified, production-ready **multi-engine AI gateway** — supporting OpenAI-compatible LLMs (`llama.cpp` `/v1/models`, `/v1/chat/completions` with streaming SSE), **Laya** (`/v1/systemone` + OpenAI chat adapter), **VoxCPM2** streaming voice-cloning TTS (`/v1/audio/speech`), **SoulX-FlashHead** real-time talking-head rendering (`/v1/avatar/*`), **JoyAI-Video-Edit** real-time V2V streaming (`/v1/v2v/*`), and isolated **SSH Dev-Box** GPU leases — managed through a lightweight Web Control Panel.

It plugs directly into **New API**, **One API**, **Open WebUI**, **Cherry Studio**, **Cursor**, OBS/RTMP live pipelines, or any OpenAI SDK client, while protecting your Compute Units (CU) with idle auto-release, GPU telemetry, scoped batch stop previews, and automatic failover.

## Key Features

- **Multi-Account & Multi-GPU Elastic Pool**: Manage multiple Google Colab accounts with real-time CU balance, burn rate (CU/hour), account aliases, per-account HTTP/SOCKS5 proxy support (`pip install -e ".[socks]"`), and concurrent multi-GPU scheduling.
- **Multi-Engine GPU Workloads**:
  - **LLM (`llama_cpp`)**: Qwen4-35B-A3B (MXFP4 / Atomic Q8_0 split GGUF + LoRA), Qwen3-14B, or custom HuggingFace GGUFs with Flash Attention, KV cache quantization, up to 1M context, and `reasoning_effort` mapping.
  - **Laya (`laya`)**: Adaptive multi-replica decision engine (`/v1/systemone` + OpenAI chat wrapper).
  - **TTS (`tts`)**: OpenBMB VoxCPM2 2B multilingual voice-cloning streaming audio (`/v1/audio/speech`).
  - **Avatar (`flashhead`)**: SoulX-FlashHead Pro/Lite real-time lip-sync rendering (`/v1/avatar/prepare`, `/v1/avatar/render`, plus optional H100 sidecar TTS).
  - **Live V2V (`joyai`)**: JoyAI-Video-Edit v1.1 480p/720p streaming video edit on H100/G4 via authenticated HTTP/WS proxy (`/v1/v2v/*`) and OBS/RTMP bridge (`scripts/joyai_rtmp_bridge.py`, see [JoyAI Live Guide](docs/JOYAI-LIVE-GUIDE.zh-CN.md)).
  - **SSH Dev-Box (`ssh-dev`)**: Isolated Ubuntu + GPU + OpenSSH container over reverse WS TCP forwarding (enable ports with `docker-compose.ssh.yml`).
- **Exclusive Leases & Zero-Leakage Sharing**: Assign individual GPUs as exclusive/shared API keys (`sk-share-*`) or SSH dev-boxes with TTL, auto-stop on expiry, renewal, and isolated `/s/{token}` member status pages (never exposes Google accounts, CU balance, or other workers).
- **Cluster Orchestrator & Auto-Hunting Sniper**: Maintain target replicas across accounts with GPU priority lists, pause/resume/cancel hunting, and optional **Bark** push notifications.
- **Modern Live Console & Observability**: Real-time SSE status feed (`/api/events` with automatic polling fallback; `/preview` & `/classic` views; `console-classic`/`console-polling` switches), **Online Playground**, **Service Quality** metrics, **CU Usage** charts & alert inbox, **Deployment Templates**, **Scoped Stop-All Preview**, and panel `/v1/*` pass-through proxy.
- **Direct RFC 6455 WebSocket Reverse Tunnel & Signed CUDA Binary Cache**: Zero-dependency WS reverse tunnel with automatic token refresh for long `keep_alive` sessions, plus signed per-SM-architecture binary caching (`sm_80`, `sm_90`, `sm_120`, etc.) and 16-thread model downloads.
- **Headless Two-Step OAuth (PKCE), Cost Guard & Non-Disruptive Hot-Reload**: Paste-callback OAuth, per-worker idle auto-release (`10m` default) or Keep-Alive mode, `SIGHUP`/API graceful drain + SQLite checkpoint/resume, and Fernet / Windows DPAPI encrypted credential vault.

## Architecture

```mermaid
flowchart LR
    Client["OpenAI Clients / New API / One API"]
    Browser["Browser / Automation Scripts"]

    subgraph Server["Colab2API Server (Docker / Host)"]
        Panel["Web Control Panel :38542\n(FastAPI + Auth + OAuth + Binary Cache)"]
        Gateway["OpenAI Gateway :38541\n(Load Balancer + Queue + SSE)"]
        Hub["Direct WS Tunnel Hub\n& Cluster Orchestrator"]
        Vault["Encrypted Vault & SQLite\n(Fernet / DPAPI)"]
    end

    subgraph Colab["Google Colab Multi-Account GPUs"]
        W1["Account A · A100\nllama-server + WS Agent"]
        W2["Account B · H100\nllama-server + WS Agent"]
        W3["Account C · A100\nllama-server + WS Agent"]
    end

    Client -->|"Bearer API Key"| Gateway
    Browser -->|"Access Key"| Panel
    Gateway <--> Hub
    Panel <--> Hub
    Panel <--> Vault
    W1 <-->|"RFC 6455 Reverse WS"| Hub
    W2 <-->|"RFC 6455 Reverse WS"| Hub
    W3 <-->|"RFC 6455 Reverse WS"| Hub
```

## Quick Start

### Option A: Docker Compose (Recommended for 24/7 Deployment)

```bash
git clone https://github.com/Sdongmaker/colab2api.git
cd colab2api

# 1. Create environment configuration
cp .env.example .env
chmod 600 .env
```

Generate strong random keys and fill in `.env`:

```bash
python3 -c "import secrets; print('COLAB_PANEL_ACCESS_KEY=' + secrets.token_urlsafe(32))"
python3 -c "import secrets; print('COLAB_PANEL_MASTER_KEY=' + secrets.token_urlsafe(32))"
```

Start the service:

```bash
mkdir -p data && chmod 700 data
docker compose up -d --build
```

Open `http://<your-server-ip>:38542` and sign in with your `COLAB_PANEL_ACCESS_KEY`.

> For reverse-proxy HTTPS setup, New API Docker internal networking, backup/restore, and troubleshooting, see the full **[Deployment & Operations Guide](docs/DEPLOYMENT.md)**.

### Option B: Local Run (Windows / Linux / macOS)

Requires **Python 3.12+** and [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) (installed automatically in Docker; on Windows it can run natively or via WSL).

```bash
git clone https://github.com/Sdongmaker/colab2api.git
cd colab2api

# Create virtual environment & install
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python google-colab-cli==0.8.1

# Start Web Control Panel (listens on 127.0.0.1:38542 by default)
.venv/bin/python -m colab_panel --open
```

On Windows PowerShell:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.\start-panel.ps1 -Open
```

## Adding Accounts & Launching GPUs

1. **Configure OAuth Client & Scopes**: Place both `oauth-client.json` (Google Desktop OAuth client) and `oauth-scopes.json` (JSON array of required OAuth scopes) in the data directory (`./data/` for Docker, or `%LOCALAPPDATA%\Colab2API\` on Windows).
2. **Add Google Accounts**: Click **"+ 添加" (Add)** → generate the Google OAuth URL → sign in with your browser → paste the redirected callback URL back into the panel.
3. **Launch or Auto-Hunt GPUs**: Pick a GPU (`H100` / `A100` / `G4` / `L4` / `T4`) and model preset (`llama_cpp`, `laya`, `voxcpm2`, `flashhead`, `joyai`, `ssh-dev`), configure idle auto-release (default `10m`), or enable the **Cluster Orchestrator** to maintain a pool of workers across accounts.
4. **Copy Gateway Credentials**: Copy the **Upstream URL**, **Channel Key (`sk-...`)**, and **Model Alias** from the Gateway view (or test directly in the built-in **Playground**).

## Integrating with New API / One API / OpenAI SDK

| Field | Value |
| --- | --- |
| **Channel Type** | `OpenAI` |
| **Base URL** | `http://colab2api:38541` (Docker network) or your public HTTPS tunnel URL |
| **API Key** | Copy `sk-...` from the Web Panel sidebar |
| **Model Name** | `qwen4-ja-fixed` (configurable via `COLAB_MODEL_ALIAS`) |

Example with `curl`:

```bash
curl http://127.0.0.1:38541/v1/chat/completions \
  -H "Authorization: Bearer <your-channel-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-ja-fixed",
    "messages": [{"role": "user", "content": "Hello from Colab2API!"}],
    "stream": true
  }'
```

> **Cost-protection behavior**: When zero GPU workers are ready, `/v1/models` returns `200 OK` while `/v1/chat/completions` returns `503 Service Unavailable` so idle gateways never accidentally burn Compute Units.

## Configuration Reference

| Environment Variable | Default | Description |
| --- | --- | --- |
| `COLAB_PANEL_ROOT` | `%LOCALAPPDATA%\Colab2API` / `~/.colab2api` | Persistent data root (`panel.sqlite3`, OAuth files, encrypted vault, `bin-cache/`). |
| `COLAB_USE_WSL` | `1` (Win) / `0` (Linux) | Run `google-colab-cli` inside WSL on Windows (`0` uses native Python wrapper). |
| `COLAB_PANEL_ACCESS_KEY` | *(empty)* | Enables Web Panel login & API auth (`X-Panel-Key` / `Bearer`). **Required for non-loopback hosts.** |
| `COLAB_PANEL_MASTER_KEY` | *(empty)* | Fernet master key for encrypting OAuth & gateway secrets on Linux/Docker. |
| `COLAB_PANEL_HOST` / `COLAB_PANEL_PORT` | `127.0.0.1` / `38542` | Web Control Panel bind address and port (also proxies `/v1/*` and `/v1/v2v/*`). |
| `COLAB_GATEWAY_HOST` / `COLAB_GATEWAY_PORT` | `127.0.0.1` / `38541` | OpenAI-compatible gateway bind address and port. |
| `COLAB_AUTO_START_GATEWAY` | `1` (Linux) / `0` (Win) | Auto-start the OpenAI gateway on boot. |
| `COLAB_GATEWAY_ADVERTISED_URL` | *(empty)* | Direct internal/public gateway URL displayed in the UI. |
| `COLAB_PANEL_PUBLIC_URL` | *(empty)* | Public URL of the panel (enables direct WS reverse tunnel & signed CUDA binary cache). |
| `COLAB_NEW_API_URL` | *(empty)* | Optional shortcut link to your New API / One API admin panel. |
| `COLAB_MODEL_ALIAS` | `qwen4-ja-fixed` | Initial OpenAI model alias when no profile is saved in the DB (saved panel profile takes precedence). |
| `COLAB_BARK_URL` | *(empty)* | Optional [Bark](https://github.com/Finb/Bark) endpoint for GPU acquisition & alert pushes. |
| `COLAB_GATEWAY_QUEUE_TIMEOUT` | `60` | Max seconds a request waits in queue when all GPU slots are busy. |
| `COLAB_GATEWAY_MAX_QUEUE` | `0` *(auto)* | Max queued requests (`0` = dynamic per-engine capacity limit). |
| `COLAB_SSH_LISTEN_HOST` | `127.0.0.1` (host) / `0.0.0.0` (Docker) | Bind address for SSH dev-box TCP forwarders (`22100–22199`). |
| `COLAB_TUNNEL_TOKEN_TTL_SECONDS` | `604800` *(7d)* | Worker WS tunnel token lifetime (long-lived workers auto-refresh in-band). |
| `COLAB_OAUTH_REDIRECT_URI` | `http://localhost:38542/oauth/callback` | OAuth desktop callback URI used in two-step paste flow. |

## Project Structure

```text
colab2api/
├── src/colab_panel/
│   ├── app.py                # FastAPI Web Control Panel, Auth, Internal WS, Cache & /v1/* proxy
│   ├── gateway.py            # Multi-account, multi-GPU OpenAI/Laya/TTS/Avatar HTTP gateway
│   ├── gateway_ui.py         # Model availability projection, quality metrics & Online Playground
│   ├── v2v_proxy.py          # Authenticated HTTP & WebSocket reverse proxy for JoyAI V2V
│   ├── cluster.py            # Cross-account multi-GPU replica orchestrator
│   ├── runtime.py            # Async GPU worker lifecycle state machine, sniper & hot-reload
│   ├── worker_tunnel.py      # Direct WS reverse tunnel hub, RPC & SSH/V2V TCP forwarding
│   ├── operations.py         # Scoped batch stop previews, one-shot execution & lease renewals
│   ├── workflows.py          # Deployment templates, worker naming/pinning & idempotent claims
│   ├── insights.py           # Opt-in CU usage sampling, timeline & alert inbox
│   ├── live.py               # Bounded SSE status event feed (/api/events)
│   ├── model_config.py       # Persisted model profiles & 12 built-in engine presets
│   ├── notebook.py           # Engine dispatch entrypoint + policy/heartbeat cell builders
│   ├── notebook_common.py    # Shared IdleRelease guard, WS tunnel agent & telemetry script
│   ├── notebook_llama_cpp.py # llama.cpp build/cache/download/serve bootstrap
│   ├── notebook_laya.py      # Laya multi-replica decision engine bootstrap
│   ├── notebook_tts.py       # OpenBMB VoxCPM2 streaming voice-cloning TTS bootstrap
│   ├── notebook_flashhead.py # SoulX-FlashHead real-time talking-head bootstrap
│   ├── notebook_joyai.py     # JoyAI-Video-Edit v1.1 streaming V2V bootstrap (H100/G4)
│   ├── notebook_ssh.py       # Isolated OpenSSH GPU dev-box bootstrap
│   ├── bin_cache.py          # Signed per-CUDA-arch binary cache (llama-server & joyomni_ops)
│   ├── colab_api.py          # Google Colab CU balance, GPU catalog & active runtime API
│   ├── oauth.py              # Two-step PKCE OAuth flow
│   ├── storage.py            # Cross-platform Fernet / Windows DPAPI encrypted vault
│   ├── db.py                 # SQLite repository (accounts, workers, leases, samples, settings)
│   ├── notify.py             # Bark push notification client
│   ├── tunnel.py             # Optional Cloudflare / localhost.run quick tunnel fallback
│   ├── cli_wrapper.py        # Native Linux per-account google-colab-cli wrapper
│   ├── keyring_backend.py    # Fernet-backed keyring backend for google-colab-cli
│   └── static/               # Zero-build vanilla HTML/CSS/JS Console & /s/{token} share page
├── scripts/
│   └── joyai_rtmp_bridge.py  # OBS / RTMP / Camera live streaming & audio-sync bridge for JoyAI
├── tests/                    # Pytest unit/regression suite (11 files) + Playwright browser_regression.py
├── docs/
│   ├── DEPLOYMENT.md         # Production deployment & operations guide (English)
│   ├── DEPLOYMENT.zh-CN.md   # Production deployment & operations guide (Chinese)
│   ├── JOYAI-LIVE-GUIDE.zh-CN.md # JoyAI V2V live streaming & RTMP bridge guide
│   ├── REPAIR-PLAN.zh-CN.md  # Hardening & verification checklist
│   └── UX-IMPLEMENTATION-PLAN.zh-CN.md # Console UX architecture & plan
├── Dockerfile
├── docker-compose.yml
├── docker-compose.ssh.yml    # Optional SSH dev-box port-mapping overlay (22100-22199)
├── start-panel.ps1
└── pyproject.toml
```

## Development & Testing

```bash
# Run linter across src, tests, and scripts
ruff check src tests scripts

# Run isolated pytest suite (never touches real data/)
pytest -v

# Run headless Playwright browser regression (uses isolated temp fixture)
python -m tests.browser_regression --channel chrome
```

## Disclaimer & Responsible Use

- This project is designed to help users manage **their own** Google Colab Compute Units (CU) and legitimate Colab Pro / Pro+ / Pay-As-You-Go quotas more efficiently.
- Please review and comply with the [Google Colab Terms of Service](https://research.google.com/colaboratory/faq.html) and the license of any model weights you deploy.
- Never commit `.env`, `data/`, `oauth-client.json`, `*.enc`, `*.dpapi`, or `*.sqlite3` files to version control.

## Contributing & License

Issues, feature requests, and Pull Requests are welcome! If you find **Colab2API** useful, please give it a star on GitHub.

Licensed under the [MIT License](LICENSE).
