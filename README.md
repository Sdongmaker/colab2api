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

**Colab2API** orchestrates GPUs (H100 / A100 / G4 / L4 / T4) across multiple Google Colab accounts and exposes them as a single, production-ready **OpenAI-compatible API gateway** (`/v1/models`, `/v1/chat/completions` with streaming SSE) — managed through a lightweight Web Control Panel.

It plugs directly into **New API**, **One API**, **Open WebUI**, **Cherry Studio**, **Cursor**, or any OpenAI SDK client, while automatically protecting your Compute Units (CU) with idle auto-release, GPU telemetry, and failover.

## Key Features

- **Multi-Account & Multi-GPU Elastic Pool**: Manage multiple Google Colab accounts with real-time CU balance, burn rate (CU/hour), account aliases, per-account proxy support, and concurrent multi-GPU scheduling.
- **8-GPU Cluster Orchestrator**: Declare a target replica count and GPU priority list (`A100` → `H100`, etc.); the reconciler spreads workers evenly across accounts and replaces dropped GPUs automatically.
- **Auto-Hunting GPU Sniper**: Automatically retries scarce H100/A100 allocations until secured, with instant cancel and optional **Bark** push notifications.
- **Direct RFC 6455 WebSocket Reverse Tunnel**: Zero-dependency reverse tunnel built into the Colab worker for low-latency, subprocess-free parallel streaming and live GPU hardware telemetry (VRAM, utilization, temperature, power).
- **Load-Balanced OpenAI Gateway**: Least-loaded round-robin scheduler with EWMA latency awareness, dynamic request queue, automatic failover, 16 MB request payload support, and streaming SSE.
- **Ultra-Fast Cold Start**:
  - **Signed CUDA Binary Cache** per SM architecture (`sm_80`, `sm_90`, etc.) — reuses compiled `llama-server` binaries in seconds instead of rebuilding from scratch.
  - **16-Thread Parallel Model Download** (`aria2c` / HTTP Range) + fast GGUF header & byte-size verification.
  - **Long-Context Optimized**: Flash Attention, Q8_0 KV cache quantization, up to 1M context window support, and `reasoning_effort` mapping.
- **Headless Two-Step OAuth (PKCE)**: Generate an official Google OAuth URL in the Web UI, authorize in your local browser, and paste the callback URL back — ideal for headless Linux/Docker servers.
- **Cost & Lifecycle Guard**: Configurable per-account idle auto-release (`10m` default) or Keep-Alive mode, plus automatic eviction when Colab reclaims or drops a GPU.
- **Non-Disruptive Hot-Reload**: Supports `SIGHUP` and API-triggered graceful drain + durable SQLite checkpoint/resume without dropping active GPU assignments.
- **Security First**: Zero plaintext credentials on disk — uses **Fernet (AES-128-CBC + HMAC-SHA256)** on Linux/Docker and **Windows DPAPI** on Windows, paired with Access Key authentication (`HttpOnly` cookie / `X-Panel-Key` / `Bearer`) and brute-force rate limiting.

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

1. **Configure OAuth Client**: Place your Google Desktop OAuth `oauth-client.json` in the data directory (`./data/oauth-client.json` for Docker, or `%LOCALAPPDATA%\Colab2API\oauth-client.json` on Windows).
2. **Add Google Accounts**: Click **"+ 添加" (Add)** → generate the Google OAuth URL → sign in with your browser → paste the redirected callback URL back into the panel.
3. **Launch or Auto-Hunt GPUs**: Pick a GPU (`A100` / `H100` / `L4` / `T4`), configure idle auto-release (default `10m`) or enable the **Cluster Orchestrator** to maintain a pool of workers across accounts.
4. **Copy Gateway Credentials**: Copy the **Upstream URL**, **Channel Key (`sk-...`)**, and **Model Alias** from the sidebar.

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
| `COLAB_PANEL_ACCESS_KEY` | *(empty)* | Enables Web Panel login & API auth (`X-Panel-Key` / `Bearer`). **Required for public hosts.** |
| `COLAB_PANEL_MASTER_KEY` | *(empty)* | Fernet master key for encrypting OAuth & gateway secrets on Linux/Docker. |
| `COLAB_PANEL_HOST` / `COLAB_PANEL_PORT` | `127.0.0.1` / `38542` | Web Control Panel bind address and port. |
| `COLAB_GATEWAY_HOST` / `COLAB_GATEWAY_PORT` | `127.0.0.1` / `38541` | OpenAI-compatible gateway bind address and port. |
| `COLAB_AUTO_START_GATEWAY` | `1` (Linux) / `0` (Win) | Auto-start the OpenAI gateway on boot. |
| `COLAB_GATEWAY_ADVERTISED_URL` | *(empty)* | Direct internal/public gateway URL displayed in the sidebar. |
| `COLAB_PANEL_PUBLIC_URL` | *(empty)* | Public URL of the panel (enables direct WS reverse tunnel & signed CUDA binary cache). |
| `COLAB_NEW_API_URL` | *(empty)* | Optional shortcut link to your New API / One API admin panel. |
| `COLAB_MODEL_ALIAS` | `qwen4-ja-fixed` | Exposed OpenAI model identifier. |
| `COLAB_BARK_URL` | *(empty)* | Optional [Bark](https://github.com/Finb/Bark) endpoint for GPU acquisition alerts. |
| `COLAB_GATEWAY_QUEUE_TIMEOUT` | `60` | Max seconds a request waits in queue when all GPU slots are busy. |
| `COLAB_GATEWAY_MAX_QUEUE` | `0` *(auto)* | Max queued requests (`0` = dynamic `max(32, total_capacity * 4)`). |
| `COLAB_OAUTH_REDIRECT_URI` | `http://localhost:38542/oauth/callback` | OAuth desktop callback URI used in two-step paste flow. |

## Project Structure

```text
colab2api/
├── src/colab_panel/
│   ├── app.py              # FastAPI Web Control Panel, Auth, Internal WS & Cache APIs
│   ├── gateway.py          # Multi-account, multi-GPU OpenAI-compatible HTTP gateway
│   ├── cluster.py          # Cross-account multi-GPU replica orchestrator
│   ├── runtime.py          # Async GPU worker lifecycle state machine, sniper & hot-reload
│   ├── worker_tunnel.py    # Direct WebSocket reverse tunnel hub (zero-subprocess RPC/SSE)
│   ├── notebook.py         # Colab runtime bootstrap, idle guard, llama.cpp & WS agent
│   ├── bin_cache.py        # Signed per-CUDA-arch llama-server binary cache
│   ├── colab_api.py        # Google Colab CU balance, GPU catalog & active runtime API
│   ├── oauth.py            # Two-step PKCE OAuth flow
│   ├── storage.py          # Cross-platform Fernet / Windows DPAPI encrypted vault
│   ├── db.py               # SQLite state store (accounts, workers, samples, checkpoints)
│   ├── notify.py           # Bark push notification client
│   ├── tunnel.py           # Optional Cloudflare / localhost.run quick tunnel fallback
│   └── static/             # Lightweight vanilla HTML/CSS/JS Web Dashboard
├── tests/
│   └── test_panel.py       # Unit & integration test suite
├── docs/
│   ├── DEPLOYMENT.md       # Production deployment & operations guide (English)
│   └── DEPLOYMENT.zh-CN.md # Production deployment & operations guide (Chinese)
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Development & Testing

```bash
# Run linter
ruff check src tests

# Run test suite
pytest -v
```

## Disclaimer & Responsible Use

- This project is designed to help users manage **their own** Google Colab Compute Units (CU) and legitimate Colab Pro / Pro+ / Pay-As-You-Go quotas more efficiently.
- Please review and comply with the [Google Colab Terms of Service](https://research.google.com/colaboratory/faq.html) and the license of any model weights you deploy.
- Never commit `.env`, `data/`, `oauth-client.json`, `*.enc`, `*.dpapi`, or `*.sqlite3` files to version control.

## Contributing & License

Issues, feature requests, and Pull Requests are welcome! If you find **Colab2API** useful, please give it a star on GitHub.

Licensed under the [MIT License](LICENSE).
