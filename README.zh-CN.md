<div align="center">

# Colab2API

**将多账号 Google Colab GPU 算力池化为统一、负载均衡的 OpenAI 兼容推理网关**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

[English](README.md) | **简体中文**

</div>

---

## 项目简介

**Colab2API** 可以将多个 Google Colab 账号下的 GPU（H100 / A100 / G4 / L4 / T4）统一纳管为高可用的 **多引擎 AI 算力网关** —— 完整支持 OpenAI 兼容大模型（`llama.cpp` `/v1/models`、`/v1/chat/completions` 流式 SSE）、**Laya** 决策引擎（`/v1/systemone` 与 OpenAI 适配）、**VoxCPM2** 语音克隆流式 TTS（`/v1/audio/speech`）、**SoulX-FlashHead** 实时口型渲染（`/v1/avatar/*`）、**JoyAI-Video-Edit** 实时视频换装/换背景（`/v1/v2v/*`）以及独立 **SSH GPU 开发机**，并提供开箱即用的 Web 实时控制面板。

可直接无缝接入 **New API**、**One API**、**Open WebUI**、**Cherry Studio**、**Cursor**、OBS/RTMP 直播管线或任意 OpenAI SDK 客户端；同时内置空闲自动释放、算力余额监控、批量停卡预览、掉卡自动驱逐与集群自动补齐机制，帮你最大化利用每一份 Colab Compute Units（CU）。

## 核心特性

- **多账号 · 多 GPU 弹性算力池**：统一查看所有账号的 CU 余额、实时消耗速率（CU/小时）、活动实例，支持账号备注、并发一键全刷、单账号独立 HTTP/SOCKS5 代理（`pip install -e ".[socks]"`）。
- **多引擎 GPU 工作负载**：
  - **LLM（`llama_cpp`）**：内置 Qwen4-35B-A3B（MXFP4 / Atomic Q8_0 双分片 + Repair LoRA）、Qwen3-14B 及自定义 HuggingFace GGUF，支持 Flash Attention、KV Cache 量化、1M 上下文与 `reasoning_effort` 映射。
  - **Laya（`laya`）**：按显存自适应多副本运行 Laya 决策引擎（`/v1/systemone` + OpenAI Chat 适配）。
  - **TTS（`tts`）**：OpenBMB VoxCPM2 2B 多语种零样本声音克隆流式合成（`/v1/audio/speech`）。
  - **数字人（`flashhead`）**：SoulX-FlashHead Pro/Lite 实时口型渲染（`/v1/avatar/prepare`、`/v1/avatar/render`，H100 兼容伴随 TTS）。
  - **实时换装 V2V（`joyai`）**：H100 / G4 单卡运行 JoyAI-Video-Edit v1.1（480p/720p），内置鉴权 HTTP/WS 反向代理（`/v1/v2v/*`）与 OBS/RTMP 桥接工具（`scripts/joyai_rtmp_bridge.py`，详见 [JoyAI 直播接入指南](docs/JOYAI-LIVE-GUIDE.zh-CN.md)）。
  - **SSH 独立开发机（`ssh-dev`）**：干净 Ubuntu + GPU + OpenSSH 反向隧道转发（配合 `docker-compose.ssh.yml` 映射端口）。
- **独占租约与零泄漏成员交付**：支持将单张 GPU 分配为专属/共享 API Key（`sk-share-*`）或 SSH 开发机，支持有效期、续期、到期自动停卡及零泄漏 `/s/{token}` 专属状态页（不暴露 Google 账号、CU 余额或其他实例）。
- **集群编排与自动抢卡**：声明目标副本数与卡型优先级，支持跨账号自动补位、抢卡暂停/继续/取消及 **Bark** 推送提醒。
- **现代化实时控制台与可观测性**：内置 SSE 实时推送（`/api/events`，自动降级轮询；支持 `/preview` 与 `/classic` 视图及 `console-classic` / `console-polling` 开关）、**在线调试 Playground**、**服务质量统计**、**CU 用量走势与提醒收件箱**、**部署模板**、**带预览确认的批量停卡**，以及面板端 `/v1/*` 透传代理。
- **直连 RFC 6455 WS 反向隧道 + 签名 CUDA 二进制缓存**：零依赖反向隧道内置 Token 自动续签（长时 `keep_alive` 不失联），支持按 CUDA SM 架构（`sm_80` / `sm_90` / `sm_120`）签名缓存预编译产物与 16 线程高速拉取权重。
- **无头两步 OAuth（PKCE）、防误烧保护与无感热更新**：粘贴回调 OAuth、空闲自动释放（默认 `10 分钟`）或持续在线、`SIGHUP`/API 优雅排空 + SQLite 断点续接，以及 Fernet / Windows DPAPI 零明文加密凭据库。

## 系统架构

```mermaid
flowchart LR
    Client["New API / One API / OpenAI 客户端"]
    Browser["浏览器 / 自动化脚本"]

    subgraph Server["Colab2API 服务端（Docker / 宿主机）"]
        Panel["Web 控制面板 :38542\n(FastAPI · 鉴权 · OAuth · 二进制缓存)"]
        Gateway["OpenAI 并发网关 :38541\n(负载均衡 · 动态排队 · 流式 SSE)"]
        Hub["直连 WS 隧道中心\n& 跨账号集群编排器"]
        Vault["加密凭据库 & SQLite\n(Fernet / DPAPI)"]
    end

    subgraph Colab["Google Colab 多账号 GPU 节点"]
        W1["账号 A · A100\nllama-server + WS 代理"]
        W2["账号 B · H100\nllama-server + WS 代理"]
        W3["账号 C · A100\nllama-server + WS 代理"]
    end

    Client -->|"Bearer 渠道 Key"| Gateway
    Browser -->|"Access Key"| Panel
    Gateway <--> Hub
    Panel <--> Hub
    Panel <--> Vault
    W1 <-->|"RFC 6455 反向直连 WS"| Hub
    W2 <-->|"RFC 6455 反向直连 WS"| Hub
    W3 <-->|"RFC 6455 反向直连 WS"| Hub
```

## 快速开始

### 方式一：Docker Compose 部署（推荐，适合 24/7 服务器常驻）

```bash
git clone https://github.com/Sdongmaker/colab2api.git
cd colab2api

# 1. 创建环境变量配置
cp .env.example .env
chmod 600 .env
```

生成高强度随机密钥并填入 `.env`：

```bash
python3 -c "import secrets; print('COLAB_PANEL_ACCESS_KEY=' + secrets.token_urlsafe(32))"
python3 -c "import secrets; print('COLAB_PANEL_MASTER_KEY=' + secrets.token_urlsafe(32))"
```

构建并启动容器：

```bash
mkdir -p data && chmod 700 data
docker compose up -d --build
```

浏览器访问 `http://<你的服务器IP>:38542`，输入 `.env` 中的 `COLAB_PANEL_ACCESS_KEY` 即可进入控制台。

> 关于 Nginx/Caddy/1Panel HTTPS 反代、与同机 New API Docker 内网直连、备份恢复及故障排查，请参阅完整的 **[线上部署与运维文档](docs/DEPLOYMENT.zh-CN.md)**。

### 方式二：本地直接运行（Windows / Linux / macOS）

环境要求：**Python 3.12+** 与 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)（Docker 镜像已自动安装；Windows 下支持原生或 WSL 模式）。

```bash
git clone https://github.com/Sdongmaker/colab2api.git
cd colab2api

# 创建虚拟环境并安装依赖
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python google-colab-cli==0.8.1

# 启动 Web 控制面板（默认监听 127.0.0.1:38542）
.venv/bin/python -m colab_panel --open
```

Windows PowerShell 一键启动：

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.\start-panel.ps1 -Open
```

## 使用流程

1. **准备 OAuth 客户端与权限文件**：将 Google 桌面端 OAuth 凭据 `oauth-client.json` 以及权限列表 `oauth-scopes.json`（JSON 数组）一并放入数据目录（Docker 为 `./data/`，Windows 为 `%LOCALAPPDATA%\Colab2API\`）。
2. **添加 Google 账号**：点击控制台 **「+ 添加」** → 生成官方授权链接 → 在已登录的浏览器中确认授权 → 将跳转后的完整回调网址复制粘回面板。
3. **启动或自动抢卡**：选择目标 GPU（`H100` / `A100` / `G4` / `L4` / `T4`）与模型预设（`llama_cpp`、`laya`、`voxcpm2`、`flashhead`、`joyai`、`ssh-dev`），设置空闲释放时间（默认 `10 分钟`），或启用 **集群编排器** 跨账号维持多卡算力池。
4. **一键复制渠道信息或在线调试**：在网关配置视图复制 **上游地址**、**渠道 Key（`sk-...`）** 与 **模型名**，也可直接在内置 **在线调试（Playground）** 发起测试。

## 接入 New API / One API / OpenAI SDK

| 配置项 | 填写内容 |
| --- | --- |
| **渠道类型** | `OpenAI` |
| **上游 / 代理地址** | `http://colab2api:38541`（同机 Docker 内网直连）或公网 HTTPS 地址 |
| **密钥（API Key）** | 在控制面板左侧点击复制 `sk-...` |
| **模型名** | `qwen4-ja-fixed`（可通过 `COLAB_MODEL_ALIAS` 自定义） |

`curl` 调用测试：

```bash
curl http://127.0.0.1:38541/v1/chat/completions \
  -H "Authorization: Bearer <你的渠道Key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-ja-fixed",
    "messages": [{"role": "user", "content": "你好，Colab2API！"}],
    "stream": true
  }'
```

> **防误烧保护**：当池中无已就绪 GPU 时，`/v1/models` 正常返回 `200 OK`，而 `/v1/chat/completions` 返回 `503 Service Unavailable`，避免在停机状态下意外触发计费。

## 环境变量说明

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `COLAB_PANEL_ROOT` | `%LOCALAPPDATA%\Colab2API` / `~/.colab2api` | 数据持久化根目录（SQLite 数据库、OAuth 文件、加密凭据、`bin-cache/`）。 |
| `COLAB_USE_WSL` | `1` (Win) / `0` (Linux) | Windows 下是否通过 WSL 调用 `google-colab-cli`（`0` 表示使用原生 Python 封装）。 |
| `COLAB_PANEL_ACCESS_KEY` | *(空)* | 启用控制面板登录与 API 鉴权（`X-Panel-Key` / `Bearer`）。**非回环公网部署必填。** |
| `COLAB_PANEL_MASTER_KEY` | *(空)* | Linux/Docker 凭据加密主密钥（Fernet AES+HMAC），请务必离线备份。 |
| `COLAB_PANEL_HOST` / `COLAB_PANEL_PORT` | `127.0.0.1` / `38542` | Web 控制面板监听地址与端口（同时提供 `/v1/*` 与 `/v1/v2v/*` 透传代理）。 |
| `COLAB_GATEWAY_HOST` / `COLAB_GATEWAY_PORT` | `127.0.0.1` / `38541` | OpenAI 兼容推理网关监听地址与端口。 |
| `COLAB_AUTO_START_GATEWAY` | `1` (Linux) / `0` (Win) | 启动面板时是否自动拉起 OpenAI 网关。 |
| `COLAB_GATEWAY_ADVERTISED_URL` | *(空)* | 面板展示的上游网关地址（如 Docker 内网 `http://colab2api:38541`）。 |
| `COLAB_PANEL_PUBLIC_URL` | *(空)* | 面板公网可达地址（配置后自动启用直连 WS 反向隧道与 CUDA 二进制缓存）。 |
| `COLAB_NEW_API_URL` | *(空)* | 可选，控制面板快捷跳转至你的 New API / One API 后台链接。 |
| `COLAB_MODEL_ALIAS` | `qwen4-ja-fixed` | 未在面板保存模型配置时的默认模型别名（数据库已保存配置优先）。 |
| `COLAB_BARK_URL` | *(空)* | 可选，[Bark](https://github.com/Finb/Bark) 抢卡与用量告警推送地址。 |
| `COLAB_GATEWAY_QUEUE_TIMEOUT` | `60` | 满载排队最长等待秒数。 |
| `COLAB_GATEWAY_MAX_QUEUE` | `0` *(自动)* | 最大排队长度（`0` 表示按引擎/候选池容量动态计算）。 |
| `COLAB_SSH_LISTEN_HOST` | `127.0.0.1`（宿主机）/ `0.0.0.0`（Docker） | SSH 开发机 TCP 端口转发（`22100–22199`）监听地址。 |
| `COLAB_TUNNEL_TOKEN_TTL_SECONDS` | `604800` *(7天)* | Worker 反向隧道令牌有效期（在线节点会自动无感续签）。 |
| `COLAB_OAUTH_REDIRECT_URI` | `http://localhost:38542/oauth/callback` | Google 桌面端 OAuth 两步粘贴流程回调地址。 |

## 项目结构

```text
colab2api/
├── src/colab_panel/
│   ├── app.py                # FastAPI Web 控制面板后端、鉴权、内部 WS、缓存与 /v1/* 透传代理
│   ├── gateway.py            # 多账号多 GPU OpenAI/Laya/TTS/Avatar 并发推理网关
│   ├── gateway_ui.py         # 模型可用性投影、服务质量聚合与在线调试 Playground
│   ├── v2v_proxy.py          # JoyAI-Video-Edit 鉴权 HTTP & WebSocket 反向代理
│   ├── cluster.py            # 跨账号多 GPU 集群编排器
│   ├── runtime.py            # 异步 GPU Worker 状态机、自动抢卡与热更新断点管理
│   ├── worker_tunnel.py      # 零子进程直连 WS 反向隧道中心、RPC 与 SSH/V2V TCP 转发
│   ├── operations.py         # 批量停卡范围预览、一次性确认执行与租约续期
│   ├── workflows.py          # 部署模板、实例备注/置顶与幂等部署防重
│   ├── insights.py           # 按需 CU 采样、消耗时间线与告警收件箱
│   ├── live.py               # 有界 SSE 实时状态事件流（/api/events）
│   ├── model_config.py       # 持久化模型配置与 12 套内置多引擎预设
│   ├── notebook.py           # 多引擎远端引导总入口及策略/静默心跳脚本生成
│   ├── notebook_common.py    # 通用空闲保护 IdleRelease、直连 WS 代理与硬件监控脚本
│   ├── notebook_llama_cpp.py # llama.cpp 源码编译/缓存/下载/推理引导脚本
│   ├── notebook_laya.py      # Laya 自适应多副本决策引擎引导脚本
│   ├── notebook_tts.py       # OpenBMB VoxCPM2 流式语音克隆 TTS 引导脚本
│   ├── notebook_flashhead.py # SoulX-FlashHead 实时口型渲染引导脚本
│   ├── notebook_joyai.py     # JoyAI-Video-Edit v1.1 实时换装 V2V 引导脚本（H100/G4）
│   ├── notebook_ssh.py       # 独立隔离 OpenSSH GPU 开发机引导脚本
│   ├── bin_cache.py          # 按 CUDA 架构签名的预编译二进制缓存（llama-server / joyomni_ops）
│   ├── colab_api.py          # Google Colab 算力余额、可选卡型与活动实例接口
│   ├── oauth.py              # 两步粘贴 PKCE OAuth 授权流程
│   ├── storage.py            # 跨平台加密凭据库（Fernet / Windows DPAPI）
│   ├── db.py                 # SQLite 持久化（账号、Worker、租约、采样、配置）
│   ├── notify.py             # Bark 推送通知客户端
│   ├── tunnel.py             # 可选 Cloudflare / localhost.run 临时公网隧道兜底
│   ├── cli_wrapper.py        # Linux 原生按账号隔离的 google-colab-cli 封装
│   ├── keyring_backend.py    # 面向 google-colab-cli 的 Fernet 凭据后端
│   └── static/               # 零构建轻量级前端（控制台视图与 /s/{token} 专属交付页）
├── scripts/
│   └── joyai_rtmp_bridge.py  # JoyAI OBS / RTMP / 摄像头实时推流与音画同步桥接脚本
├── tests/                    # Pytest 单元与回归测试套件（11 个测试文件）+ Playwright browser_regression.py
├── docs/
│   ├── DEPLOYMENT.md         # 线上部署与运维文档（English）
│   ├── DEPLOYMENT.zh-CN.md   # 线上部署与运维文档（简体中文）
│   ├── JOYAI-LIVE-GUIDE.zh-CN.md # JoyAI 实时换装直播与 RTMP 桥接指南
│   ├── REPAIR-PLAN.zh-CN.md  # 安全与性能加固验收方案
│   └── UX-IMPLEMENTATION-PLAN.zh-CN.md # 控制台 UX 架构与实施计划
├── Dockerfile
├── docker-compose.yml
├── docker-compose.ssh.yml    # 可选 SSH 开发机端口映射叠加配置（22100-22199）
├── start-panel.ps1
└── pyproject.toml
```

## 开发与测试

```bash
# 代码规范检查（覆盖 src、tests、scripts）
ruff check src tests scripts

# 运行隔离的完整 pytest 测试套件（不触碰真实 data/ 目录）
pytest -v

# 运行隔离的 Playwright 无头浏览器回归测试
python -m tests.browser_regression --channel chrome
```

## 免责声明与安全提示

- 本项目旨在帮助用户更高效地管理**本人名下**的 Google Colab Compute Units（CU）及合法订阅算力配额。
- 请务必遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/faq.html) 以及所部署模型权重的开源许可协议。
- 切勿将 `.env`、`data/`、`oauth-client.json`、`*.enc`、`*.dpapi` 或 `*.sqlite3` 提交至任何代码仓库。

## 参与贡献与开源协议

欢迎提交 Issue、Feature Request 与 Pull Request！如果 **Colab2API** 对你有帮助，欢迎点亮一个 Star 支持项目发展。

本项目基于 [MIT License](LICENSE) 开源。
