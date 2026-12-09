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

**Colab2API** 可以将多个 Google Colab 账号下的 GPU（H100 / A100 / G4 / L4 / T4）统一纳管为高可用的 **OpenAI 兼容 API 网关**（`/v1/models`、`/v1/chat/completions`，完整支持流式 SSE），并提供开箱即用的 Web 可视化控制面板。

可直接无缝接入 **New API**、**One API**、**Open WebUI**、**Cherry Studio**、**Cursor** 或任意 OpenAI SDK 客户端；同时内置空闲自动释放、算力余额监控、掉卡自动驱逐与集群自动补齐机制，帮你最大化利用每一份 Colab Compute Units（CU）。

## 核心特性

- **多账号 · 多 GPU 弹性算力池**：统一查看所有账号的 CU 余额、实时消耗速率（CU/小时）、活动实例，支持账号备注、并发一键全刷、单账号独立 HTTP/SOCKS5 代理。
- **跨账号多卡集群编排器**：支持设定目标副本数（最高支持多卡并发池）与卡型优先级（如 `A100` → `H100`），自动跨账号均匀分配 GPU 并在掉线/回收后自动补位。
- **自动抢卡狙击（GPU Sniper）**：针对热门 H100/A100 卡型支持自动轮询重试直至抢卡成功，支持随时秒停与 **Bark** 成功推送提醒。
- **零依赖 RFC 6455 WebSocket 反向直连隧道**：Colab 端内置纯 Python 反向 WS 客户端，免外部公网隧道、免子进程开销，支持高并发流式 SSE 转发与实时 GPU 硬件监控（显存、利用率、温度、功耗）。
- **负载均衡 OpenAI 兼容网关**：最少负载轮询 + EWMA 延迟感知调度、动态满载排队、自动故障切换、16 MB 大请求体支持与完整 SSE 流式输出。
- **极速冷启动优化**：
  - **按 CUDA 架构签名缓存二进制**（`sm_80` / `sm_90` 等）：首次编译 `llama-server` 后自动回传服务端缓存，后续同架构 GPU 1–2 秒免编译复用。
  - **16 线程并行高速下载**（`aria2c` / HTTP Range）+ GGUF 文件头与精确字节快速校验。
  - **长上下文推理优化**：默认启用 Flash Attention、Q8_0 KV Cache 量化，支持超大上下文窗口与 `reasoning_effort` 参数映射。
- **无头服务器友好 · 两步粘贴 OAuth（PKCE）**：面板生成 Google 官方授权链接，在本机已登录浏览器确认后复制回调 URL 粘回面板即可完成授权，无需服务器图形界面。
- **防误烧 CU 保护机制**：支持按账号设置空闲自动释放（默认 `10 分钟`）或「持续在线」模式；当 Colab 回收或空闲释放实例时，隧道断开即自动探测并从算力池摘除。
- **无感热更新（Hot-Reload）**：支持 `SIGHUP` 与 API 触发优雅排空、SQLite 断点保存与原地重载，不中断已分配的 GPU 实例。
- **安全加固**：零明文凭据落盘 —— Linux/Docker 使用 **Fernet（AES-128-CBC + HMAC-SHA256）** 加密，Windows 使用 **DPAPI** 加密；控制面板内置 Access Key 登录鉴权（`HttpOnly` Cookie / `X-Panel-Key` / `Bearer`）与防爆破限流。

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

1. **准备 OAuth 客户端文件**：将 Google 桌面端 OAuth 凭据 `oauth-client.json` 放入数据目录（Docker 为 `./data/oauth-client.json`，Windows 为 `%LOCALAPPDATA%\Colab2API\oauth-client.json`）。
2. **添加 Google 账号**：点击控制台左侧 **「+ 添加」** → 生成官方授权链接 → 在已登录的浏览器中确认授权 → 将跳转后的完整回调网址复制粘回面板。
3. **启动或自动抢卡**：选择目标 GPU（`A100` / `H100` / `L4` / `T4`），设置空闲释放时间（默认 `10 分钟`），或启用 **集群编排器** 跨账号维持多卡算力池。
4. **一键复制渠道信息**：在面板左侧复制 **上游地址**、**渠道 Key（`sk-...`）** 与 **模型名**，填入客户端或 New API 即可使用。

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
| `COLAB_PANEL_ACCESS_KEY` | *(空)* | 启用控制面板登录与 API 鉴权（`X-Panel-Key` / `Bearer`）。**公网部署必填。** |
| `COLAB_PANEL_MASTER_KEY` | *(空)* | Linux/Docker 凭据加密主密钥（Fernet AES+HMAC），请务必离线备份。 |
| `COLAB_PANEL_HOST` / `COLAB_PANEL_PORT` | `127.0.0.1` / `38542` | Web 控制面板监听地址与端口。 |
| `COLAB_GATEWAY_HOST` / `COLAB_GATEWAY_PORT` | `127.0.0.1` / `38541` | OpenAI 兼容推理网关监听地址与端口。 |
| `COLAB_AUTO_START_GATEWAY` | `1` (Linux) / `0` (Win) | 启动面板时是否自动拉起 OpenAI 网关。 |
| `COLAB_GATEWAY_ADVERTISED_URL` | *(空)* | 面板左侧展示的上游网关地址（如 Docker 内网 `http://colab2api:38541`）。 |
| `COLAB_PANEL_PUBLIC_URL` | *(空)* | 面板公网可达地址（配置后自动启用直连 WS 反向隧道与 CUDA 二进制缓存）。 |
| `COLAB_NEW_API_URL` | *(空)* | 可选，控制面板左侧快捷跳转至你的 New API / One API 后台链接。 |
| `COLAB_MODEL_ALIAS` | `qwen4-ja-fixed` | 对外暴露的 OpenAI 模型别名。 |
| `COLAB_BARK_URL` | *(空)* | 可选，[Bark](https://github.com/Finb/Bark) 抢卡成功推送地址。 |
| `COLAB_GATEWAY_QUEUE_TIMEOUT` | `60` | 满载排队最长等待秒数。 |
| `COLAB_GATEWAY_MAX_QUEUE` | `0` *(自动)* | 最大排队长度（`0` 表示动态 `max(32, total_capacity * 4)`）。 |
| `COLAB_OAUTH_REDIRECT_URI` | `http://localhost:38542/oauth/callback` | Google 桌面端 OAuth 两步粘贴流程回调地址。 |

## 项目结构

```text
colab2api/
├── src/colab_panel/
│   ├── app.py              # FastAPI Web 控制面板后端、鉴权、内部 WS 与缓存接口
│   ├── gateway.py          # 多账号多 GPU OpenAI 兼容并发网关（负载均衡 + 排队 + SSE）
│   ├── cluster.py          # 跨账号多 GPU 集群编排器
│   ├── runtime.py          # 异步 GPU Worker 状态机、自动抢卡与热更新断点管理
│   ├── worker_tunnel.py    # 零子进程直连 WebSocket 反向隧道中心
│   ├── notebook.py         # Colab 远端引导脚本、空闲保护、llama.cpp 与 WS 客户端
│   ├── bin_cache.py        # 按 CUDA 架构签名的 llama-server 二进制缓存管理
│   ├── colab_api.py        # Google Colab 算力余额、可选卡型与活动实例接口
│   ├── oauth.py            # 两步粘贴 PKCE OAuth 授权流程
│   ├── storage.py          # 跨平台加密凭据库（Fernet / Windows DPAPI）
│   ├── db.py               # SQLite 持久化（账号、Worker、采样历史、断点状态）
│   ├── notify.py           # Bark 抢卡推送通知
│   ├── tunnel.py           # 可选 Cloudflare / localhost.run 临时公网隧道兜底
│   └── static/             # 零构建轻量级前端（HTML / CSS / JS）
├── tests/
│   └── test_panel.py       # 单元与集成测试套件
├── docs/
│   ├── DEPLOYMENT.md       # 线上部署与运维文档（English）
│   └── DEPLOYMENT.zh-CN.md # 线上部署与运维文档（简体中文）
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## 开发与测试

```bash
# 代码规范检查
ruff check src tests

# 运行完整测试套件
pytest -v
```

## 免责声明与安全提示

- 本项目旨在帮助用户更高效地管理**本人名下**的 Google Colab Compute Units（CU）及合法订阅算力配额。
- 请务必遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/faq.html) 以及所部署模型权重的开源许可协议。
- 切勿将 `.env`、`data/`、`oauth-client.json`、`*.enc`、`*.dpapi` 或 `*.sqlite3` 提交至任何代码仓库。

## 参与贡献与开源协议

欢迎提交 Issue、Feature Request 与 Pull Request！如果 **Colab2API** 对你有帮助，欢迎点亮一个 Star 支持项目发展。

本项目基于 [MIT License](LICENSE) 开源。
