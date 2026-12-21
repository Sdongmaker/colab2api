# Colab2API · 线上部署与运维文档

[English](DEPLOYMENT.md) | **简体中文**

本文档面向 **Linux Docker 24/7 线上部署**，涵盖网络拓扑、目录规范、安全加固、与同机 New API / One API 内网接入、无头账号授权、备份恢复与常见故障排查。

> **安全红线**：严禁将任何真实 SSH 私钥、`COLAB_PANEL_ACCESS_KEY`、`COLAB_PANEL_MASTER_KEY`、Google OAuth 凭据或渠道 Key 提交到 Git 仓库。请将 `.env` 权限设为 `600`，数据目录 `./data` 权限设为 `700`。

---

## 一、推荐架构与网络拓扑

```text
用户浏览器 / 自动化脚本
   │  HTTPS 反向代理（Nginx / Caddy / 1Panel OpenResty）+ Access Key 鉴权
   ▼
宿主机 :38542（接入 HTTPS 反代后建议绑定 127.0.0.1）
   │
   ▼
Docker 容器 colab2api（UID 1000 非 root，数据卷 ./data -> /app/data）
   ├── Web 控制面板 (:38542) ── 多账号管理、多 GPU 并发池、集群编排、硬件监控
   └── OpenAI 网关 (:38541) ── 负载均衡 + 动态排队 + 故障切换 + 流式 SSE
          ▲
          │ Docker 内网直连（不暴露 38541 到公网）
          │ http://colab2api:38541  +  Authorization: Bearer <渠道 Key>
          │
     New API / One API 容器
```

### 线上部署优势
- **无临时隧道断连风险**：与 New API / One API 通过 Docker 内网直连 `http://colab2api:38541`，地址永久固定且流式传输稳定。
- **直连反向 WS 隧道 + CUDA 二进制缓存**：在 `.env` 配置 `COLAB_PANEL_PUBLIC_URL` 后，Colab GPU 节点直接反向连回控制平面，并按 CUDA SM 架构缓存预编译的 `llama-server`（首次编译后秒级复用）。
- **零明文凭据落盘**：所有 Google OAuth 凭据与渠道 Key 使用 `COLAB_PANEL_MASTER_KEY` 派生的 **Fernet（AES-128-CBC + HMAC-SHA256）** 加密存储。

---

## 二、目录与权限规范

| 路径 | 权限 | 用途 |
| --- | --- | --- |
| `./.env` | `600` | 环境变量与加密主密钥 |
| `./data/` | `700` (UID 1000) | 持久化数据目录（挂载至容器 `/app/data`） |
| `./data/panel.sqlite3` | `600` | 账号、Worker、采样历史、集群配置与热重载断点数据库 |
| `./data/accounts/<id>/colab-oauth.enc` | `600` | 各账号独立 Fernet 加密的 Google OAuth 凭据 |
| `./data/new-api-channel.enc` | `600` | OpenAI 网关渠道 Bearer Key 加密文件 |
| `./data/oauth-client.json` | `600` | Google 桌面端 OAuth 客户端配置文件（必填） |
| `./data/oauth-scopes.json` | `600` | Google OAuth 权限范围 JSON 数组文件（必填，与 `oauth-client.json` 配套） |
| `./data/cli-state/<account>/` | `700` | `google-colab-cli` 按账号隔离的会话目录 |
| `./data/bin-cache/` | `700` | 按 CUDA 架构缓存的 `llama-server` 与 `joyomni_ops` 预编译产物（如 `sm_80`、`sm_90`、`sm_120`） |

---

## 三、日常运维命令

```bash
# 查看容器状态与健康检查
docker compose ps

# 查看实时日志（已禁用 /oauth/callback 访问日志以防泄漏授权码）
docker compose logs -f --tail 100

# 启动 / 重启 / 停止
docker compose up -d
docker compose restart
docker compose down

# 拉取代码更新后重新构建并平滑重启（不丢失 ./data 数据）
docker compose up -d --build

# 无感热更新（当 ./src 挂载进容器时，不中断运行中的 GPU 实例）
docker kill -s HUP colab2api

# 本机健康检查（无需鉴权）
curl -fsS http://127.0.0.1:38542/health

# 核对网关鉴权（无 Key 必须返回 401）
curl -i http://127.0.0.1:38541/v1/models
```

---

### 可选的 SSH 开发机端口与多引擎端点

需要分配 SSH 开发机时使用 `docker compose -f docker-compose.yml -f docker-compose.ssh.yml up -d`，后续更新也要保留这两个文件参数。附加配置将 22100–22199 端口一一映射，默认仅绑定宿主机回环地址。需要远程连接时在 `.env` 中将 `SSH_BIND_IP` 设为可达的专用网络地址（容器内保持 `COLAB_SSH_LISTEN_HOST=0.0.0.0`），并核对交付的 SSH 主机地址。已有自定义映射的部署无需叠加此文件。

未在面板保存默认模型前使用 `COLAB_MODEL_ALIAS`，保存后以数据库配置为准。已启动的实例保留各自启动时的模型配置。

除 OpenAI 文本对话（`/v1/chat/completions`）外，网关与面板 `/v1/*` 透传代理同时支持 Laya（`/v1/systemone`）、VoxCPM2 TTS（`/v1/audio/speech`）、SoulX-FlashHead（`/v1/avatar/prepare`、`/v1/avatar/render`）、JoyAI-Video-Edit V2V（`/v1/v2v/{target}/` 与 `/v1/v2v/{target}/ws`）以及零泄漏成员专属页（`/s/{token}`）。如需为账号配置 `socks5://` 代理，请安装可选依赖 `PySocks`（`pip install -e ".[socks]"`）。

## 四、访问鉴权与安全加固

### 1. Access Key 鉴权
- **安全红线**：绑定非回环地址（如 `PANEL_BIND_IP=0.0.0.0`）前，**务必**替换 `.env.example` 中的占位密钥（`replace-with-strong-random-*`），切勿留空 `COLAB_PANEL_ACCESS_KEY`。
- 浏览器访问控制面板将弹出登录页，输入 `COLAB_PANEL_ACCESS_KEY` 获取 7 天有效期的 `HttpOnly` 签名 Cookie（HTTPS 下自动启用 `Secure` 标志）。
- 自动化脚本可通过请求头调用控制面板 API：
  ```bash
  curl -H "X-Panel-Key: <你的COLAB_PANEL_ACCESS_KEY>" http://127.0.0.1:38542/api/state
  # 或
  curl -H "Authorization: Bearer <你的COLAB_PANEL_ACCESS_KEY>" http://127.0.0.1:38542/api/state
  ```
- 内置防爆破限流：同一 IP 5 分钟内连续输错 10 次触发 `HTTP 429` 冷却。

### 2. 配置 HTTPS 反向代理（强烈推荐）
使用 Nginx / Caddy / 1Panel OpenResty 为面板绑定 HTTPS 域名并开启 WebSocket 转发（用于 `/api/internal/worker-tunnel/*`），随后在 `.env` 设置 `PANEL_BIND_IP=127.0.0.1` 并执行 `docker compose up -d` 关闭公网明文端口。

Nginx 反代配置参考：
```nginx
location / {
    proxy_pass http://127.0.0.1:38542;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_read_timeout 3600s;
    client_max_body_size 200M;
}
```

### 3. 密钥轮换
- **轮换 `COLAB_PANEL_ACCESS_KEY`**：修改 `.env` 后执行 `docker compose up -d`，旧会话立即失效。
- **备份 `COLAB_PANEL_MASTER_KEY`**：该密钥用于加密所有 `.enc` 文件，**请务必离线妥善备份**；修改后既有 Google 凭据需重新授权。

---

## 五、接入同机 New API / One API（Docker 内网直连）

若你的 New API 容器位于已有的 Docker 网络（例如 `ai-internal`），可在 `docker-compose.yml` 中加入该外部网络：

```yaml
services:
  colab2api:
    networks:
      - colab2api-net
      - ai-internal

networks:
  ai-internal:
    external: true
```

随后在 New API 后台 → **渠道管理 → 添加渠道**：
- **类型**：`OpenAI`
- **代理 / 上游地址**：`http://colab2api:38541`
- **密钥**：复制 Colab2API 左侧「渠道 Key」（`sk-...`）
- **模型**：`qwen4-ja-fixed`（或自定义的 `COLAB_MODEL_ALIAS`）

验证内网连通性：
```bash
docker exec new-api wget -qO- http://colab2api:38541/health
```

---

## 六、无头服务器添加账号（两步粘贴 OAuth）

开始前请确认 `./data/oauth-client.json` 与 `./data/oauth-scopes.json` 均已就位（权限 `600`，Docker 环境属主 UID 1000）。服务器无需安装浏览器：
1. 在线上控制面板点击 **「+ 添加」→「生成授权链接」**。
2. 复制链接在你本机已登录的浏览器打开，选择目标 Google 账号并点击同意。
3. 浏览器会跳转到 `http://localhost:38542/oauth/callback?state=...&code=...`（即使提示无法连接，**地址栏依然完整保留回调 URL**）。
4. 复制地址栏完整网址粘回线上控制面板提交，即可完成加密入库。

---

## 七、数据备份与恢复

```bash
# 备份持久化数据（.env 请单独安全保存）
tar -czf colab2api-data-$(date +%F).tar.gz data

# 恢复数据
docker compose down
tar -xzf colab2api-data-YYYY-MM-DD.tar.gz
chown -R 1000:1000 data && chmod 700 data
docker compose up -d
```

---

## 八、常见故障排查

| 现象 | 排查与处理方式 |
| --- | --- |
| 面板 API 返回 `401` | 未携带有效 Access Key 或 Cookie 过期；刷新页面重新登录。 |
| 申请 A100/H100 返回 `HTTP 503` | Google 后端该区域暂无对应卡型库存；未分配成功不会扣 CU，建议开启「自动抢卡」或切换卡型/账号。 |
| 网关聊天返回 `503` | 算力池中暂无就绪 GPU，或实例已被空闲释放/回收；在面板重新启动 GPU 即可。 |
| 网关聊天返回 `429` | 所有就绪 GPU 并发槽位已满且排队超时；可扩容更多 GPU 实例或调大 `COLAB_GATEWAY_QUEUE_TIMEOUT`。 |
| 核对停机后未继续扣费 | 在面板点击账号「刷新」，确认 **活动实例 = 0** 且 **实时消耗 = 0.00 CU/小时**。 |
