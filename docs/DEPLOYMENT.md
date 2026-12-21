# Colab2API — Production Deployment & Operations Guide

**English** | [简体中文](DEPLOYMENT.zh-CN.md)

This guide covers 24/7 Linux Docker deployment, security hardening, Docker internal integration with New API / One API, headless account onboarding, backup/restore, and troubleshooting.

> **Security Rule**: Never store real SSH private keys, `COLAB_PANEL_ACCESS_KEY`, `COLAB_PANEL_MASTER_KEY`, Google OAuth tokens, or gateway API keys in Git. Keep `.env` at mode `600` and `./data` at mode `700`.

---

## 1. Recommended Topology

```text
Browser / Automation Scripts
   │  HTTPS Reverse Proxy (Nginx / Caddy / OpenResty) + Access Key Auth
   ▼
Host :38542 (bind 127.0.0.1 when behind HTTPS proxy)
   │
   ▼
Docker Container: colab2api (non-root UID 1000, volume ./data -> /app/data)
   ├── Web Control Panel (:38542) ── Accounts, GPU pool, cluster orchestrator, telemetry
   └── OpenAI Gateway   (:38541) ── Load balancer, dynamic queue, failover, streaming SSE
          ▲
          │ Docker internal network (keep :38541 private, not exposed to internet)
          │ http://colab2api:38541  +  Authorization: Bearer <Channel Key>
          │
     New API / One API Container
```

### Why Docker Deployment?
- **No flaky quick tunnels**: Co-located New API / One API talks directly to `http://colab2api:38541` over Docker's private bridge network.
- **Direct WebSocket Reverse Tunnel & CUDA Binary Cache**: When `COLAB_PANEL_PUBLIC_URL` points to your server's public HTTPS/HTTP panel address, Colab workers connect directly back via RFC 6455 WebSocket and cache compiled `llama-server` binaries per CUDA SM architecture (`sm_80`, `sm_90`, etc.).
- **Zero plaintext secrets**: All Google OAuth credentials and gateway channel keys are encrypted with Fernet (AES-128-CBC + HMAC-SHA256) derived from `COLAB_PANEL_MASTER_KEY`.

---

## 2. Data Directory Layout (`./data`)

| Path | Mode | Purpose |
| --- | --- | --- |
| `./.env` | `600` | Environment variables & master keys |
| `./data/` | `700` (UID 1000) | Persistent volume mounted to `/app/data` |
| `./data/panel.sqlite3` | `600` | Accounts, workers, CU samples, cluster config & checkpoints |
| `./data/accounts/<id>/colab-oauth.enc` | `600` | Per-account Fernet-encrypted Google OAuth credentials |
| `./data/new-api-channel.enc` | `600` | Encrypted OpenAI gateway Bearer key |
| `./data/oauth-client.json` | `600` | Google Desktop OAuth client config (required) |
| `./data/oauth-scopes.json` | `600` | Google OAuth scopes list JSON array (required alongside `oauth-client.json`) |
| `./data/cli-state/<account>/` | `700` | Per-account isolated `google-colab-cli` session state |
| `./data/bin-cache/` | `700` | Signed pre-compiled `llama-server` & `joyomni_ops` tarballs per CUDA SM arch |

---

## 3. Daily Operations Commands

```bash
# Check container & healthcheck status
docker compose ps

# Follow logs (/oauth/callback access logs are suppressed to protect auth codes)
docker compose logs -f --tail 100

# Start / Restart / Stop
docker compose up -d
docker compose restart
docker compose down

# Rebuild & smoothly restart after git pull (preserves ./data)
docker compose up -d --build

# Non-disruptive hot-reload (when ./src is mounted)
docker kill -s HUP colab2api

# Local health check (no auth required)
curl -fsS http://127.0.0.1:38542/health

# Verify gateway enforces Bearer key (must return HTTP 401 without key)
curl -i http://127.0.0.1:38541/v1/models
```

---

### Optional SSH lease ports & Multi-Engine Endpoints

For SSH workers, run `docker compose -f docker-compose.yml -f docker-compose.ssh.yml up -d` and keep both file arguments for subsequent updates. The overlay maps ports 22100–22199 one to one, bound only to loopback by default. For remote clients set `SSH_BIND_IP` in `.env` to a reachable private interface (keeping `COLAB_SSH_LISTEN_HOST=0.0.0.0` inside Docker) and verify the hostname in the generated SSH command. Skip the overlay if these ports are already mapped.

`COLAB_MODEL_ALIAS` supplies the initial model alias. A model profile saved in the panel takes precedence. Running workers keep their original profile.

In addition to OpenAI LLM chat (`/v1/chat/completions`), the gateway and panel `/v1/*` proxy support Laya (`/v1/systemone`), VoxCPM2 TTS (`/v1/audio/speech`), SoulX-FlashHead (`/v1/avatar/prepare`, `/v1/avatar/render`), JoyAI-Video-Edit V2V (`/v1/v2v/{target}/` & `/v1/v2v/{target}/ws`), and zero-leakage member share pages (`/s/{token}`). If using per-account `socks5://` proxies, install optional `PySocks` (`pip install -e ".[socks]"`).

## 4. Security Hardening

### Access Key Auth
- **Never** leave `.env.example` placeholder values (`replace-with-strong-random-*`) or an empty `COLAB_PANEL_ACCESS_KEY` when binding non-loopback (`PANEL_BIND_IP=0.0.0.0`).
- Opening the Web Panel prompts for `COLAB_PANEL_ACCESS_KEY` and sets a 7-day `HttpOnly` signed cookie (`Secure` flag automatically enabled behind HTTPS).
- Scripts / AI agents can pass either header:
  ```bash
  curl -H "X-Panel-Key: <YOUR_ACCESS_KEY>" http://127.0.0.1:38542/api/state
  # or
  curl -H "Authorization: Bearer <YOUR_ACCESS_KEY>" http://127.0.0.1:38542/api/state
  ```
- Built-in brute-force protection returns `HTTP 429` after 10 failed login attempts from the same IP within 5 minutes.

### HTTPS Reverse Proxy (Recommended)
Put Nginx, Caddy, or OpenResty in front of `http://127.0.0.1:38542` with WebSocket upgrade headers enabled (required for `/api/internal/worker-tunnel/*`), then set `PANEL_BIND_IP=127.0.0.1` in `.env` and run `docker compose up -d`.

Example Nginx location snippet:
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

### Key Rotation
- **Rotating `COLAB_PANEL_ACCESS_KEY`**: Update `.env` and run `docker compose up -d`. All existing browser sessions are invalidated immediately.
- **`COLAB_PANEL_MASTER_KEY`**: Keep an offline backup. Changing it without re-encrypting makes existing `.enc` credentials unreadable (requiring re-authorization).

---

## 5. Connecting Co-Located New API / One API via Docker Network

If your New API container runs on an existing Docker network (e.g., `ai-internal`), add it to `docker-compose.yml`:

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

Then configure a new **OpenAI** channel in New API:
- **Base URL**: `http://colab2api:38541`
- **API Key**: Copy `sk-...` from the Colab2API sidebar
- **Models**: `qwen4-ja-fixed` (or your `COLAB_MODEL_ALIAS`)

Verify connectivity from the New API container:
```bash
docker exec new-api wget -qO- http://colab2api:38541/health
```

---

## 6. Headless Account Onboarding (Two-Step OAuth)

Before onboarding, make sure both `./data/oauth-client.json` and `./data/oauth-scopes.json` exist (mode `600`, owned by UID 1000 in Docker). No browser is needed on the server:
1. Click **"+ 添加" (Add)** → **Generate Auth URL** in the Web Panel.
2. Open the URL in your local browser, select the Google account, and approve access.
3. Your browser redirects to `http://localhost:38542/oauth/callback?state=...&code=...` (even if localhost is unreachable, the full URL stays intact in your address bar).
4. Copy the full address-bar URL and paste it back into the Web Panel to encrypt and save the account.

---

## 7. Backup & Restore

```bash
# Backup persistent data (back up .env separately in a secure vault)
tar -czf colab2api-data-$(date +%F).tar.gz data

# Restore
docker compose down
tar -xzf colab2api-data-YYYY-MM-DD.tar.gz
chown -R 1000:1000 data && chmod 700 data
docker compose up -d
```

---

## 8. Troubleshooting

| Symptom | Cause & Resolution |
| --- | --- |
| Panel API returns `401` | Missing/invalid Access Key or expired cookie; refresh and sign in again. |
| GPU allocation fails with `HTTP 503` | Google Colab currently has no inventory for that GPU tier in the region; no CU is charged. Use Auto-Hunting Sniper or switch GPU/account. |
| Gateway chat returns `503` | Zero GPU workers are currently ready, or the worker was idle-released/reclaimed. Start a GPU worker in the panel. |
| Gateway chat returns `429` | All GPU concurrency slots are full and the wait queue timed out. Launch additional GPU workers or increase `COLAB_GATEWAY_QUEUE_TIMEOUT`. |
| Verify billing stopped | Click **Refresh** on the account and confirm **Active Instances = 0** and **Burn Rate = 0.00 CU/h**. |
