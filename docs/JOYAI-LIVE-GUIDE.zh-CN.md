# JoyAI-Video-Edit v1.1 直播管线接入与单卡 H100 / G4 运维指南

本文档说明如何在 **Colab2API** 中使用单张 **H100 (80GB)** 或 **G4 (RTX PRO 6000 Blackwell 96GB, `sm_120`)** 部署 **JoyAI-Video-Edit v1.1 (`face++`)**，并通过内置 V2V 反向代理 + `scripts/joyai_rtmp_bridge.py` 接入 **OBS / 摄像头 / RTMP 实时直播流**（含音画同步延迟对齐与直播中热切提示词）。

---

## 一、内置预设说明（480p / 720p 竖屏一键切换）

在 Colab2API 控制台 → **启动 GPU → 选择 H100 或 G4**，下拉模型预设选择：

| 预设 ID | 分辨率与帧率 | 提示词增强 (PE) | 适用场景 |
| :--- | :--- | :--- | :--- |
| `joyai-v2v-480p` | **竖屏 `480×840 @ 24 FPS`** | 关闭本地 27B PE（`pe=none`） | **首选稳态档**：H100 / G4 负载余量充裕，零抖动不掉帧，支持随时热切服装/背景 |
| `joyai-v2v-720p` | **竖屏 `720×1248 @ 20 FPS`** | 关闭本地 27B PE（`pe=none`） | **高清档**：稳态显存 ~46.5 GiB，适合 H100 / G4 画质优先的竖屏高清直播 |

> **二进制缓存加速**：首次在 H100 / G4 启动时会自动编译 `joyomni_ops`（`sm_90a` / `sm_120a` FP8 算子，自动兼容 PyTorch C++20 并在需要时平滑回退至 BF16 轻量版）并回传至服务端数据目录 `./data/bin-cache/joyai_sm_90.tar.gz`（或 `joyai_sm_120.tar.gz`），后续同架构新卡可直接免编译秒级复用。

---

## 二、两种使用方式

### 方式 A：浏览器一键实测摄像头（最简验收）
当 H100 实例进入 `就绪 (ready)` 状态后，直接在控制面板该实例卡片上点击 **「V2V 控制台」**（或访问 `https://<你的面板域名>/v1/v2v/auto/`）：
* 自动复用你的面板登录鉴权，直接打开 JoyAI 官方实时交互页；
* 打开本地摄像头、输入中文/英文换装或换背景指令、上传参考图即可实时看效果。

### 方式 B：OBS / RTMP 正式直播管线（含音频延迟对齐）

> **本机依赖**：运行 `scripts/joyai_rtmp_bridge.py` 需本机已安装 `ffmpeg`（在 PATH 中）及 `websockets`（可通过 `pip install -e ".[bridge]"` 安装）。

#### 1. 先跑 5 秒基准压测，获取精确音频延迟值
```bash
python scripts/joyai_rtmp_bridge.py \
  --ws-url "wss://<你的面板域名>/v1/v2v/auto/ws" \
  --token "<你的渠道 Key 或面板 Access Key>" \
  --preset 480p-v \
  --benchmark --benchmark-frames 96
```
压测结束后会输出实测 `effective_fps`、`p50_rtt_ms`、`p95_rtt_ms` 以及 **`recommended_audio_delay_ms`**（通常在 `850`～`1200` ms 之间）。

#### 2. 接入 OBS 推流 → JoyAI 实时换装 → 混流推直播间 RTMP
1. **OBS 推流至本机中转**（如 MediaMTX / Nginx-RTMP 的 `rtmp://127.0.0.1:1935/live/obs`），分辨率设为 `480×840` @ `24 FPS`（或 `720×1248` @ `20 FPS`）。
2. **启动桥接器**（填入上一步测得的 `--audio-delay-ms`）：
   ```bash
   python scripts/joyai_rtmp_bridge.py \
     --ws-url "wss://<你的面板域名>/v1/v2v/auto/ws" \
     --token "<你的渠道 Key>" \
     --preset 480p-v \
     --input "rtmp://127.0.0.1:1935/live/obs" \
     --audio-delay-ms 950 \
     --kv-reset-frames 7200 \
     --prompt "把主播的上衣换成米白色针织开衫，背景换成温馨木质直播间" \
     --output "rtmp://<抖音或平台推流地址>/<推流码>"
   ```
   * `--audio-delay-ms 950`：通过 FFmpeg `adelay=950|950` 将原始人声精确延后对齐重绘后的视频帧，彻底解决嘴型慢一拍问题；
   * `--kv-reset-frames 7200`：约每 5 分钟（24fps × 300s）静默刷新一次 KV 缓存，防止数小时连播出现色彩漂移。

#### 3. 直播中不停流「热切换服装 / 背景 / 参考图」
在桥接器运行期间，调用本地 `8099` 控制端口即可实时变身（不中断 RTMP 推流）：
```bash
curl -X POST http://127.0.0.1:8099/prompt \
  -H "Content-Type: application/json" \
  -d '{"prompt": "把主播换成红色中式礼服，背景换成喜庆新年灯光布景", "ref_image_path": "./dress.jpg"}'
```
查看实时帧率与延迟统计：
```bash
curl http://127.0.0.1:8099/stats
```
