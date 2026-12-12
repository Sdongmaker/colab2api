"""CLI entry point: python -m colab_panel with graceful SIGHUP & API hot-reload support."""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import webbrowser
from dataclasses import replace

import uvicorn

from .app import PanelServices, create_app
from .config import AppConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="启动多账号多 GPU Colab Web 控制面板。")
    parser.add_argument("--host", default=None, help="监听地址（默认读 COLAB_PANEL_HOST 或 127.0.0.1）")
    parser.add_argument("--port", type=int, default=None, help="Web 控制面板端口（默认 38542）")
    parser.add_argument("--gateway-port", type=int, default=None, help="OpenAI 网关端口（默认 38541）")
    parser.add_argument("--open", action="store_true", help="启动后自动在默认浏览器打开控制面板")
    args = parser.parse_args()

    default_cfg = AppConfig.default()
    config = replace(
        default_cfg,
        web_host=args.host or default_cfg.web_host,
        web_port=args.port or default_cfg.web_port,
        gateway_port=args.gateway_port or default_cfg.gateway_port,
    )
    services = PanelServices(config)
    app = create_app(services)

    uv_config = uvicorn.Config(
        app,
        host=config.web_host,
        port=config.web_port,
        log_level="warning",
        access_log=False,
        # A long-lived browser subscription must not hold a shutdown indefinitely.
        timeout_graceful_shutdown=35,
    )
    server = uvicorn.Server(uv_config)
    reload_requested = threading.Event()

    def _request_exit_for_reload() -> None:
        reload_requested.set()
        server.should_exit = True

    services.set_reload_callback(_request_exit_for_reload)

    if hasattr(signal, "SIGHUP"):
        def _on_sighup(_signum: int, _frame: object) -> None:
            print("收到 SIGHUP，开始平滑排空请求并无缝热重载…", flush=True)
            threading.Thread(
                target=lambda: services.trigger_hot_reload(drain_timeout_seconds=30.0),
                name="colab-sighup-reload",
                daemon=True,
            ).start()

        signal.signal(signal.SIGHUP, _on_sighup)

    url = f"http://{config.web_host}:{config.web_port}"
    auth_mode = "已启用 Access Key 鉴权" if config.access_key else "本机免密模式"
    print(f"Colab Web 控制面板已启动：{url}（{auth_mode}，支持 SIGHUP/API 无感热更新）", flush=True)
    if args.open:
        webbrowser.open(url)

    server.run()

    if reload_requested.is_set():
        print("已完成断点保存与排空，正在原地热重载新版本代码…", flush=True)
        os.execv(sys.executable, [sys.executable, "-m", "colab_panel", *sys.argv[1:]])


if __name__ == "__main__":
    main()
