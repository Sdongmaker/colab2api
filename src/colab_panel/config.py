"""Cross-platform configuration constants and environment-driven settings."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

WEB_HOST = "127.0.0.1"
WEB_PORT = 38542
GATEWAY_HOST = "127.0.0.1"
GATEWAY_PORT = 38541

COLAB_BASE_URL = "https://colab.research.google.com"
NEW_API_URL = ""
MODEL_ALIAS = "qwen4-ja-fixed"
SESSION_NAME = "qwen4-ja-a100-on-demand"
WSL_DISTRO = "Ubuntu-24.04"
WSL_CLI_PATH = "/root/.local/share/qwen4-colab/qwen-colab"
WSL_CONFIG_ROOT = Path(r"\\wsl.localhost\Ubuntu-24.04\root\.config")

DEFAULT_IDLE_MINUTES = 10
DEFAULT_GPU = "A100"
ALLOWED_GPUS = ("H100", "A100", "G4", "L4", "T4")

# Approximate VRAM hints for the 33.03 GB MXFP4 GGUF model
GPU_HINTS: dict[str, dict[str, str]] = {
    "H100": {"vram": "80 GB", "fit": "recommended", "note": "80 GB 显存，可完整装入 33 GB 模型并留足上下文显存"},
    "A100": {"vram": "40 / 80 GB", "fit": "recommended", "note": "首选卡型，40 GB+ 显存可完整装入 33 GB 模型"},
    "G4": {"vram": "96 GB", "fit": "recommended", "note": "RTX PRO 6000 Blackwell 96 GB（sm_120），大显存首选，适配大模型与 JoyAI 实时视频编辑"},
    "L4": {"vram": "24 GB", "fit": "warning", "note": "24 GB 显存小于 33 GB 权重，可能需部分层卸载到 CPU 或显存不足"},
    "T4": {"vram": "16 GB", "fit": "warning", "note": "16 GB 显存远小于 33 GB 权重，不适合纯 GPU 运行此模型"},
}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class AppConfig:
    """Runtime paths, network bindings, and security settings."""

    data_root: Path
    web_host: str = WEB_HOST
    web_port: int = WEB_PORT
    gateway_host: str = GATEWAY_HOST
    gateway_port: int = GATEWAY_PORT
    session_name: str = SESSION_NAME
    model_alias: str = MODEL_ALIAS
    wsl_distro: str = WSL_DISTRO
    wsl_cli_path: str = WSL_CLI_PATH
    wsl_config_root: Path = WSL_CONFIG_ROOT
    access_key: str = ""
    master_key: str = ""
    auto_start_gateway: bool = False
    gateway_advertised_url: str = ""
    new_api_url: str = ""
    panel_public_url: str = ""
    bark_url: str = ""
    custom_oauth_redirect_uri: str = ""
    gateway_queue_timeout: float = 60.0
    gateway_max_queue: int = 0  # 0 = dynamic max(32, total_capacity * 4)
    use_wsl: bool = sys.platform == "win32"

    @classmethod
    def default(cls) -> AppConfig:
        env_root = os.environ.get("COLAB_PANEL_ROOT")
        if env_root:
            root = Path(env_root)
        else:
            local_app_data = os.environ.get("LOCALAPPDATA")
            if local_app_data:
                root = Path(local_app_data) / "Colab2API"
            else:
                root = Path.home() / ".colab2api"

        is_win = sys.platform == "win32"
        return cls(
            data_root=root,
            web_host=os.environ.get("COLAB_PANEL_HOST", WEB_HOST),
            web_port=int(os.environ.get("COLAB_PANEL_PORT", str(WEB_PORT))),
            gateway_host=os.environ.get("COLAB_GATEWAY_HOST", GATEWAY_HOST),
            gateway_port=int(os.environ.get("COLAB_GATEWAY_PORT", str(GATEWAY_PORT))),
            model_alias=os.environ.get("COLAB_MODEL_ALIAS", MODEL_ALIAS).strip() or MODEL_ALIAS,
            access_key=os.environ.get("COLAB_PANEL_ACCESS_KEY", "").strip(),
            master_key=os.environ.get("COLAB_PANEL_MASTER_KEY", "").strip(),
            auto_start_gateway=_env_bool("COLAB_AUTO_START_GATEWAY", default=not is_win),
            gateway_advertised_url=os.environ.get("COLAB_GATEWAY_ADVERTISED_URL", "").strip().rstrip("/"),
            new_api_url=os.environ.get("COLAB_NEW_API_URL", NEW_API_URL).strip(),
            panel_public_url=os.environ.get("COLAB_PANEL_PUBLIC_URL", "").strip().rstrip("/"),
            bark_url=os.environ.get("COLAB_BARK_URL", "").strip().rstrip("/"),
            custom_oauth_redirect_uri=os.environ.get("COLAB_OAUTH_REDIRECT_URI", "").strip(),
            gateway_queue_timeout=float(os.environ.get("COLAB_GATEWAY_QUEUE_TIMEOUT", "60")),
            gateway_max_queue=int(os.environ.get("COLAB_GATEWAY_MAX_QUEUE", "0")),
            use_wsl=_env_bool("COLAB_USE_WSL", default=is_win),
        )

    @property
    def db_path(self) -> Path:
        return self.data_root / "panel.sqlite3"

    @property
    def oauth_client_path(self) -> Path:
        return self.data_root / "oauth-client.json"

    @property
    def oauth_scopes_path(self) -> Path:
        return self.data_root / "oauth-scopes.json"

    @property
    def cli_state_root(self) -> Path:
        return self.data_root / "cli-state"

    @property
    def bin_cache_dir(self) -> Path:
        return self.data_root / "bin-cache"

    @property
    def oauth_redirect_uri(self) -> str:
        if self.custom_oauth_redirect_uri:
            return self.custom_oauth_redirect_uri
        return f"http://localhost:{self.web_port}/oauth/callback"

    def account_cli_dir(self, account_id: str) -> Path:
        if self.use_wsl:
            if account_id == "primary":
                return self.wsl_config_root / "colab-cli"
            return self.wsl_config_root / "qwen4-colab-accounts" / account_id
        return self.cli_state_root / account_id
