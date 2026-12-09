"""Bark push notification helper (https://api.day.app/<key>/<title>/<body?group=...&ttl=600>)."""
from __future__ import annotations

from urllib.parse import quote, urlsplit

import requests

from .config import AppConfig
from .db import PanelDatabase

SETTING_BARK_URL = "bark_url"
SETTING_BARK_GROUP = "bark_group"
DEFAULT_BARK_GROUP = "colab-gpu"
DEFAULT_BARK_TTL = 600


def normalize_bark_base_url(raw: str) -> str:
    """Normalize a Bark URL (accepts either https://api.day.app/<key> or full template URL)."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Bark 推送地址须为有效的 http/https 网址，例如 https://api.day.app/<key>")
    segments = [seg for seg in parsed.path.split("/") if seg]
    if not segments:
        raise ValueError("Bark 推送地址缺少设备 Key，例如 https://api.day.app/<key>")
    # Keep scheme://host/<device_key> even if the user pasted .../key/title/body?group=...
    return f"{parsed.scheme}://{parsed.netloc}/{segments[0]}"


def mask_bark_url(base_url: str) -> str:
    if not base_url:
        return ""
    parsed = urlsplit(base_url)
    segs = [s for s in parsed.path.split("/") if s]
    if not segs:
        return base_url
    key = segs[0]
    masked = f"{key[:4]}...{key[-4:]}" if len(key) > 10 else "****"
    return f"{parsed.scheme}://{parsed.netloc}/{masked}"


class BarkNotifier:
    """Sends non-blocking, URL-safe Bark GET push notifications."""

    def __init__(self, config: AppConfig, db: PanelDatabase) -> None:
        self.config = config
        self.db = db

    def get_base_url(self) -> str:
        saved = self.db.get_setting(SETTING_BARK_URL, "").strip()
        if saved:
            return saved
        if self.config.bark_url:
            try:
                return normalize_bark_base_url(self.config.bark_url)
            except ValueError:
                return ""
        return ""

    def get_group(self) -> str:
        return self.db.get_setting(SETTING_BARK_GROUP, DEFAULT_BARK_GROUP).strip() or DEFAULT_BARK_GROUP

    def set_config(self, raw_url: str, group: str | None = None) -> dict[str, object]:
        normalized = normalize_bark_base_url(raw_url) if raw_url.strip() else ""
        self.db.set_setting(SETTING_BARK_URL, normalized)
        if group is not None:
            clean_group = group.strip() or DEFAULT_BARK_GROUP
            self.db.set_setting(SETTING_BARK_GROUP, clean_group)
        return self.status()

    def status(self) -> dict[str, object]:
        base = self.get_base_url()
        return {
            "configured": bool(base),
            "url_masked": mask_bark_url(base),
            "group": self.get_group(),
            "ttl": DEFAULT_BARK_TTL,
        }

    def send(
        self,
        title: str,
        body: str,
        *,
        group: str | None = None,
        ttl: int = DEFAULT_BARK_TTL,
        timeout: float = 10.0,
    ) -> tuple[bool, str]:
        base = self.get_base_url()
        if not base:
            return False, "未配置 Bark 推送地址"
        eff_group = (group or self.get_group()).strip() or DEFAULT_BARK_GROUP
        url = f"{base}/{quote(title, safe='')}/{quote(body, safe='')}"
        try:
            resp = requests.get(
                url,
                params={"group": eff_group, "ttl": str(ttl)},
                timeout=timeout,
            )
            if resp.ok:
                return True, f"Bark 推送已发送（HTTP {resp.status_code}）"
            return False, f"Bark 返回 HTTP {resp.status_code}"
        except Exception as exc:
            return False, f"Bark 发送异常（{type(exc).__name__}）"
