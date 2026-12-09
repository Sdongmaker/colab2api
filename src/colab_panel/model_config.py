"""Persisted default model profile & presets for flexible Colab GGUF deployment."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from .db import PanelDatabase

MODEL_SETTING_KEY = "default_model_config"
SAFE_ALIAS_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,79}$")
SAFE_REPO_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._/-]+\.gguf$")
SAFE_REV_RE = re.compile(r"^[a-zA-Z0-9._/-]{1,80}$")
ALLOWED_REASONING = ("on", "off")
ALLOWED_REASONING_EFFORTS = ("low", "high", "xhigh", "off")


@dataclass(frozen=True)
class ModelProfile:
    preset_id: str = "qwen4-ja-fixed"
    alias: str = "qwen4-ja-fixed"
    repo: str = "soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF"
    filename: str = "Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF.gguf"
    revision: str = "2f5b36ccd9a25adb785059b2128309831f3fb795"
    size_bytes: int = 33025704448
    sha256: str = "9eecff9fb72e34b2a8980a7ca1ed6bc319de6d4a6b035b55ac392b9c64e3de58"
    offload_pattern: str = r"per_layer_token_embd\.weight=CPU"
    reasoning: str = "on"
    reasoning_effort: str = "low"

    @property
    def cache_marker(self) -> str:
        raw = f"{self.repo}:{self.revision}:{self.filename}".encode()
        return f"prepared-7f6ead10-{hashlib.sha256(raw).hexdigest()[:12]}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "preset_id": "qwen4-ja-fixed",
        "name": "Qwen4-35B-A3B Uncensored (MXFP4 · 默认)",
        "alias": "qwen4-ja-fixed",
        "repo": "soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF",
        "filename": "Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF.gguf",
        "revision": "2f5b36ccd9a25adb785059b2128309831f3fb795",
        "size_bytes": 33025704448,
        "sha256": "9eecff9fb72e34b2a8980a7ca1ed6bc319de6d4a6b035b55ac392b9c64e3de58",
        "offload_pattern": r"per_layer_token_embd\.weight=CPU",
        "reasoning": "on",
        "reasoning_effort": "low",
        "note": "35B-A3B MoE（MXFP4 ~33 GB，A100 40GB 可开 1M 上下文）",
    },
    {
        "preset_id": "qwen4-35b-a3b-official",
        "name": "Qwen4-35B-A3B 官方 GGUF (Unsloth MXFP4)",
        "alias": "qwen4-35b-a3b",
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "filename": "Qwen4-35B-A3B-MXFP4_MOE.gguf",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": r"per_layer_token_embd\.weight=CPU",
        "reasoning": "on",
        "reasoning_effort": "low",
        "note": "官方原版通用/代码能力，支持 1M 上下文与自动识别文件大小",
    },
)


def validate_model_profile(data: dict[str, Any]) -> ModelProfile:
    preset_id = str(data.get("preset_id") or "custom").strip()[:48]
    alias = str(data.get("alias") or "").strip()
    repo = str(data.get("repo") or "").strip()
    filename = str(data.get("filename") or "").strip().lstrip("/")
    revision = str(data.get("revision") or "main").strip()
    size_bytes = int(data.get("size_bytes") or 0)
    sha256 = str(data.get("sha256") or "").strip().lower()
    offload_pattern = str(data.get("offload_pattern") or "").strip()
    reasoning = str(data.get("reasoning") or "on").strip().lower()
    reasoning_effort = str(data.get("reasoning_effort") or "low").strip().lower()

    if not SAFE_ALIAS_RE.fullmatch(alias):
        raise ValueError("模型别名格式无效（仅支持字母、数字及 . _ : / -，最长 80 字符）。")
    if not SAFE_REPO_RE.fullmatch(repo):
        raise ValueError("HuggingFace 仓库格式须为 owner/repo。")
    if not SAFE_FILENAME_RE.fullmatch(filename) or ".." in filename:
        raise ValueError("模型文件名须为有效的 .gguf 文件路径。")
    if not SAFE_REV_RE.fullmatch(revision) or ".." in revision:
        raise ValueError("版本/分支名格式无效。")
    if size_bytes < 0:
        raise ValueError("模型体积不能为负数。")
    if sha256 and not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("SHA-256 校验值须为 64 位十六进制字符串或留空。")
    if len(offload_pattern) > 120 or any(ch in offload_pattern for ch in ("\n", "\r", "'", '"', ";", "`", "$")):
        raise ValueError("层卸载规则包含不允许的字符。")
    if reasoning not in ALLOWED_REASONING:
        raise ValueError("思考模式仅支持 on 或 off。")
    if reasoning_effort == "medium":
        reasoning_effort = "low"
    elif reasoning_effort == "none":
        reasoning_effort = "off"
    if reasoning_effort not in ALLOWED_REASONING_EFFORTS:
        raise ValueError("思考强度仅支持 low / high / xhigh / off。")

    return ModelProfile(
        preset_id=preset_id,
        alias=alias,
        repo=repo,
        filename=filename,
        revision=revision,
        size_bytes=size_bytes,
        sha256=sha256,
        offload_pattern=offload_pattern,
        reasoning=reasoning,
        reasoning_effort=reasoning_effort,
    )


class ModelConfigStore:
    """Loads & persists the active default model profile used for newly launched GPUs."""

    def __init__(self, db: PanelDatabase) -> None:
        self.db = db

    def get_profile(self) -> ModelProfile:
        raw = self.db.get_setting(MODEL_SETTING_KEY, "")
        if not raw:
            return ModelProfile()
        try:
            return validate_model_profile(json.loads(raw))
        except Exception:
            return ModelProfile()

    def save_profile(self, patch: dict[str, Any]) -> ModelProfile:
        # If switching to a built-in preset by preset_id without custom repo/filename overrides, hydrate preset defaults.
        preset_id = patch.get("preset_id")
        if preset_id and preset_id != "custom":
            matched = next((p for p in MODEL_PRESETS if p["preset_id"] == preset_id), None)
            if matched is not None:
                merged = {k: v for k, v in matched.items() if k not in ("name", "note")}
                for key, val in patch.items():
                    if val is not None:
                        merged[key] = val
                profile = validate_model_profile(merged)
                self.db.set_setting(MODEL_SETTING_KEY, json.dumps(profile.to_dict(), ensure_ascii=False))
                return profile

        current = self.get_profile().to_dict()
        for key, val in patch.items():
            if val is not None:
                current[key] = val
        profile = validate_model_profile(current)
        self.db.set_setting(MODEL_SETTING_KEY, json.dumps(profile.to_dict(), ensure_ascii=False))
        return profile

    def serialize(self) -> dict[str, Any]:
        return {
            "active": self.get_profile().to_dict(),
            "presets": list(MODEL_PRESETS),
        }
