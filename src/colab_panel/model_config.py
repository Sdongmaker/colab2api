"""Persisted default model profile & presets for flexible Colab GGUF deployment."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from .config import ALLOWED_GPUS, MODEL_ALIAS
from .db import PanelDatabase

MODEL_SETTING_KEY = "default_model_config"
SAFE_ALIAS_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,79}$")
SAFE_REPO_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._/-]+\.gguf$")
SAFE_REV_RE = re.compile(r"^[a-zA-Z0-9._/-]{1,80}$")
ALLOWED_ENGINES = ("llama_cpp", "laya", "tts", "flashhead", "joyai", "ssh")
ALLOWED_REASONING = ("on", "off")
ALLOWED_REASONING_EFFORTS = ("low", "high", "xhigh", "off")
SAFE_LAYA_MODELS_RE = re.compile(r"^[a-zA-Z0-9._,:/@=-]{0,120}$")


@dataclass(frozen=True)
class ModelProfile:
    preset_id: str = "qwen4-ja-fixed"
    engine: str = "llama_cpp"  # llama_cpp | laya
    alias: str = MODEL_ALIAS
    repo: str = "soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF"
    filename: str = "Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF.gguf"
    revision: str = "2f5b36ccd9a25adb785059b2128309831f3fb795"
    size_bytes: int = 33025704448
    sha256: str = "9eecff9fb72e34b2a8980a7ca1ed6bc319de6d4a6b035b55ac392b9c64e3de58"
    shard2_size_bytes: int = 0
    shard2_sha256: str = ""
    lora_file: str = ""
    lora_size_bytes: int = 0
    lora_sha256: str = ""
    offload_pattern: str = r"per_layer_token_embd\.weight=CPU"
    reasoning: str = "on"
    reasoning_effort: str = "low"
    laya_models: str = ""

    @property
    def cache_marker(self) -> str:
        if self.engine in ("laya", "tts", "flashhead", "joyai"):
            raw = f"{self.engine}:{self.alias}:{self.repo}:{self.laya_models}".encode()
            return f"prepared-{self.engine}-{hashlib.sha256(raw).hexdigest()[:12]}"
        if self.lora_file:
            raw = f"{self.repo}:{self.revision}:{self.filename}:{self.lora_file}".encode()
        else:
            raw = f"{self.repo}:{self.revision}:{self.filename}".encode()
        return f"prepared-7f6ead10-{hashlib.sha256(raw).hexdigest()[:12]}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "preset_id": "qwen4-atomic-q8",
        "engine": "llama_cpp",
        "name": "AtomicChat Qwen4-35B-A3B Uncensored (Q8_0 完全体 + v6 Repair · H100)",
        "alias": "qwen4-35b-a3b-uncensored",
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "filename": "Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
        "revision": "dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd",
        "size_bytes": 38232744224,
        "sha256": "66e3792b6bfccd284bc29cf8d59f436e01962caef4c3bb77940f2a4e09c14e98",
        "shard2_size_bytes": 21760487616,
        "shard2_sha256": "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
        "lora_file": "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
        "lora_size_bytes": 4006208,
        "lora_sha256": "3b7dcd443e382f838a2e39a8a20d499bee2adf2f1095d1e99e263975618fb1ae",
        "offload_pattern": r"per_layer_token_embd\.weight=CPU",
        "reasoning": "on",
        "reasoning_effort": "low",
        "laya_models": "",
        "recommended_gpus": ["H100", "G4"],
        "note": "8-bit Q8_0 完全体双分片（显存 ~35.6 GiB + 内存 ~20.3 GiB PLE）+ v6 Repair LoRA，H100 80GB / G4 96GB 可开 1M 上下文",
    },
    {
        "preset_id": "qwen4-ja-fixed",
        "engine": "llama_cpp",
        "name": "Qwen4-35B-A3B Uncensored (MXFP4 · A100/H100/G4)",
        "alias": "qwen4-ja-fixed",
        "repo": "soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF",
        "filename": "Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF.gguf",
        "revision": "2f5b36ccd9a25adb785059b2128309831f3fb795",
        "size_bytes": 33025704448,
        "sha256": "9eecff9fb72e34b2a8980a7ca1ed6bc319de6d4a6b035b55ac392b9c64e3de58",
        "offload_pattern": r"per_layer_token_embd\.weight=CPU",
        "reasoning": "on",
        "reasoning_effort": "low",
        "laya_models": "",
        "recommended_gpus": ["A100", "H100", "G4"],
        "note": "35B-A3B MoE（MXFP4 ~33 GB，A100 40GB / H100 / G4 可开 1M 上下文）",
    },
    {
        "preset_id": "qwen4-35b-a3b-official",
        "engine": "llama_cpp",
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
        "laya_models": "",
        "recommended_gpus": ["A100", "H100", "G4"],
        "note": "官方原版通用/代码能力，支持 1M 上下文与自动识别文件大小",
    },
    {
        "preset_id": "qwen3-14b-q4",
        "engine": "llama_cpp",
        "name": "Qwen3-14B 实时直播大脑 (Q4_K_M · T4/L4/A100 秒开)",
        "alias": "qwen3-14b",
        "repo": "Qwen/Qwen3-14B-GGUF",
        "filename": "Qwen3-14B-Q4_K_M.gguf",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "",
        "recommended_gpus": ["T4", "L4", "A100", "H100", "G4"],
        "note": "Qwen3-14B 官方 Q4_K_M (~9.0 GB，T4/L4 全层满血入显存，关闭思考链首字延迟极低)",
    },
    {
        "preset_id": "laya-vega-top",
        "engine": "laya",
        "name": "Laya v0.5 Vega-U 顶配决策引擎 (T4/L4 推荐)",
        "alias": "laya",
        "repo": "convaiinnovations/laya",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "auto",
        "recommended_gpus": ["T4", "L4", "A100", "H100", "G4"],
        "note": "多卡型自适应多副本运行 Laya v0.5 Vega-U（T4×2 / L4×3 / A100×4-6 / H100·G4×6 进程池，支持 new-api 与 /v1/systemone）",
    },
    {
        "preset_id": "laya-multilingual",
        "engine": "laya",
        "name": "Laya 多语言极速版 (mmBERT 322M · T4)",
        "alias": "laya-multilingual",
        "repo": "convaiinnovations/laya-multilingual",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "multilingual,typed-decisions",
        "recommended_gpus": ["T4", "L4"],
        "note": "mmBERT-base 322M 多语言 + 结构化决策，显存 <2 GB，极速冷启动",
    },
    {
        "preset_id": "voxcpm2-2b",
        "engine": "tts",
        "name": "VoxCPM2 2B 多语种声音克隆 TTS (L4/A100/H100)",
        "alias": "voxcpm2",
        "repo": "openbmb/VoxCPM2",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "",
        "recommended_gpus": ["L4", "A100", "H100", "G4"],
        "note": "OpenBMB VoxCPM2 2B（48kHz 流式语音合成 + 中/日/英零样本声音克隆，显存 ~8 GB）",
    },
    {
        "preset_id": "flashhead-pro",
        "engine": "flashhead",
        "name": "SoulX-FlashHead Pro 实时口型渲染 (H100/G4 专属)",
        "alias": "flashhead-pro",
        "repo": "Soul-AILab/SoulX-FlashHead-1_3B",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "pro",
        "recommended_gpus": ["H100", "G4"],
        "note": "SoulX-FlashHead 1.3B Pro（Wan 2.1 VAE 高画质 + LOSSY_ACCEL 加速，H100 / G4 实时流式输出）",
    },
    {
        "preset_id": "flashhead-lite",
        "engine": "flashhead",
        "name": "SoulX-FlashHead Lite 极速口型渲染 (L4/A100/H100/G4)",
        "alias": "flashhead-lite",
        "repo": "Soul-AILab/SoulX-FlashHead-1_3B",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "lite",
        "recommended_gpus": ["L4", "A100", "H100", "G4"],
        "note": "SoulX-FlashHead 1.3B Lite（LTX VAE 蒸馏版，90+ FPS 超低延迟，单卡可驱动多路直播流）",
    },
    {
        "preset_id": "joyai-v2v-480p",
        "engine": "joyai",
        "name": "JoyAI-Video-Edit v1.1 实时换装/换背景 (480p 竖屏 24FPS · H100/G4)",
        "alias": "joyai-v2v-480p",
        "repo": "jdopensource/JoyAI-Video-Edit",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "480x840@24,pe=none",
        "recommended_gpus": ["H100", "G4"],
        "note": "JoyAI-Video-Edit v1.1 (face++) 16B FP8 实时流式换装/换人/换背景（竖屏 480×840 @ 24 FPS，关闭本地 27B PE，支持 H100 80GB / G4 RTX PRO 6000 96GB）",
    },
    {
        "preset_id": "joyai-v2v-720p",
        "engine": "joyai",
        "name": "JoyAI-Video-Edit v1.1 实时换装/换背景 (720p 竖屏 20FPS · H100/G4 高清)",
        "alias": "joyai-v2v-720p",
        "repo": "jdopensource/JoyAI-Video-Edit",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "720x1248@20,pe=none",
        "recommended_gpus": ["H100", "G4"],
        "note": "JoyAI-Video-Edit v1.1 (face++) 16B FP8 实时高清流式编辑（竖屏 720×1248 @ 20 FPS，稳态显存 ~46.5 GiB，支持 H100 80GB / G4 96GB）",
    },
    {
        "preset_id": "ssh-dev",
        "engine": "ssh",
        "name": "SSH 独立开发机 (独占 GPU · 支持 VS Code Remote-SSH)",
        "alias": "ssh-dev",
        "repo": "",
        "filename": "",
        "revision": "main",
        "size_bytes": 0,
        "sha256": "",
        "offload_pattern": "",
        "reasoning": "off",
        "reasoning_effort": "off",
        "laya_models": "",
        "recommended_gpus": ["T4", "L4", "A100", "H100", "G4"],
        "note": "干净 Ubuntu + GPU + SSH 反向隧道，可直接分发给组员独占使用，不暴露任何 Google 账号或面板信息",
    },
)


def default_preset_for_gpu(gpu: str) -> str | None:
    """Return GPU-matched preset ID for lightweight cards (T4/L4 -> Laya top), or None to use global default LLM."""
    if str(gpu or "").upper() in ("T4", "L4"):
        return "laya-vega-top"
    return None


MAX_WORKER_CONCURRENCY = 32


def recommended_laya_replicas_for(gpu: str, vram_mib: int = 0) -> int:
    """Return safe in-card laya-serve replica count tuned by actual VRAM (or GPU family)."""
    if vram_mib >= 70000:
        return 6
    if vram_mib >= 36000:
        return 4
    if vram_mib >= 21000:
        return 3
    if vram_mib >= 13000:
        return 2
    if vram_mib > 0:
        return 1
    g = str(gpu or "").upper()
    if g in ("H100", "G4"):
        return 6
    if g == "A100":
        return 4
    if g == "L4":
        return 3
    if g == "T4":
        return 2
    return 1


def recommended_concurrency_for(gpu: str, engine: str = "llama_cpp") -> int:
    """Return empirically tuned default per-GPU concurrency slots for each GPU & engine."""
    eng = str(engine or "").lower()
    g = str(gpu or "").upper()
    if eng == "laya":
        if g in ("H100", "G4"):
            return 32
        if g == "A100":
            return 24
        if g == "L4":
            return 18
        if g == "T4":
            return 12
        return 6
    if eng == "tts":
        return 6 if g in ("A100", "H100", "G4") else 4
    if eng == "flashhead":
        return 2 if g in ("H100", "G4") else 1
    if eng == "joyai":
        return 1
    if eng == "ssh":
        return 1
    if g in ("H100", "G4"):
        return 6
    if g == "A100":
        return 4
    if g == "L4":
        return 2
    return 1


def validate_model_profile(data: dict[str, Any]) -> ModelProfile:
    preset_id = str(data.get("preset_id") or "custom").strip()[:48]
    engine = str(data.get("engine") or "llama_cpp").strip().lower()
    alias = str(data.get("alias") or "").strip()
    repo = str(data.get("repo") or "").strip()
    filename = str(data.get("filename") or "").strip().lstrip("/")
    revision = str(data.get("revision") or "main").strip()
    size_bytes = int(data.get("size_bytes") or 0)
    sha256 = str(data.get("sha256") or "").strip().lower()
    shard2_size_bytes = int(data.get("shard2_size_bytes") or 0)
    shard2_sha256 = str(data.get("shard2_sha256") or "").strip().lower()
    lora_file = str(data.get("lora_file") or "").strip().lstrip("/")
    lora_size_bytes = int(data.get("lora_size_bytes") or 0)
    lora_sha256 = str(data.get("lora_sha256") or "").strip().lower()
    offload_pattern = str(data.get("offload_pattern") or "").strip()
    reasoning = str(data.get("reasoning") or ("off" if engine != "llama_cpp" else "on")).strip().lower()
    reasoning_effort = str(data.get("reasoning_effort") or ("off" if engine != "llama_cpp" else "low")).strip().lower()
    laya_models = str(data.get("laya_models") or "").strip()

    if engine not in ALLOWED_ENGINES:
        raise ValueError(f"引擎仅支持 {', '.join(ALLOWED_ENGINES)}。")
    if not SAFE_ALIAS_RE.fullmatch(alias):
        raise ValueError("模型别名格式无效（仅支持字母、数字及 . _ : / -，最长 80 字符）。")
    if engine == "llama_cpp":
        if not SAFE_REPO_RE.fullmatch(repo):
            raise ValueError("HuggingFace 仓库格式须为 owner/repo。")
        if not SAFE_FILENAME_RE.fullmatch(filename) or ".." in filename:
            raise ValueError("模型文件名须为有效的 .gguf 文件路径。")
        shard_match = re.search(r"-([0-9]{5})-of-([0-9]{5})\.gguf$", filename)
        if shard_match and (int(shard_match.group(1)) != 1 or int(shard_match.group(2)) < 1):
            raise ValueError("多分片 GGUF 请填写第 1 个分片文件名（*-00001-of-0000N.gguf），其余分片将自动连带下载。")
        if lora_file and (not SAFE_FILENAME_RE.fullmatch(lora_file) or ".." in lora_file):
            raise ValueError("LoRA 文件名须为有效的 .gguf 文件路径或留空。")
        if not SAFE_REV_RE.fullmatch(revision) or ".." in revision:
            raise ValueError("版本/分支名格式无效。")
        if size_bytes < 0 or shard2_size_bytes < 0 or lora_size_bytes < 0:
            raise ValueError("模型体积不能为负数。")
        for label, digest_val in (("SHA-256", sha256), ("分片 2 SHA-256", shard2_sha256), ("LoRA SHA-256", lora_sha256)):
            if digest_val and not re.fullmatch(r"[0-9a-f]{64}", digest_val):
                raise ValueError(f"{label} 校验值须为 64 位十六进制字符串或留空。")
        if len(offload_pattern) > 120 or any(ch in offload_pattern for ch in ("\n", "\r", "'", '"', ";", "`", "$")):
            raise ValueError("层卸载规则包含不允许的字符。")
    else:
        if repo and not SAFE_REPO_RE.fullmatch(repo):
            raise ValueError("HuggingFace 仓库格式须为 owner/repo。")
        if not SAFE_LAYA_MODELS_RE.fullmatch(laya_models):
            raise ValueError("Laya 模型列表格式无效。")
        size_bytes = 0
        sha256 = ""
        shard2_size_bytes = 0
        shard2_sha256 = ""
        lora_file = ""
        lora_size_bytes = 0
        lora_sha256 = ""
        offload_pattern = ""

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
        engine=engine,
        alias=alias,
        repo=repo,
        filename=filename,
        revision=revision,
        size_bytes=size_bytes,
        sha256=sha256,
        shard2_size_bytes=shard2_size_bytes,
        shard2_sha256=shard2_sha256,
        lora_file=lora_file,
        lora_size_bytes=lora_size_bytes,
        lora_sha256=lora_sha256,
        offload_pattern=offload_pattern,
        reasoning=reasoning,
        reasoning_effort=reasoning_effort,
        laya_models=laya_models,
    )


class ModelConfigStore:
    """Loads & persists the active default model profile used for newly launched GPUs."""

    def __init__(self, db: PanelDatabase, *, default_alias: str = MODEL_ALIAS) -> None:
        self.db = db
        if not SAFE_ALIAS_RE.fullmatch(default_alias):
            raise ValueError("COLAB_MODEL_ALIAS 格式无效，请检查模型别名。")
        self.default_profile = ModelProfile(alias=default_alias)

    def get_profile(self) -> ModelProfile:
        raw = self.db.get_setting(MODEL_SETTING_KEY, "")
        if not raw:
            return self.default_profile
        try:
            return validate_model_profile(json.loads(raw))
        except Exception:
            return self.default_profile

    def save_profile(self, patch: dict[str, Any]) -> ModelProfile:
        # If switching to a built-in preset by preset_id without custom repo/filename overrides, hydrate preset defaults.
        preset_id = patch.get("preset_id")
        if preset_id and preset_id != "custom":
            matched = next((p for p in MODEL_PRESETS if p["preset_id"] == preset_id), None)
            if matched is not None:
                merged = {k: v for k, v in matched.items() if k not in ("name", "note", "recommended_gpus")}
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

    def resolve_profile_for_launch(
        self,
        *,
        model_preset: str | None = None,
        gpu: str | None = None,
    ) -> ModelProfile:
        """Resolve the immutable model profile snapshotted onto a worker at launch/hunt time."""
        token = (model_preset or "").strip()
        if token == "auto":
            smart = default_preset_for_gpu(gpu or "")
            token = smart or ""
        if not token or token == "default":
            return self.get_profile()
        matched = next(
            (p for p in MODEL_PRESETS if p["preset_id"] == token or p["alias"] == token),
            None,
        )
        if matched is None:
            raise ValueError(f"未找到模型预设：{token}")
        clean = {k: v for k, v in matched.items() if k not in ("name", "note", "recommended_gpus")}
        return validate_model_profile(clean)

    def profile_from_json(self, raw: str | None) -> ModelProfile:
        if not raw:
            return self.get_profile()
        try:
            return validate_model_profile(json.loads(raw))
        except Exception:
            return self.get_profile()

    def serialize(self) -> dict[str, Any]:
        return {
            "active": self.get_profile().to_dict(),
            "presets": list(MODEL_PRESETS),
            "recommended_concurrency": {
                engine: {gpu: recommended_concurrency_for(gpu, engine) for gpu in ALLOWED_GPUS}
                for engine in ALLOWED_ENGINES
            },
            "default_presets": {gpu: default_preset_for_gpu(gpu) or "default" for gpu in ALLOWED_GPUS},
        }
