"""Public entry points for generating Colab kernel bootstrap and control programs."""

from __future__ import annotations

from textwrap import dedent

from .config import MODEL_ALIAS
from .model_config import ModelProfile
from .notebook_common import DIRECT_TUNNEL_AGENT_PY, IDLE_GUARD_PY, build_monitor_script
from .notebook_flashhead import build_flashhead_bootstrap_script
from .notebook_joyai import build_joyai_bootstrap_script
from .notebook_laya import build_laya_bootstrap_script
from .notebook_llama_cpp import DEPLOY_QWEN4_SH, SESSION_INFERENCE_PY, build_llama_cpp_bootstrap_script
from .notebook_ssh import build_ssh_bootstrap_script
from .notebook_tts import build_tts_bootstrap_script

__all__ = [
    "DEPLOY_QWEN4_SH",
    "DIRECT_TUNNEL_AGENT_PY",
    "IDLE_GUARD_PY",
    "MODEL_ALIAS",
    "ModelProfile",
    "SESSION_INFERENCE_PY",
    "build_flashhead_bootstrap_script",
    "build_heartbeat_script",
    "build_joyai_bootstrap_script",
    "build_laya_bootstrap_script",
    "build_llama_cpp_bootstrap_script",
    "build_monitor_script",
    "build_policy_update_script",
    "build_remote_bootstrap_script",
    "build_ssh_bootstrap_script",
    "build_tts_bootstrap_script",
]


def build_remote_bootstrap_script(
    *,
    requested_gpu: str,
    idle_minutes: int,
    keep_alive: bool,
    max_concurrency: int = 1,
    probe_question: str = "请只回复就绪。",
    bin_cache_url: str = "",
    bin_cache_token: str = "",
    tunnel_url: str = "",
    tunnel_token: str = "",
    verify_mode: str = "fast",
    model_profile: ModelProfile | None = None,
) -> str:
    """Build the self-contained Python program executed inside the Colab kernel on startup."""
    profile = model_profile or ModelProfile()
    if profile.engine == "joyai":
        return build_joyai_bootstrap_script(
            requested_gpu=requested_gpu,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            max_concurrency=max_concurrency,
            bin_cache_url=bin_cache_url,
            bin_cache_token=bin_cache_token,
            tunnel_url=tunnel_url,
            tunnel_token=tunnel_token,
            model_profile=profile,
        )
    builder = {
        "laya": build_laya_bootstrap_script,
        "tts": build_tts_bootstrap_script,
        "flashhead": build_flashhead_bootstrap_script,
        "ssh": build_ssh_bootstrap_script,
    }.get(profile.engine)
    if builder is not None:
        return builder(
            requested_gpu=requested_gpu,
            idle_minutes=idle_minutes,
            keep_alive=keep_alive,
            max_concurrency=max_concurrency,
            tunnel_url=tunnel_url,
            tunnel_token=tunnel_token,
            model_profile=profile,
        )
    return build_llama_cpp_bootstrap_script(
        requested_gpu=requested_gpu,
        idle_minutes=idle_minutes,
        keep_alive=keep_alive,
        max_concurrency=max_concurrency,
        probe_question=probe_question,
        bin_cache_url=bin_cache_url,
        bin_cache_token=bin_cache_token,
        tunnel_url=tunnel_url,
        tunnel_token=tunnel_token,
        verify_mode=verify_mode,
        model_profile=profile,
    )


def build_policy_update_script(*, idle_minutes: int, keep_alive: bool) -> str:
    """Lightweight cell script to toggle keep-alive or update idle minutes on a live kernel."""
    return dedent(f"""
import json as _json
if "qwen_idle" in globals():
    if hasattr(qwen_idle, "set_keep_alive"):
        qwen_idle.configure({int(idle_minutes) * 60}, keep_alive={bool(keep_alive)!r})
        print("COLABPANEL_POLICY " + _json.dumps(qwen_idle.status(), ensure_ascii=False), flush=True)
    else:
        qwen_idle.configure(365 * 86400 if {bool(keep_alive)!r} else {int(idle_minutes) * 60})
        print("COLABPANEL_POLICY " + _json.dumps({{"keep_alive": {bool(keep_alive)!r}, "idle_minutes": {int(idle_minutes)}}}, ensure_ascii=False), flush=True)
else:
    print("COLABPANEL_NO_GUARD", flush=True)
""").lstrip()


def build_heartbeat_script(*, restore_remaining_seconds: float | None = None) -> str:
    """Silent Jupyter kernel heartbeat to prevent Google Colab's ~20m headless idle kill without resetting IdleRelease."""
    restore_val = None if restore_remaining_seconds is None else round(max(0.0, float(restore_remaining_seconds)), 1)
    return dedent(f"""
import json as _json
import time as _time
from pathlib import Path as _Path
_hb_meta = {{"ready": False, "keep_alive": None, "deadline_in": None, "unhooked_legacy": False}}
if "qwen_idle" in globals():
    if hasattr(qwen_idle, "mark_silent_cell"):
        qwen_idle.mark_silent_cell()
    # Self-heal legacy kernels: detach IPython cell hooks so colab-cli's hidden os.chdir('/content') preamble never resets IdleRelease.
    try:
        _ip = get_ipython()
        _cbs = getattr(getattr(_ip, "events", None), "callbacks", {{}})
        _removed = False
        for _ev_name in ("pre_run_cell", "post_run_cell"):
            _lst = _cbs.get(_ev_name)
            if isinstance(_lst, list):
                _before = len(_lst)
                _lst[:] = [fn for fn in _lst if getattr(fn, "__self__", None) is not qwen_idle]
                if len(_lst) < _before:
                    _removed = True
        if _removed:
            _hb_meta["unhooked_legacy"] = True
            with qwen_idle.lock:
                # Undo active increment from pre_run_cell of this very cell since post_run_cell was just detached.
                qwen_idle.active = max(0, qwen_idle.active - 1)
                _restore_rem = {restore_val!r}
                if (not qwen_idle.keep_alive) and _restore_rem is not None:
                    qwen_idle.deadline = min(qwen_idle.deadline, _time.monotonic() + float(_restore_rem))
                qwen_idle.lock.notify_all()
    except Exception:
        pass
    try:
        with qwen_idle.lock:
            _hb_meta["keep_alive"] = bool(qwen_idle.keep_alive)
            if not qwen_idle.keep_alive:
                _hb_meta["deadline_in"] = round(max(0.0, qwen_idle.deadline - _time.monotonic()), 1)
    except Exception:
        pass
if "model_is_ready" in globals() and "env" in globals():
    try:
        _key = _Path(env["QWEN_KEY_FILE"]).read_text().strip().splitlines()[0]
        _hb_meta["ready"] = bool(model_is_ready({{"Authorization": "Bearer " + _key}}))
    except Exception:
        _hb_meta["ready"] = False
print("COLABPANEL_HEARTBEAT " + _json.dumps(_hb_meta, ensure_ascii=False), flush=True)
""").lstrip()
