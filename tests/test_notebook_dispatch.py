"""Verify that every preset uses its matching self-contained kernel program."""

import pytest

from colab_panel import notebook
from colab_panel.model_config import MODEL_PRESETS, validate_model_profile


@pytest.mark.parametrize("preset", MODEL_PRESETS, ids=[p["preset_id"] for p in MODEL_PRESETS])
def test_bootstrap_dispatch_for_every_preset(preset: dict) -> None:
    profile = validate_model_profile(preset)
    builder = {
        "llama_cpp": notebook.build_llama_cpp_bootstrap_script,
        "laya": notebook.build_laya_bootstrap_script,
        "tts": notebook.build_tts_bootstrap_script,
        "flashhead": notebook.build_flashhead_bootstrap_script,
        "ssh": notebook.build_ssh_bootstrap_script,
    }[profile.engine]
    shared = {
        "requested_gpu": "H100",
        "idle_minutes": 18,
        "keep_alive": True,
        "max_concurrency": 6,
        "tunnel_url": "wss://example.invalid/worker",
        "tunnel_token": "example",
        "model_profile": profile,
    }
    llama_options = {
        "probe_question": "仅回复 '好'",
        "bin_cache_url": "https://example.invalid/cache",
        "bin_cache_token": "example",
        "verify_mode": "strict",
    }
    program = notebook.build_remote_bootstrap_script(**shared, **llama_options)
    expected = builder(**shared, **llama_options) if profile.engine == "llama_cpp" else builder(**shared)
    assert program == expected
    assert notebook.IDLE_GUARD_PY in program
    assert notebook.DIRECT_TUNNEL_AGENT_PY in program
    assert notebook.build_monitor_script() in program
    compile(program, profile.preset_id, "exec")
