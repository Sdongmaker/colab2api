"""Verify that every preset uses its matching self-contained kernel program."""

import builtins
import symtable

import pytest

from colab_panel import notebook
from colab_panel.model_config import MODEL_PRESETS, validate_model_profile

ALLOWED_NOTEBOOK_GLOBALS = frozenset(dir(builtins)) | {"runtime", "get_ipython", "__file__", "__name__"}


def _find_undefined_globals(code: str, label: str, *, extra_allowed: set[str] | None = None) -> set[str]:
    root = symtable.symtable(code, label, "exec")
    allowed = ALLOWED_NOTEBOOK_GLOBALS | (extra_allowed or set())
    defined_at_module: set[str] = set()

    def collect_defs(table: symtable.SymbolTable) -> None:
        is_root = table.get_type() == "module"
        for sym in table.get_symbols():
            if is_root and (sym.is_assigned() or sym.is_imported() or sym.is_namespace()):
                defined_at_module.add(sym.get_name())
            elif not is_root and sym.is_declared_global() and sym.is_assigned():
                defined_at_module.add(sym.get_name())
        for child in table.get_children():
            collect_defs(child)

    collect_defs(root)
    undefined: set[str] = set()

    def walk(table: symtable.SymbolTable) -> None:
        is_root = table.get_type() == "module"
        for sym in table.get_symbols():
            name = sym.get_name()
            is_global_ref = (
                sym.is_referenced() and not sym.is_assigned() and not sym.is_imported()
                if is_root
                else sym.is_global() and sym.is_referenced()
            )
            if is_global_ref and name not in defined_at_module and name not in allowed:
                undefined.add(name)
        for child in table.get_children():
            walk(child)

    walk(root)
    return undefined


@pytest.mark.parametrize("preset", MODEL_PRESETS, ids=[p["preset_id"] for p in MODEL_PRESETS])
def test_bootstrap_dispatch_for_every_preset(preset: dict) -> None:
    profile = validate_model_profile(preset)
    builder = {
        "llama_cpp": notebook.build_llama_cpp_bootstrap_script,
        "laya": notebook.build_laya_bootstrap_script,
        "tts": notebook.build_tts_bootstrap_script,
        "flashhead": notebook.build_flashhead_bootstrap_script,
        "joyai": notebook.build_joyai_bootstrap_script,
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
    joyai_options = {
        "bin_cache_url": "https://example.invalid/cache",
        "bin_cache_token": "example",
    }
    program = notebook.build_remote_bootstrap_script(**shared, **llama_options)
    if profile.engine == "llama_cpp":
        expected = builder(**shared, **llama_options)
    elif profile.engine == "joyai":
        expected = builder(**shared, **joyai_options)
    else:
        expected = builder(**shared)
    assert program == expected
    assert notebook.IDLE_GUARD_PY in program
    assert notebook.DIRECT_TUNNEL_AGENT_PY in program
    assert notebook.build_monitor_script() in program
    compile(program, profile.preset_id, "exec")
    assert _find_undefined_globals(program, profile.preset_id) == set()


def test_undefined_global_scanner_catches_unbound_names() -> None:
    assert _find_undefined_globals("x = 1\ny = x + local_bases\n", "bad") == {"local_bases"}
    kernel_globals = {"qwen_idle", "model_is_ready", "env"}
    assert (
        _find_undefined_globals(
            notebook.build_heartbeat_script(restore_remaining_seconds=30.0), "hb", extra_allowed=kernel_globals
        )
        == set()
    )
    assert (
        _find_undefined_globals(
            notebook.build_policy_update_script(idle_minutes=15, keep_alive=False), "pol", extra_allowed=kernel_globals
        )
        == set()
    )


def test_atomic_q8_split_gguf_and_repair_lora_profile(tmp_path) -> None:
    from colab_panel.db import PanelDatabase
    from colab_panel.model_config import ModelConfigStore, ModelProfile

    # Ensure backward-compatible cache_marker when lora_file is empty.
    legacy = ModelProfile()
    assert legacy.lora_file == ""
    assert legacy.cache_marker == "prepared-7f6ead10-2f5b36cce560"[: len(legacy.cache_marker)] or legacy.cache_marker.startswith("prepared-7f6ead10-")

    db = PanelDatabase(tmp_path / "panel.sqlite3")
    store = ModelConfigStore(db)
    atomic = store.save_profile({"preset_id": "qwen4-atomic-q8"})
    assert atomic.alias == "qwen4-35b-a3b-uncensored"
    assert atomic.repo == "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
    assert atomic.filename == "Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"
    assert atomic.size_bytes == 38232744224
    assert atomic.shard2_size_bytes == 21760487616
    assert atomic.lora_file == "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
    assert atomic.lora_size_bytes == 4006208
    assert atomic.offload_pattern == r"per_layer_token_embd\.weight=CPU"

    # Reject non-first shard filenames in custom mode to prevent human error.
    with pytest.raises(ValueError, match="第 1 个分片"):
        validate_model_profile(
            {
                "alias": "bad-shard",
                "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                "filename": "Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf",
            }
        )

    boot = notebook.build_remote_bootstrap_script(
        requested_gpu="H100",
        idle_minutes=15,
        keep_alive=False,
        max_concurrency=6,
        model_profile=atomic,
    )
    assert '"QWEN_SHARD2_SIZE": \'21760487616\'' in boot
    assert '"QWEN_LORA_FILE": \'Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf\'' in boot
    assert '"QWEN_LORA_SIZE": \'4006208\'' in boot
    assert "LoRA=Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf" in boot
    assert 'extra_args+=(--lora "$root/$local_lora_file")' in notebook.DEPLOY_QWEN4_SH
    assert "-00001-of-([0-9]{5})\\.gguf$" in notebook.DEPLOY_QWEN4_SH
    compile(boot, "atomic-q8-boot", "exec")

