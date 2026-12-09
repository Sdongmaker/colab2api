"""Native Linux wrapper for google-colab-cli with per-account session/history/credential isolation."""
from __future__ import annotations

import os
import sys

from .config import AppConfig
from .storage import validate_account_id


def main() -> None:
    cfg = AppConfig.default()
    account = os.environ.get("QWEN_COLAB_ACCOUNT", "").strip() or "primary"
    validate_account_id(account)

    account_dir = cfg.cli_state_root / account
    account_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    os.environ["PYTHON_KEYRING_BACKEND"] = "colab_panel.keyring_backend.ColabPanelVaultBackend"
    os.environ["XDG_CONFIG_HOME"] = str(account_dir)
    os.environ["XDG_STATE_HOME"] = str(account_dir / "state")

    sys.argv[1:1] = ["--config", str(account_dir / "sessions.json")]

    from colab_cli.cli import main as colab_main
    from colab_cli.common import state
    from colab_cli.history import HistoryLogger

    state._history = HistoryLogger(str(account_dir / "history"))
    colab_main()


if __name__ == "__main__":
    main()
