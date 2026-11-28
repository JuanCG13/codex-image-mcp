"""Settings from the environment, falling back to a private config file.

The file (default ~/.config/codex-image-mcp/config.env, or $CODEX_IMAGE_CONFIG) holds
KEY=VALUE lines and is written by scripts/setup-openrouter.sh, so teammates do not have to put
an API key in their MCP client's config. A variable set in the environment always wins.
"""
from __future__ import annotations

import os
from pathlib import Path

SETUP_HINT = ("run scripts/setup-openrouter.sh from the codex-image-mcp repository, or set "
              "OPENROUTER_API_KEY in the MCP server's environment")


def config_path() -> Path:
    if os.environ.get("CODEX_IMAGE_CONFIG"):
        return Path(os.environ["CODEX_IMAGE_CONFIG"]).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "codex-image-mcp" / "config.env"


def _file_values() -> dict[str, str]:
    try:
        lines = config_path().read_text().splitlines()
    except OSError:
        return {}
    values = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def get(name: str) -> str | None:
    """The environment's value of name, else the config file's, else None."""
    return os.environ.get(name) or _file_values().get(name) or None
