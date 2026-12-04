"""The plugin, the Python package and the lock agree on Autofit's version.

Claude Code updates an installed plugin only when plugin.json's version changes,
so a release bumps it in all three places at once (CONTRIBUTING.md, Releasing).
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test__version__same_in_plugin_pyproject_and_lock() -> None:
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = [p["version"] for p in lock["package"] if p["name"] == "autofit"]

    assert locked == [pyproject["project"]["version"]], "run `uv lock`"
    assert plugin["version"] == pyproject["project"]["version"]
