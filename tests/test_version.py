"""Both plugin manifests, the Python package and the lock agree on the version.

Claude Code updates an installed plugin only when its manifest's version
changes, so a release bumps it in all four places at once (CONTRIBUTING.md, Releasing).
"""

from __future__ import annotations

import json
import tomllib

from tests.plugin_install import PLUGIN


def test__version__same_in_manifests_pyproject_and_lock() -> None:
    pyproject = tomllib.loads((PLUGIN / "pyproject.toml").read_text())
    lock = tomllib.loads((PLUGIN / "uv.lock").read_text())
    locked = [p["version"] for p in lock["package"] if p["name"] == "autofit"]

    assert locked == [pyproject["project"]["version"]], "run `uv lock`"
    for folder in (".claude-plugin", ".codex-plugin"):
        plugin = json.loads((PLUGIN / folder / "plugin.json").read_text())
        assert plugin["version"] == pyproject["project"]["version"], folder
