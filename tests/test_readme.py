"""The README's setup prompt installs this plugin and checks the versions it needs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from autofit.prerequisites import MIN_CLAUDE_CODE, MIN_UV

ROOT = Path(__file__).parents[1]


def _setup_prompt() -> str:
    readme = (ROOT / "README.md").read_text()
    section = readme.split("### Install with a prompt", 1)[1]
    return re.search(r"```text\n(.+?)\n```", section, re.S)[1]


def test__readme__installs_and_updates_plugin_from_its_marketplace() -> None:
    marketplace = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    repo = plugin["repository"].removeprefix("https://github.com/")
    plugin_id = f"{plugin['name']}@{marketplace['name']}"
    readme = (ROOT / "README.md").read_text()
    prompt = _setup_prompt()

    assert f"`claude plugin marketplace add {repo}`" in prompt
    assert f"`claude plugin install {plugin_id}`" in prompt
    assert "\n" not in prompt  # one line, so it pastes as one message
    assert f"/plugin marketplace add {repo}\n/plugin install {plugin_id}\n" in readme
    update = f"claude plugin marketplace update {marketplace['name']}"
    assert f"{update} && claude plugin update {plugin_id}\n" in readme


def test__setup_prompt__minimum_versions__match_prerequisites() -> None:
    prompt = _setup_prompt()
    claude_code = ".".join(map(str, MIN_CLAUDE_CODE))
    uv = ".".join(map(str, MIN_UV))

    assert f"uv is {uv} or newer" in prompt
    assert f"Claude Code is {claude_code} or newer" in prompt
