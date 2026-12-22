"""The Codex side of the plugin: its manifests and the MCP server's launcher.

Codex and Claude Code install the same folder (`plugins/autofit`), each with its own
manifest.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from tests.plugin_install import PLUGIN, ROOT, checkout, fake_uv


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


MANIFEST = _json(PLUGIN / ".codex-plugin" / "plugin.json")
CLAUDE_MANIFEST = _json(PLUGIN / ".claude-plugin" / "plugin.json")
SERVERS = _json(PLUGIN / "codex.mcp.json")["mcpServers"]


def test__codex_manifest__says_what_the_claude_code_one_says() -> None:
    for key in (
        "name",
        "version",
        "description",
        "author",
        "homepage",
        "repository",
        "license",
        "keywords",
    ):
        assert MANIFEST[key] == CLAUDE_MANIFEST[key], key
    shown = MANIFEST["interface"]
    assert shown["displayName"] == CLAUDE_MANIFEST["displayName"]
    assert shown["privacyPolicyURL"] == CLAUDE_MANIFEST["privacyPolicyUrl"]
    assert shown["termsOfServiceURL"] == CLAUDE_MANIFEST["termsOfServiceUrl"]


def test__codex_manifest__its_paths_exist_in_the_plugin_folder() -> None:
    shown = MANIFEST["interface"]
    for path in (
        MANIFEST["skills"],
        MANIFEST["mcpServers"],
        shown["logo"],
        shown["composerIcon"],
    ):
        assert path.startswith("./")
        assert (PLUGIN / path).exists(), path


def test__codex_manifest__loads_none_of_claude_codes_hooks() -> None:
    # Without the key, Codex would find hooks/hooks.json, which is Claude Code's.
    assert (PLUGIN / "hooks" / "hooks.json").is_file()
    assert MANIFEST["hooks"] == {}


def test__codex_marketplace__same_name_and_folder_as_claude_codes() -> None:
    ours = _json(ROOT / ".agents" / "plugins" / "marketplace.json")
    claude = _json(ROOT / ".claude-plugin" / "marketplace.json")

    (entry,) = ours["plugins"]
    assert ours["name"] == claude["name"]
    assert entry["name"] == MANIFEST["name"]
    assert (ROOT / entry["source"]["path"]).resolve() == PLUGIN.resolve()


def test__codex_mcp_file__starts_the_launcher_and_the_same_docs_server() -> None:
    claude = _json(PLUGIN / ".mcp.json")["mcpServers"]
    server = SERVERS["autofit"]

    assert set(SERVERS) == set(claude)
    assert SERVERS["tabpfn-docs"]["url"] == claude["tabpfn-docs"]["url"]
    # Codex expands no variables here: the paths are relative to the plugin folder.
    assert "$" not in json.dumps(SERVERS)
    assert server["cwd"] == "."
    (script,) = server["args"]
    assert (PLUGIN / script).is_file()
    # A first start installs Autofit; the longest wait_for_session is 10 minutes.
    assert server["startup_timeout_sec"] >= 180
    assert server["tool_timeout_sec"] > 600


def test__codex_mcp_file__hands_on_every_variable_autofit_reads() -> None:
    # Codex starts the server with a few variables only, so one that is not named
    # here is silently ignored.
    ours = {"AUTOFIT_PLUGIN_HOST"}  # the launcher sets it
    documented = set(
        re.findall(
            r"\b(?:AUTOFIT|TABPFN)_[A-Z_0-9]+\b", (PLUGIN / "README.md").read_text()
        )
    )

    assert documented - ours <= set(SERVERS["autofit"]["env_vars"])


def _launch(
    root: Path, home: Path, uv: Path | None = None, **variables: str
) -> subprocess.CompletedProcess[str]:
    """Starts the server as Codex does: in the plugin folder, few variables set."""
    return subprocess.run(
        ["sh", "./hooks/codex_mcp_server.sh"],
        cwd=root,
        env={
            "HOME": str(home),
            "PATH": f"{uv}:/usr/bin:/bin" if uv else "/usr/bin:/bin",
            **variables,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / "home").mkdir()
    return tmp_path / "home"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = checkout(tmp_path / "plugin").resolve()
    (folder / "src" / "a.py").write_text("one\n")
    return folder


def _uv(folder: Path, log: Path) -> Path:
    """A fake uv; its install's MCP server prints its host program and folder."""
    uv = fake_uv(folder, log)
    (uv / "built" / "autofit-mcp").write_text(
        "#!/bin/sh\necho $AUTOFIT_PLUGIN_HOST; pwd\n"
    )
    (uv / "built" / "autofit-mcp").chmod(0o755)
    script = (uv / "uv").read_text()
    (uv / "uv").write_text(
        script + f'cp "{uv}/built/autofit-mcp" "$UV_PROJECT_ENVIRONMENT/bin/"\n'
    )
    return uv


def test__launcher__first_start__installs_then_starts_the_server(
    tmp_path: Path, home: Path, root: Path
) -> None:
    log = tmp_path / "uv.log"
    uv = _uv(tmp_path / "uv", log)

    first = _launch(root, home, uv)
    shutil.copytree(root, tmp_path / "copy")  # Codex copies the same plugin anew
    shutil.rmtree(root)
    shutil.copytree(tmp_path / "copy", root)
    second = _launch(root, home, uv)

    # Standard output is the MCP connection: the server's lines and no others. It
    # does not run in the plugin's folder, which an update removes.
    data = (home / ".autofit" / "codex").resolve()
    for run in (first, second):
        assert (run.returncode, run.stdout) == (0, f"codex\n{data}\n"), run.stderr
    assert len(log.read_text().splitlines()) == 1  # installed once
    assert stat.S_IMODE((home / ".autofit").stat().st_mode) == 0o700


def test__launcher__plugin_changed_in_place__a_new_install_the_running_one_kept(
    tmp_path: Path, home: Path, root: Path
) -> None:
    log = tmp_path / "uv.log"
    uv = _uv(tmp_path / "uv", log)
    _launch(root, home, uv)
    old = Path(log.read_text().strip())
    running = subprocess.Popen(["sh", "-c", "sleep 60; :", f"{old}/bin/python"])

    try:
        (root / "src" / "a.py").write_text("two\n")
        assert _launch(root, home, uv).returncode == 0
        new = Path(log.read_text().splitlines()[-1])
        assert new != old and (old / "bin" / "autofit").exists()
    finally:
        running.kill()
        running.wait()
    _launch(root, home, uv)  # and nothing runs from it any more

    assert not old.exists() and (new / "bin" / "autofit").exists()


@pytest.mark.parametrize("value", ["config.json", "./config.json"])
def test__launcher__a_relative_settings_path__refused(
    home: Path, root: Path, value: str
) -> None:
    run = _launch(root, home, AUTOFIT_CONFIG_FILE=value)

    assert run.returncode == 1 and run.stdout == ""
    assert (
        f"AUTOFIT_CONFIG_FILE must be an absolute path in Codex, not {value}"
        in run.stderr
    )


def test__launcher__install_fails__why_on_stderr_and_nothing_on_stdout(
    tmp_path: Path, home: Path, root: Path
) -> None:
    uv = fake_uv(tmp_path / "uv", tmp_path / "uv.log", fail=True)

    run = _launch(root, home, uv)

    assert run.returncode == 1 and run.stdout == ""
    assert "installing Autofit failed" in run.stderr and "setup.log" in run.stderr


@pytest.mark.skipif(
    any(os.path.exists(f"{d}/uv") for d in ("/opt/homebrew/bin", "/usr/local/bin")),
    reason="the launcher finds the uv installed there",
)
def test__launcher__no_uv__says_so(home: Path, root: Path) -> None:
    run = _launch(root, home)

    assert run.returncode == 1 and run.stdout == ""
    assert "uv is not installed" in run.stderr and "restart Codex" in run.stderr
