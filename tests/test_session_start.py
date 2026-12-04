"""The plugin's hooks: own installs, the saved token and the token check.

The session-start hook (`hooks/session_start.sh`) and the MCP server's launcher
(`hooks/mcp_server.sh`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

from autofit.prerequisites import MIN_UV
from tests.plugin_install import (
    ROOT,
    built_once,
    checkout,
    fake_uv,
    install_dir,
    installed,
    venv,
)


def _start(
    home: Path,
    data: Path,
    root: Path = ROOT,
    env_file: Path | None = None,
    uv: Path | None = None,
    shell_token: str = "",
    conversation: str | None = None,
    claude_pid: int | None = None,
) -> str:
    """Runs the hook, as Claude Code does: the session on stdin; its output.

    Empty output when all is well.
    """
    env = {
        "PATH": f"{uv}:{os.environ['PATH']}" if uv else os.environ["PATH"],
        "HOME": str(home),
        "CLAUDE_PLUGIN_ROOT": str(root),
        "CLAUDE_PLUGIN_DATA": str(data),
        **({"CLAUDE_ENV_FILE": str(env_file)} if env_file else {}),
        **({"CLAUDE_PID": str(claude_pid)} if claude_pid else {}),
    }
    if shell_token:
        env["TABPFN_TOKEN"] = shell_token
    hook_input = {"hook_event_name": "SessionStart", "source": "startup"}
    if conversation:
        hook_input["session_id"] = conversation
    # Run as `hooks.json` names it: the script itself, so it must be executable.
    run = subprocess.run(
        [str(root / "hooks" / "session_start.sh")],
        env=env,
        input=json.dumps(hook_input, indent=2).encode(),
        check=True,
        capture_output=True,
    )
    # Anything for the user goes in the JSON on stdout, never shell noise.
    assert run.stderr == b""
    return run.stdout.decode()


def _in_session(
    env_file: Path, command: str, path: str = "/usr/bin:/bin"
) -> subprocess.CompletedProcess[str]:
    """`command` as a shell command of the session that wrote `env_file`."""
    return subprocess.run(
        ["sh", "-c", f'. "{env_file}"; {command}'],
        env={"PATH": path},
        capture_output=True,
        text=True,
    )


def _autofit_on_path(env_file: Path) -> str:
    """What `autofit` runs in a shell command of the session that wrote `env_file`."""
    out = _in_session(env_file, "autofit status")
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test__session_start__two_checkouts_one_data_folder__each_session_its_own(
    tmp_path: Path,
) -> None:
    home, data = tmp_path / "home", tmp_path / "autofit-inline"
    first, second = checkout(tmp_path / "first"), checkout(tmp_path / "second")
    installed(first, data, said="first")
    installed(second, data, said="second")
    env_first, env_second = tmp_path / "first.env", tmp_path / "second.env"

    _start(home, data, root=first, env_file=env_first)
    _start(home, data, root=second, env_file=env_second)
    users_shell = subprocess.run(
        [str(home / ".autofit" / "bin" / "autofit"), "status"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert _autofit_on_path(env_first) == "first status"
    assert _autofit_on_path(env_second) == "second status"
    assert users_shell == "second status"  # the last session started
    assert (install_dir(first, data) / "bin" / "autofit-python").is_file()
    # Claude's `autofit doctor` names /af login.
    marked = _in_session(env_first, 'printf %s "$AUTOFIT_VIA_PLUGIN"').stdout
    assert marked == "1"


def test__session_start__a_checkout_removed__its_install_removed_too(
    tmp_path: Path,
) -> None:
    home, data = tmp_path / "home", tmp_path / "autofit-inline"
    kept, gone = checkout(tmp_path / "kept"), checkout(tmp_path / "gone")
    installed(kept, data)
    gone_install = installed(gone, data)
    (gone_install / "root").write_text(f"{gone}\n")
    shutil.rmtree(gone)

    _start(home, data, root=kept)

    assert not gone_install.exists()
    assert (venv(install_dir(kept, data)) / "bin" / "autofit").exists()


def test__session_start__gone_but_running_or_root_unreadable__install_kept(
    tmp_path: Path,
) -> None:
    home, data = tmp_path / "home", tmp_path / "autofit-inline"
    kept = checkout(tmp_path / "kept")
    installed(kept, data)
    running, gone = checkout(tmp_path / "running"), checkout(tmp_path / "gone")
    running_install = installed(running, data)
    (running_install / "root").write_text(f"{running}\n")
    shutil.rmtree(running)
    # Another session's setup between writing its folder's path and finishing.
    unread = installed(gone, data)
    (unread / "root").write_text("")
    # A fit still running from the install of a removed folder (`; :` keeps `sh`,
    # and the path in its arguments, instead of exec'ing `sleep`).
    fit = subprocess.Popen(
        ["sh", "-c", "sleep 30; :", str(venv(running_install) / "bin" / "python")]
    )
    try:
        _start(home, data, root=kept)
    finally:
        fit.kill()
        fit.wait()

    assert (venv(running_install) / "bin" / "autofit").exists()
    assert (venv(unread) / "bin" / "autofit").exists()


def test__session_start__source_changed__only_that_checkout_rebuilt(
    tmp_path: Path,
) -> None:
    home, data = tmp_path / "home", tmp_path / "autofit-inline"
    first, second = checkout(tmp_path / "first"), checkout(tmp_path / "second")
    stamp = venv(installed(first, data, said="first")) / "autofit-installed"
    installed(second, data, said="second")
    log = tmp_path / "uv.log"
    uv = fake_uv(tmp_path / "uvbin", log)
    an_hour_ago = time.time() - 3600
    os.utime(stamp, (an_hour_ago, an_hour_ago))
    (first / "src" / "edited.py").write_text("")
    env_first, env_second = tmp_path / "first.env", tmp_path / "second.env"

    _start(home, data, root=first, env_file=env_first, uv=uv)
    _start(home, data, root=second, env_file=env_second, uv=uv)

    assert built_once(log, install_dir(first, data))
    assert _autofit_on_path(env_first) == "rebuilt status"
    assert _autofit_on_path(env_second) == "second status"


def test__session_start__install_failed__shell_fails_not_another_checkout(
    tmp_path: Path,
) -> None:
    home, data = tmp_path / "home", tmp_path / "autofit-inline"
    first, second = checkout(tmp_path / "first"), checkout(tmp_path / "second")
    installed(first, data, said="first")
    _start(home, data, root=first)  # the user's shell now runs `first`'s
    env_second = tmp_path / "second.env"
    uv = fake_uv(tmp_path / "uvbin", tmp_path / "uv.log", fail=True)

    _start(home, data, root=second, env_file=env_second, uv=uv)
    users_path = f"{home / '.autofit' / 'bin'}:/usr/bin:/bin"
    as_text = _in_session(env_second, "autofit status", users_path)
    as_json = _in_session(env_second, "autofit status --json", users_path)
    python = _in_session(env_second, "autofit-python -c 1", users_path)

    # The install ran and failed: said so, with its log, and not worth waiting for.
    assert as_text.returncode == 1 and as_text.stdout == ""
    assert f"Installing Autofit for {second} failed" in as_text.stderr
    assert json.loads(as_json.stdout)["installing"] is False
    assert "setup.log" in json.loads(as_json.stdout)["error"]
    assert python.returncode == 1 and "failed" in python.stderr


@pytest.mark.parametrize(
    ("version", "refused"),
    # "": a version it cannot read, left to uv's own check.
    [("0.10.12", True), ("0.11.0", False), ("1.0.0", False), ("", False)],
)
def test__session_start__uv_older_than_the_minimum__no_install_the_fix(
    tmp_path: Path, version: str, refused: bool
) -> None:
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    log = tmp_path / "uv.log"
    uv = fake_uv(tmp_path / "uvbin", log, version=version)
    env_file = tmp_path / "session.env"

    said = _start(home, data, root=root, uv=uv, env_file=env_file)

    if refused:
        message = json.loads(said)["systemMessage"]
        assert "uv 0.10.12 cannot install Autofit" in message
        assert "uv self update" in message
        assert not log.exists()
        # The mod's doctor, after its setup ran this hook unseen, gets the fix too.
        doctor = _in_session(env_file, "autofit doctor --json")
        error = json.loads(doctor.stdout)
        assert "uv 0.10.12 cannot install Autofit" in error["error"]
        assert "uv self update" in error["error"] and error["installing"] is False
    else:
        assert said == ""
        assert built_once(log, install_dir(root, data))


def test__uv_minimum__the_hook_and_doctor_match_pyproject() -> None:
    required = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"][
        "required-version"
    ]
    hook = (ROOT / "hooks" / "session_start.sh").read_text()

    assert required == ">=" + ".".join(map(str, MIN_UV))
    assert f"\nmin_uv={required.removeprefix('>=')}\n" in hook


def test__mcp_server__two_checkouts_one_data_folder__each_its_own(
    tmp_path: Path,
) -> None:
    data = tmp_path / "autofit-inline"
    first, second = checkout(tmp_path / "first"), checkout(tmp_path / "second")
    installed(first, data, said="first")
    installed(second, data, said="second")

    def server(root: Path) -> str:
        script = root / "hooks" / "mcp_server.sh"
        out = subprocess.run(
            ["sh", str(script), str(root), str(data)],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()

    assert server(first) == "first mcp"
    assert server(second) == "second mcp"


def _dead_pid() -> int:
    """A process id that no process has now."""
    pid = 99999
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        except PermissionError:
            pass
        pid -= 1


def test__session_start__conversation_then_clear__the_current_one_kept(
    tmp_path: Path,
) -> None:
    # The MCP server keeps the conversation id it started with; /clear or a
    # resume runs this hook again with the conversation Claude Code is in now.
    home, data = tmp_path / "home", tmp_path / "data"
    installed(ROOT, data)
    gone = data / "conversations" / str(_dead_pid())
    gone.parent.mkdir(parents=True)
    gone.write_text("cccccccc-old\n")
    kept = data / "conversations" / str(os.getpid())

    _start(home, data, conversation="aaaaaaaa-start", claude_pid=os.getpid())
    at_start = kept.read_text()
    _start(home, data, conversation="bbbbbbbb-clear", claude_pid=os.getpid())
    after_clear = kept.read_text()

    assert at_start == "aaaaaaaa-start\n"
    assert after_clear == "bbbbbbbb-clear\n"
    assert not gone.exists()  # a Claude Code that is gone


def test__mcp_server__marked_as_the_plugins(tmp_path: Path) -> None:
    # Its check_setup then names /af login, not `autofit login` in a shell.
    data = tmp_path / "data"
    server = venv(installed(ROOT, data)) / "bin" / "autofit-mcp"
    server.write_text('#!/bin/sh\nprintf "%s" "$AUTOFIT_VIA_PLUGIN"\n')

    marked = subprocess.run(
        ["sh", str(ROOT / "hooks" / "mcp_server.sh"), str(ROOT), str(data)],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout

    assert marked == "1"


def test__mcp_server__told_where_its_claude_codes_conversation_is_kept(
    tmp_path: Path,
) -> None:
    # The server's parent is Claude Code: the launcher's own parent, whose id the
    # session-start hook names the file by (its $CLAUDE_PID).
    data = tmp_path / "data"
    server = venv(installed(ROOT, data)) / "bin" / "autofit-mcp"
    server.write_text('#!/bin/sh\nprintf "%s" "$AUTOFIT_CONVERSATION_FILE"\n')
    server.chmod(0o755)
    script = ROOT / "hooks" / "mcp_server.sh"

    told = subprocess.run(
        ["sh", str(script), str(ROOT), str(data)],
        env={"PATH": os.environ["PATH"], "CLAUDE_PID": "4242"},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout
    by_parent = subprocess.run(
        ["sh", "-c", f'sh "{script}" "{ROOT}" "{data}"; echo " $$"'],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.split()

    assert told == f"{data}/conversations/4242"
    assert by_parent[0] == f"{data}/conversations/{by_parent[1]}"


def test__session_start__no_claude_pid__no_conversation_kept(tmp_path: Path) -> None:
    home, data = tmp_path / "home", tmp_path / "data"
    installed(ROOT, data)

    _start(home, data, conversation="aaaaaaaa-start")

    assert not (data / "conversations").exists() or not any(
        (data / "conversations").iterdir()
    )


@pytest.mark.parametrize("shell", ["", "tok-1"])
def test__session_start__a_token_or_none__says_nothing_of_it(
    tmp_path: Path, shell: str
) -> None:
    # No token is not the hook's to name: the mod's line under the prompt asks to
    # sign in (/af login), and Claude signs the user in on first use.
    home, data = tmp_path / "home", tmp_path / "data"
    installed(ROOT, data)

    assert "token" not in _start(home, data, shell_token=shell).lower()


def test__mcp_server__the_users_tabpfn_token_and_nothing_else(tmp_path: Path) -> None:
    # No plugin setting: the server gets the environment Claude Code started in.
    mcp = json.loads((ROOT / ".mcp.json").read_text())["mcpServers"]["autofit"]
    assert "env" not in mcp
    assert "userConfig" not in json.loads(
        (ROOT / ".claude-plugin" / "plugin.json").read_text()
    )
    data = tmp_path / "data"
    server = venv(installed(ROOT, data)) / "bin" / "autofit-mcp"
    server.write_text('#!/bin/sh\nprintf "%s" "$TABPFN_TOKEN"\n')
    server.chmod(0o755)

    run = subprocess.run(
        ["sh", str(ROOT / "hooks" / "mcp_server.sh"), str(ROOT), str(data)],
        env={"PATH": os.environ["PATH"], "TABPFN_TOKEN": "from-shell"},
        check=True,
        capture_output=True,
        timeout=60,
    )

    assert run.stdout.decode() == "from-shell"


def _setup(
    home: Path, data: Path, root: Path, uv: Path, *args: str
) -> dict[str, object]:
    """Runs `hooks/setup.sh` as the mod does; what it printed."""
    run = subprocess.run(
        ["sh", str(root / "hooks" / "setup.sh"), *args],
        env={
            "PATH": f"{uv}:{os.environ['PATH']}",
            "HOME": str(home),
            "CLAUDE_PLUGIN_ROOT": str(root),
            "CLAUDE_PLUGIN_DATA": str(data),
        },
        check=True,
        capture_output=True,
        timeout=60,
    )
    assert run.stderr == b""
    return json.loads(run.stdout)


def test__setup__loaded_without_an_install__installs_ready(
    tmp_path: Path,
) -> None:
    # Right after `/plugin install` and `/reload-plugins`: no session started, so
    # no session-start hook ran; the mod runs the setup itself.
    home, data = tmp_path / "home", tmp_path / "autofit-priorlabs"
    root = checkout(tmp_path / "plugin")
    log = tmp_path / "uv.log"
    uv = fake_uv(tmp_path / "uvbin", log)

    before = _setup(home, data, root, uv, "--check")
    looked_only = not log.exists()
    after = _setup(home, data, root, uv)
    again = _setup(home, data, root, uv, "--check")

    assert before == {"ready": False} and looked_only
    assert after == {"ready": True} and again == {"ready": True}
    assert built_once(log, install_dir(root, data))
    assert (home / ".autofit" / "bin" / "autofit").exists()


def test__setup__install_failed__not_ready(tmp_path: Path) -> None:
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    uv = fake_uv(tmp_path / "uvbin", tmp_path / "uv.log", fail=True)

    assert _setup(home, data, root, uv) == {"ready": False}
    assert (install_dir(root, data) / "setup.log").exists()


def test__session_start__two_setups_at_once__one_install(tmp_path: Path) -> None:
    # At a launch the session-start hook and the mod's setup can start together:
    # one installs, the other waits for it and finds the install current.
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    log = tmp_path / "uv.log"
    uv = fake_uv(tmp_path / "uvbin", log, seconds=1)
    env = {
        "PATH": f"{uv}:{os.environ['PATH']}",
        "HOME": str(home),
        "CLAUDE_PLUGIN_ROOT": str(root),
        "CLAUDE_PLUGIN_DATA": str(data),
    }

    runs = [
        subprocess.Popen(
            ["sh", str(root / "hooks" / script)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for script in ("session_start.sh", "setup.sh")
    ]
    outputs = [run.communicate(timeout=60) for run in runs]

    assert [run.returncode for run in runs] == [0, 0]
    assert all(err == b"" for _, err in outputs)
    assert json.loads(outputs[1][0]) == {"ready": True}
    assert built_once(log, install_dir(root, data))
    assert not (install_dir(root, data) / "installing").exists()


def test__setup__a_marker_left_behind__installs_and_leaves_none(tmp_path: Path) -> None:
    # A setup that died mid-install leaves `installing` behind; one older than 5
    # minutes is taken over, the install made, and the marker gone after.
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    log = tmp_path / "uv.log"
    uv = fake_uv(tmp_path / "uvbin", log)
    marker = install_dir(root, data) / "installing"
    marker.mkdir(parents=True)
    ten_minutes_ago = time.time() - 600
    os.utime(marker, (ten_minutes_ago, ten_minutes_ago))

    assert _setup(home, data, root, uv) == {"ready": True}
    assert built_once(log, install_dir(root, data))
    assert not marker.exists()


def test__setup__its_setup_killed_mid_install__taken_over_at_once(
    tmp_path: Path,
) -> None:
    # Claude Code quit or killed mid-install: a fresh marker whose setup is gone.
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    log = tmp_path / "uv.log"
    uv = fake_uv(tmp_path / "uvbin", log)
    marker = install_dir(root, data) / "installing"
    marker.mkdir(parents=True)
    (marker / "pid").write_text(f"{_dead_pid()}\n")

    started = time.monotonic()
    assert _setup(home, data, root, uv) == {"ready": True}

    assert time.monotonic() - started < 10
    assert built_once(log, install_dir(root, data))
    assert not marker.exists()


def test__setup__its_setup_still_running__not_ready(tmp_path: Path) -> None:
    home, data = tmp_path / "home", tmp_path / "data"
    marker = installed(ROOT, data) / "installing"
    marker.mkdir()
    with subprocess.Popen(["sleep", "60"]) as setup:
        (marker / "pid").write_text(f"{setup.pid}\n")
        try:
            running = _setup(home, data, ROOT, tmp_path / "no-uv", "--check")
        finally:
            setup.kill()
    gone = _setup(home, data, ROOT, tmp_path / "no-uv", "--check")

    assert running == {"ready": False}
    assert gone == {"ready": True}


@pytest.mark.parametrize("owners", ["setup gone, its sync running", "another user's"])
def test__setup__a_marker_still_owned__not_ready(tmp_path: Path, owners: str) -> None:
    home, data = tmp_path / "home", tmp_path / "data"
    marker = installed(ROOT, data) / "installing"
    marker.mkdir()
    with subprocess.Popen(["sleep", "60"]) as sync:
        # pid 1 is root's: `kill -0` on it fails as it would on a dead one.
        pids = [_dead_pid(), sync.pid] if owners.startswith("setup") else [1]
        (marker / "pid").write_text("".join(f"{pid}\n" for pid in pids))
        try:
            assert _setup(home, data, ROOT, tmp_path / "no-uv", "--check") == {
                "ready": False
            }
        finally:
            sync.kill()


def test__session_start__the_syncs_pid_in_the_marker(tmp_path: Path) -> None:
    # Claude Code can quit while `uv sync` goes on: the marker names the sync too.
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    seen = tmp_path / "seen"
    marker_pids = install_dir(root, data) / "installing" / "pid"
    uv = tmp_path / "uvbin"
    uv.mkdir()
    (uv / "uv").write_text(
        f'#!/bin/sh\nsleep 1\necho $$ >"{seen}"\n'
        f'cat "{marker_pids}" >>"{seen}"\nexit 1\n'
    )
    (uv / "uv").chmod(0o755)

    _start(home, data, root=root, uv=uv)

    sync, setup, *rest = seen.read_text().split()
    assert rest == [sync] and setup != sync


def _age(path: Path, seconds: float) -> None:
    then = time.time() - seconds
    os.utime(path, (then, then))


def test__session_start__rebuilt__into_a_new_venv_the_old_one_left_alone(
    tmp_path: Path,
) -> None:
    # An update that keeps the plugin's folder (same version), or an edited
    # checkout: a server still running from the old venv must not lose its files.
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    install = installed(root, data, said="old")
    old = venv(install)
    before = {path: path.read_text() for path in old.rglob("*") if path.is_file()}
    _age(old / "autofit-installed", 3600)
    _age(old, 3600)  # old enough to remove: only the swap just made keeps it
    (root / "src" / "edited.py").write_text("")
    log = tmp_path / "uv.log"
    env_file = tmp_path / "session.env"
    uv = fake_uv(tmp_path / "uvbin", log)

    _start(home, data, root=root, uv=uv, env_file=env_file)
    # Another session, which installs nothing, right after.
    _start(home, data, root=root, uv=uv)

    assert built_once(log, install) and venv(install) != old
    assert {
        path: path.read_text() for path in old.rglob("*") if path.is_file()
    } == before
    assert _autofit_on_path(env_file) == "rebuilt status"

    # Once `current` changed more than 5 minutes ago, it goes.
    _age(install / "current", 600)
    _start(home, data, root=root, uv=uv)

    assert not old.exists() and venv(install).exists()


def test__session_start__old_venvs__removed_once_unused_and_old(tmp_path: Path) -> None:
    home, data = tmp_path / "home", tmp_path / "data"
    install = installed(ROOT, data)
    in_use = venv(install)
    # `venv`: the layout before environments were swapped in.
    legacy, running, recent = (
        install / name for name in ("venv", "venv-1-1", "venv-2-2")
    )
    for folder in (legacy, running):
        (folder / "bin").mkdir(parents=True)
        _age(folder, 3600)
    (recent / "bin").mkdir(parents=True)  # another setup may be building it
    (install / "installed").write_text("")  # its stamp
    _age(in_use, 3600)
    fit = subprocess.Popen(["sh", "-c", "sleep 30; :", str(running / "bin" / "python")])
    try:
        _start(home, data, uv=tmp_path / "no-uv")
    finally:
        fit.kill()
        fit.wait()

    assert not legacy.exists() and not (install / "installed").exists()
    assert running.exists() and recent.exists() and in_use.exists()


def test__session_start__files_missing_after_the_sync__old_venv_kept_said_so(
    tmp_path: Path,
) -> None:
    # uv trusts a package's metadata: a sync can succeed with files missing.
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    install = installed(root, data, said="old")
    old = venv(install)
    _age(old / "autofit-installed", 3600)
    (root / "src" / "edited.py").write_text("")
    uv = fake_uv(tmp_path / "uvbin", tmp_path / "uv.log", files_missing=True)

    said = _start(home, data, root=root, uv=uv)

    assert "Autofit installed with files missing" in json.loads(said)["systemMessage"]
    assert "pydantic_core" in (install / "setup.log").read_text()
    assert venv(install) == old
    assert [path.name for path in install.glob("venv-*")] == [old.name]


def test__session_start__no_install_yet__commands_fail_at_once(tmp_path: Path) -> None:
    # Before the first install `current` is missing: the wrapper must not run
    # itself (`$install//bin/autofit` is the wrapper's own path).
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    env_file = tmp_path / "session.env"
    _start(home, data, root=root, uv=tmp_path / "no-uv", env_file=env_file)

    started = time.monotonic()
    out = _in_session(env_file, "autofit status --json")

    assert time.monotonic() - started < 5
    assert out.returncode == 1 and "error" in json.loads(out.stdout)


def test__session_start__install_from_before_swaps__kept_until_a_new_one_works(
    tmp_path: Path,
) -> None:
    # The layout before: `venv` and its stamp `installed`, no `current`. It stays
    # in use, and is not removed when the first new install fails.
    home, data = tmp_path / "home", tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    install = install_dir(root, data)
    legacy = install / "venv"
    for name in ("autofit", "autofit-mcp"):
        program = legacy / "bin" / name
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text('#!/bin/sh\necho legacy "$@"\n')
        program.chmod(0o755)
    lock = subprocess.run(
        ["cksum"], stdin=(root / "uv.lock").open(), capture_output=True, text=True
    ).stdout
    (install / "installed").write_text(lock)
    log = tmp_path / "uv.log"
    env_file = tmp_path / "session.env"

    _start(
        home, data, root=root, uv=fake_uv(tmp_path / "uvbin", log), env_file=env_file
    )

    assert not log.exists()  # current: nothing to install
    assert _autofit_on_path(env_file) == "legacy status"
    assert not (install / "installed").exists()

    _age(legacy, 3600)
    _age(legacy / "autofit-installed", 3600)
    (root / "src" / "edited.py").write_text("")
    failing = fake_uv(tmp_path / "failing", log, fail=True)
    said = _start(home, data, root=root, uv=failing, env_file=env_file)

    assert "The install before stays in use" in json.loads(said)["systemMessage"]
    assert legacy.exists() and _autofit_on_path(env_file) == "legacy status"
    assert _setup(home, data, root, failing) == {"ready": True}
    assert _setup(home, data, root, failing, "--check") == {"ready": False}


def test__session_start__a_setup_installing__no_venv_removed(tmp_path: Path) -> None:
    home, data = tmp_path / "home", tmp_path / "data"
    install = installed(ROOT, data)
    unused = install / "venv-1-1"
    (unused / "bin").mkdir(parents=True)
    _age(unused, 3600)
    marker = install / "installing"
    marker.mkdir()
    with subprocess.Popen(["sleep", "60"]) as setup:
        (marker / "pid").write_text(f"{setup.pid}\n")
        try:
            _start(home, data, uv=tmp_path / "no-uv")
        finally:
            setup.kill()

    assert unused.exists()


def test__session_start__the_completeness_check__passes_whole_fails_with_a_file_gone(
    tmp_path: Path,
) -> None:
    # The check the hook runs in a new venv, run here in this one, then with a
    # package whose RECORD lists a file that is not there.
    hook = (ROOT / "hooks" / "session_start.sh").read_text()
    check = hook.split("\ncomplete='", 1)[1].split("'\n", 1)[0]
    whole = subprocess.run(
        [sys.executable, "-I", "-c", check], capture_output=True, text=True
    )
    assert whole.returncode == 0, whole.stderr

    site = tmp_path / "site"
    info = site / "broken-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: broken\nVersion: 1.0\n"
    )
    (info / "RECORD").write_text(
        "broken/__init__.py,,\nbroken-1.0.dist-info/METADATA,,\n"
    )
    gone = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(site)!r})\n{check}",
        ],
        capture_output=True,
        text=True,
    )
    assert gone.returncode == 1
    assert "missing files" in gone.stderr and "broken/__init__.py" in gone.stderr
