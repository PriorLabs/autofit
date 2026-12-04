"""Plugin folders and their installs as `hooks/install.sh` lays them out."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPTS = ("install.sh", "autofit.sh", "session_start.sh", "mcp_server.sh", "setup.sh")


def checkout(folder: Path) -> Path:
    """A plugin folder with the plugin's scripts and lock: a checkout of its own."""
    (folder / "hooks").mkdir(parents=True)
    for name in SCRIPTS:
        shutil.copy2(ROOT / "hooks" / name, folder / "hooks" / name)
    shutil.copy2(ROOT / "uv.lock", folder / "uv.lock")
    (folder / "src").mkdir()
    return folder


def _cksum(text: str) -> str:
    out = subprocess.run(["cksum"], input=text, capture_output=True, text=True)
    return out.stdout.strip()


def install_dir(root: Path, data: Path) -> Path:
    """Where `root`'s install lives in the plugin data folder `data`."""
    return data / "installs" / _cksum(str(root)).split()[0]


def _program(path: Path, said: str) -> None:
    """An executable at `path` that prints `said` and its arguments."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\necho {said} "$@"\n')
    path.chmod(0o755)


def venv(install: Path) -> Path:
    """The Python environment `install` uses now: the one `current` names."""
    return install / (install / "current").read_text().strip()


def installed(root: Path, data: Path, said: str = "autofit") -> Path:
    """A current install of `root`, so the setup skips `uv sync`.

    Its `autofit` prints `said` and its arguments; its `autofit-mcp`, `said mcp`.
    """
    install = install_dir(root, data)
    env = install / "venv-0-0"
    _program(env / "bin" / "autofit", said)
    _program(env / "bin" / "autofit-mcp", f"{said} mcp")
    lock = _cksum((root / "uv.lock").read_text())
    (env / "autofit-installed").write_text(lock + "\n")
    (install / "current").write_text(f"{env.name}\n")
    return install


def built_once(log: Path, install: Path) -> bool:
    """Whether the fake `uv` synced once, into the environment `install` uses now."""
    synced = log.read_text().split()
    return len(synced) == 1 and synced[0] == str(venv(install))


def fake_uv(
    folder: Path,
    log: Path,
    said: str = "rebuilt",
    fail: bool = False,
    seconds: float = 0,
    version: str = "0.13.5",
    files_missing: bool = False,
) -> Path:
    """A `uv` in `folder` that logs the venv it syncs into.

    It then copies in an `autofit` that prints `said`, or fails, with `fail`; it
    takes `seconds` first. `uv --version` says `version`. The venv's `python`
    passes the setup's check, or fails it with `files_missing`, as a venv whose
    packages lost their files does.
    """
    _program(folder / "built" / "autofit", said)
    python = folder / "built" / "python"
    missing = 'echo "missing files: pydantic_core/__init__.py" >&2\nexit 1\n'
    python.write_text("#!/bin/sh\n" + (missing if files_missing else ""))
    python.chmod(0o755)
    _program(folder / "uv", "")
    (folder / "uv").write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = --version ]; then echo "uv {version} (fake)"; exit 0; fi\n'
        f'echo "$UV_PROJECT_ENVIRONMENT" >>"{log}"\n'
        + (f"sleep {seconds}\n" if seconds else "")
        + ("exit 1\n" if fail else "")
        + 'mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"\n'
        + f'cp "{folder}/built/autofit" "{python}" "$UV_PROJECT_ENVIRONMENT/bin/"\n'
    )
    return folder
