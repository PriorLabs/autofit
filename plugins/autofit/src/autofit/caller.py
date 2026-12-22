"""Where Autofit is called from: Claude Code, Codex or a shell, and in which folder.

The plugin's scripts name the program the user talks to in `HOST_VARIABLE`
(`hooks/mcp_server.sh`); without it, Autofit runs from a shell or as a package.
The program decides how messages say to sign in or restart, and which agent writes
the experiments by default (`settings.agent_choice`).

Claude Code starts the MCP server in the user's project and names the folder in
`$CLAUDE_PROJECT_DIR`. Codex starts a plugin's server in the plugin's own folder
and may share one server between conversations, so there each tool call carries its
folder (`call_from`).

Standard library only, as `autofit.prerequisites` is.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

HOST_VARIABLE = "AUTOFIT_PLUGIN_HOST"

# The MCP capability a server declares to get the conversation's folder with every
# tool call of Codex, and the key it comes under in the call's `_meta`.
CODEX_FOLDER_META = "codex/sandbox-state-meta"


@dataclass(frozen=True)
class PluginHost:
    """A program the Autofit plugin runs in.

    `agent` is the name of the agent it starts sessions on (`autofit.agents`).
    `sign_in` and `sign_in_again` say how the user signs in to TabPFN there, to
    follow "Sign in" and "To sign in again:". `command` is Autofit in the user's own
    terminal. `starts_in_project`: the MCP server starts in the user's folder; else
    only a call says which that is. `claude_conversation`: the conversation the user
    has is Claude Code's, which `autofit.session.feedback` can pack.
    """

    name: str
    program: str
    agent: str
    sign_in: str
    sign_in_again: str
    command: str
    starts_in_project: bool
    claude_conversation: bool


CLAUDE_CODE = PluginHost(
    name="claude",
    program="Claude Code",
    agent="claude",
    sign_in="with /af login, or ask Claude to sign you in",
    sign_in_again="/af login --force",
    command="autofit",
    starts_in_project=True,
    claude_conversation=True,
)
CODEX = PluginHost(
    name="codex",
    program="Codex",
    agent="codex",
    sign_in="by asking Codex to sign you in",
    sign_in_again="ask Codex to sign you in again",
    # Not on their PATH; the setup links it there (hooks/session_start.sh).
    command="~/.autofit/bin/autofit",
    starts_in_project=False,
    claude_conversation=False,
)
_HOSTS = {host.name: host for host in (CLAUDE_CODE, CODEX)}

_folder: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "caller_folder", default=None
)


def plugin_host() -> PluginHost | None:
    """The program whose plugin started this process; None from a shell.

    Raises:
        ValueError: If the variable names no program here: taking it for a shell
            would read paths and conversations from the wrong place.
    """
    name = os.environ.get(HOST_VARIABLE)
    if not name:
        return None
    if name not in _HOSTS:
        raise ValueError(f"{HOST_VARIABLE} is one of {', '.join(_HOSTS)}, not {name!r}")
    return _HOSTS[name]


@contextlib.contextmanager
def call_from(params: Mapping | None) -> Iterator[None]:
    """Take the caller's folder from an MCP request's `params` for the `with` block.

    Worker threads started with a copy of the context see it too.
    """
    token = _folder.set(_codex_folder(params))
    try:
        yield
    finally:
        _folder.reset(token)


def _codex_folder(params: Mapping | None) -> Path | None:
    """The folder Codex names in a request (a `file://` URL), or None."""
    match params:
        case {"_meta": {"codex/sandbox-state-meta": {"sandboxCwd": str(url)}}}:
            parts = urlsplit(url)
            if parts.scheme == "file" and parts.path.startswith("/"):
                return Path(unquote(parts.path))
    return None


def project_dir() -> Path | None:
    """The folder the user works in; None when a Codex call does not name it."""
    if (folder := _folder.get()) is not None:
        return folder
    if not _own_folder_counts():
        return None
    if named := os.environ.get("CLAUDE_PROJECT_DIR"):
        return Path(named).expanduser()
    return Path.cwd()


def _own_folder_counts() -> bool:
    """Whether this process's folder and variables say where the user works."""
    host = plugin_host()
    return host is None or host.starts_in_project


def resolve(path: str | Path) -> Path:
    """`path` as an absolute one, a relative one read from the caller's folder.

    Raises:
        ValueError: If it is relative and the caller's folder is not known.
    """
    path = Path(path).expanduser()
    if not path.is_absolute():
        # From a shell or Claude Code, the process's own folder, as ever.
        base = _folder.get()
        if base is None and not _own_folder_counts():
            raise ValueError(f"give the absolute path of {path}")
        path = (base or Path.cwd()) / path
    return path.resolve()
