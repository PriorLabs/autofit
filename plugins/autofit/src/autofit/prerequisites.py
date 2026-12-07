"""What Autofit needs to run: a TabPFN token, Claude Code, and uv to install it.

Standard library only: `autofit doctor` reads these on every Claude Code session
start and on `/af doctor`, without paying for pandas, scikit-learn and the TabPFN
client that `autofit.core` loads.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

# Where to get a token, for the messages that ask for one.
TOKEN_URL = "https://platform.priorlabs.ai/account/api-keys"

# The TabPFN API, unless `TABPFN_CLIENT_API_URL` points the TabPFN client elsewhere.
API_URL = "https://api.priorlabs.ai"

# A token is one word of visible ASCII. Anything else, such as a pasted sentence or
# a line break, cannot go into the HTTP header that carries it.
_TOKEN_SHAPE = re.compile(r"[!-~]+")

# A token from `autofit login` lasts 30 days, and the API can sign it out sooner.
# A process that gets a 401 reads the token again (`core.models`), so a new sign-in
# reaches the processes that run. `TABPFN_TOKEN` is read from the environment a
# process started with: a new one takes a restart.
TOKEN_NOT_VALID = (
    "the TabPFN API token is not valid: sign in again with `autofit login` (in "
    "Claude Code: /af login); if TABPFN_TOKEN is set, it comes first: replace it "
    f"with a valid API key from {TOKEN_URL}, or unset it"
)
NO_TOKEN = (
    "no TabPFN API token: Autofit fits TabPFN through the API and needs a token. "
    "Sign in with `autofit login` (in Claude Code: /af login), or export "
    f"TABPFN_TOKEN=<an API key from {TOKEN_URL}>"
)

# The oldest Claude Code Autofit is tested with (README): older ones may lack
# auto mode, which spares the user a prompt per install step, and the sidebar.
MIN_CLAUDE_CODE = (2, 1, 328)

# The oldest uv that installs Autofit: pyproject.toml's `required-version`, which
# hooks/session_start.sh checks too.
MIN_UV = (0, 11)


# The token `autofit login` saved, readable by the user alone.
# `AUTOFIT_LOGIN_TOKEN_FILE` moves it (the tests point it at nothing).
LOGIN_TOKEN_FILE = "~/.autofit/login_token"


def private_dir(path: Path) -> Path:
    """`path` as a folder only the user can open, made private if it exists.

    For Autofit's own folders only: a folder the user named keeps its mode.
    """
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def tabpfn_token() -> str | None:
    """The TabPFN API token: `TABPFN_TOKEN`, else the one `autofit login` saved."""
    return token_source()[0]


def token_source() -> tuple[str | None, str | None]:
    """The token `tabpfn_token` returns, and where it came from.

    The source is "variable" (`TABPFN_TOKEN`, an API key the user set), "login"
    (`LOGIN_TOKEN_FILE`), or None with no token.
    """
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if token:
        return token, "variable"
    try:
        saved = login_token_file().read_text().strip()
    except OSError:
        saved = ""
    return (saved, "login") if saved else (None, None)


def token_fix(plugin: bool, source: str | None) -> str:
    """How to fix the TabPFN token, by where it runs and where the token came from.

    `source` is `token_source`'s; None when there is no token. In Claude Code
    (`plugin`) the user signs in with `/af login`, or Claude starts it. A process
    reads the token again after a 401, so a new sign-in needs no restart;
    `TABPFN_TOKEN` comes first and is read at start, so changing it does.
    """
    if source == "variable":
        if plugin:
            return (
                "TABPFN_TOKEN, set in the shell Claude Code started from, is refused: "
                f"set a valid API key from {TOKEN_URL} there, or unset it and sign in "
                "with /af login; then restart Claude Code."
            )
        return (
            f"TABPFN_TOKEN is refused: export a valid API key from {TOKEN_URL}, or "
            "unset it and run `autofit login`."
        )
    again = "expired or was signed out: sign in again" if source == "login" else ""
    if plugin:
        if again:
            return (
                f"The TabPFN sign-in {again} with /af login, or ask Claude to sign "
                "you in; no restart needed."
            )
        return (
            "Sign in to TabPFN with /af login, or ask Claude to sign you in; it opens "
            "the browser and needs no restart. With an API key from "
            f"{TOKEN_URL}, set TABPFN_TOKEN in the shell you start Claude Code from "
            "instead."
        )
    lead = f"The TabPFN sign-in {again}: run" if again else "Run"
    return (
        f"{lead} `autofit login`, or export TABPFN_TOKEN=<an API key from {TOKEN_URL}>."
    )


def api_url() -> str:
    """The TabPFN API: `TABPFN_CLIENT_API_URL`, as the TabPFN client reads it."""
    return (os.environ.get("TABPFN_CLIENT_API_URL") or API_URL).rstrip("/")


def login_token_file() -> Path:
    """The login's token file: `AUTOFIT_LOGIN_TOKEN_FILE`, else `LOGIN_TOKEN_FILE`."""
    return Path(
        os.environ.get("AUTOFIT_LOGIN_TOKEN_FILE") or LOGIN_TOKEN_FILE
    ).expanduser()


def token_well_formed(token: str) -> bool:
    """Whether `token` has the characters a TabPFN API token can have."""
    return _TOKEN_SHAPE.fullmatch(token) is not None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect: urllib would send the token on to wherever it points."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def token_accepted(token: str) -> bool | None:
    """Whether the TabPFN API accepts `token`; None when it could not tell.

    It cannot tell when it does not answer, or answers with an error of its own.
    One authenticated GET of the API's cheapest route, `/protected/`.
    """
    if not token_well_formed(token):
        return False
    request = urllib.request.Request(
        api_url() + "/protected/",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with _OPENER.open(request, timeout=5):
            return True
    except urllib.error.HTTPError as e:
        # A 403 is also an account whose email is not verified: no verdict on the token.
        return False if e.code == 401 else None
    except OSError:
        return None


def program_version(exe: str) -> tuple[int, ...] | None:
    """`exe --version` as numbers.

    `2.1.330 (Claude Code)` → (2, 1, 330); `uv 0.13.5 (46776a95d …)` → (0, 13, 5).

    None when it does not answer or answers something else.
    """
    try:
        out = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"\d+(?:\.\d+)+", out)
    return tuple(int(p) for p in match.group().split(".")) if match else None


def resolve_claude_executable() -> str:
    """Locate the `claude` CLI, erroring early with a useful message."""
    exe = shutil.which("claude")
    if exe is None:
        raise RuntimeError(
            "`claude` (Claude Code) not found on PATH. Install it from "
            "https://claude.com/claude-code and log in once (or set "
            "ANTHROPIC_API_KEY)."
        )
    return exe


def claude_auth(exe: str) -> dict:
    """`claude auth status --json`; {} when it does not answer."""
    try:
        out = subprocess.run(
            [exe, "auth", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
        auth = json.loads(out.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return {}
    return auth if isinstance(auth, dict) else {}


def claude_account(auth: dict) -> str | None:
    """Who pays for the agent's Claude use, from `claude_auth`.

    `api_key` (Anthropic API, billed per token), `cloud` (Bedrock, Vertex or
    Foundry, billed by the cloud), `plan` (a claude.ai login: Pro, Max, Team,
    Enterprise, counted toward the plan's usage). None when it cannot tell (not
    logged in, or an `oauth_token`: a plan's token or a gateway's, which may bill
    per token).
    """
    if not auth.get("loggedIn"):
        return None
    if auth.get("apiProvider") not in (None, "firstParty"):
        return "cloud"
    return {"api_key": "api_key", "claude.ai": "plan"}.get(auth.get("authMethod"))
