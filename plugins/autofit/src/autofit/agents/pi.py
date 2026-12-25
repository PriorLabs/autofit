"""Pi as Autofit's agent: `pi --mode rpc` headless, one process per run.

Pi runs models of many providers, so its models are open-ended: any
`pi/<provider>/<model>` Pi knows (`pi/anthropic/claude-opus-5-6`,
`pi/ollama/qwen3:8b`), or `pi/default` (`pi` for short), the model the user's own
Pi starts with. The `pi/` keeps them apart from the models Claude Code and Codex
run themselves.

Its settings for the agent:

- none of the user's extensions, skills, prompt templates, context files or MCP
  servers, and no project settings (`--no-approve`). Their sign-ins, `models.json`
  and settings stay, so custom providers work; a provider that an extension of
  theirs registers does not;
- one extension of Autofit's own (`pi_guard.js`): a timeout on every command, and
  the user's messages after each tool call, as Autofit's hooks do in Claude Code;
- no session file.

Pi has no sandbox and asks for no approvals, as Autofit runs Claude Code and Codex.

Spend: Pi prices each response from its own model list as it comes, so a spending
cap holds. A model Pi has no price for (a local one) counts as free.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from queue import Empty, Queue

from autofit import steer_hook, steering
from autofit.agents.base import (
    BASH_TIMEOUT_SECONDS,
    COMMAND_TIMEOUT_SECONDS,
    LIMIT_TEXT,
    RUNNER_NAME,
    Agent,
    Check,
    Event,
    JsonlReader,
    Results,
    Said,
    Session,
    StderrDrain,
    TurnEnd,
    last_line,
)

PREFIX = "pi/"
DEFAULT = "pi/default"
GUARD = Path(__file__).with_name("pi_guard.js")
GUARD_ENV = "AUTOFIT_PI_GUARD"
# The first with the flags and events used here.
MIN_PI = (1, 1)
UPDATE_PI = f"Update Pi to {'.'.join(map(str, MIN_PI))} or newer: `pi update self`."

# The tools of the agent, as Autofit names them in its log.
TOOLS = {"read": "Read", "bash": "Bash", "edit": "Edit", "write": "Write"}

# Nothing of the user's but their sign-ins, models and settings.
ISOLATED = (
    "--no-session",
    "--no-extensions",
    "--no-skills",
    "--no-prompt-templates",
    "--no-context-files",
    "--no-mcp",
    "--no-approve",
)

# Providers that bill through the user's cloud account.
_CLOUD = ("amazon-bedrock", "google-vertex", "azure-openai-responses")

# How long an interrupted turn gets to end, Pi to exit once its input closed, and
# to say the run's exact spend at a turn's end.
_INTERRUPT_GRACE_S = 10.0
_EXIT_GRACE_S = 10.0
_STATS_GRACE_S = 5.0


def resolve_executable() -> str:
    """Locate the `pi` CLI, erroring early with a useful message."""
    exe = shutil.which("pi")
    if exe is None:
        raise RuntimeError(
            "`pi` (the Pi coding agent) not found on PATH. Install it with "
            "`npm install -g @earendil-works/pi-coding-agent` and sign in once "
            "with `pi auth login <provider>`."
        )
    return exe


def saved_default() -> tuple[str, str] | None:
    """The provider and model the user's Pi starts with, or None when not saved."""
    folder = os.environ.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi" / "agent"
    try:
        saved = json.loads((Path(folder).expanduser() / "settings.json").read_text())
        provider, model = saved["defaultProvider"], saved["defaultModel"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return str(provider), str(model)


def automatic(exe: str) -> tuple[str, str] | None:
    """The provider and model Pi picks when no default is saved, or None.

    It takes one the user is signed in for, asked the way the agent's Pi starts.
    """
    try:
        out = subprocess.run(
            [exe, "--mode", "rpc", *ISOLATED],
            input='{"type": "get_state"}\n',
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.stdout.split("\n"):
        try:
            answer = json.loads(line)
            if answer["command"] != "get_state":
                continue
            model = answer["data"]["model"]
            provider, name = str(model["provider"]), str(model["id"])
        except (ValueError, KeyError, TypeError):
            continue
        # What Pi says when it is signed in nowhere.
        return None if provider == "unknown" else (provider, name)
    return None


def provider_model(model: str) -> tuple[str, str] | None:
    """The provider and model of `pi/<provider>/<model>`; None: Pi picks its own."""
    if model == DEFAULT:
        return saved_default()
    provider, _, name = model.removeprefix(PREFIX).partition("/")
    return provider, name


def model_flags(model: str) -> list[str]:
    """The options that pick `model`."""
    chosen = provider_model(model)
    return ["--provider", chosen[0], "--model", chosen[1]] if chosen else []


def auth(exe: str, model: str) -> dict:
    """`pi auth check` for `model`: `{status, provider, authType, reason}`, or {}."""
    chosen = provider_model(model)
    if chosen is None:
        return {}
    argv = [exe, "auth", "check", "--json", *model_flags(model)]
    try:
        out = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
        found = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return {}
    return found if isinstance(found, dict) else {}


def account_of(found: dict) -> str | None:
    """Who pays for the agent's use, from `pi auth check`."""
    if found.get("status") != "ready":
        return None
    if found.get("provider") in _CLOUD:
        return "cloud"
    return {"oauth": "plan", "api_key": "api_key"}.get(str(found.get("authType")))


def tokens_of(usage: dict) -> int:
    """Every token of a response's `usage`."""
    return sum(
        int(usage.get(k) or 0) for k in ("input", "output", "cacheRead", "cacheWrite")
    )


def cost_of(usage: dict) -> float:
    """What Pi priced a response's `usage` at, in USD."""
    return float((usage.get("cost") or {}).get("total") or 0.0)


def text_of(content: object) -> str:
    """The text blocks of a message's or a tool result's content."""
    if isinstance(content, str):
        return content
    return "".join(
        str(b.get("text") or "") for b in content or [] if b.get("type") == "text"
    )


def tool_use(call: dict) -> dict:
    """A tool call of Pi's as the loop's block."""
    name = str(call.get("name") or "")
    args = dict(call.get("arguments") or {})
    if name in ("read", "edit", "write") and "path" in args:
        args["file_path"] = args.pop("path")
    return {
        "type": "tool_use",
        "tool": TOOLS.get(name, name),
        "input": args,
        "_id": call.get("id"),
    }


class PiSession(Session):
    """A Pi in RPC mode: commands on its stdin, events on its stdout."""

    def __init__(self, argv: list[str], cwd: Path, env: dict[str, str]):
        """Start Pi; it waits for the first `send`."""
        # Its own process group, so what it started ends with it.
        self.proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        self.queue: Queue = Queue()
        JsonlReader(self.proc.stdout, self.queue, "pi").start()
        self.stderr = StderrDrain(self.proc.stderr)
        self.stderr.start()
        self.gone = False  # its output closed
        self.working = False  # a turn runs
        self.interrupted_at: float | None = None
        self.settled_at: float | None = None  # the turn ended; its spend was asked
        self.error: str | None = None  # of the turn's last response
        self.responses = 0
        self.turns = 0
        self.cost = 0.0
        self.tokens = 0
        self.model: str | None = None  # what answered

    def _command(self, **command: object) -> None:
        self.proc.stdin.write(json.dumps(command).encode("utf-8") + b"\n")

    def send(self, text: str) -> None:
        """Start a turn with `text`."""
        self.working = True
        self.interrupted_at = self.settled_at = self.error = None
        self.turns += 1
        try:
            self._command(type="prompt", message=text)
        except OSError:
            if self.turns > 1:
                raise
            # It exited at once: the end of its output reports why.

    def interrupt(self) -> None:
        """Abort the turn; Pi ends its running command too."""
        if self.working and self.interrupted_at is None:
            self.interrupted_at = time.monotonic()
            with contextlib.suppress(OSError):
                self._command(type="abort")

    def _kill(self, sig: int = signal.SIGKILL) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, sig)

    def _end(self) -> TurnEnd:
        self.working = False
        self.settled_at = None
        return TurnEnd(
            error=self.error,
            limit=self.error is not None and bool(LIMIT_TEXT.search(self.error)),
            cost=self.cost,
            tokens=self.tokens,
            stats={"turns": self.turns, "model": self.model},
        )

    def next(self, timeout: float) -> Event | None:
        """The next event of Pi's, as the loop's."""
        if self.gone:
            return None
        now = time.monotonic()
        if self.settled_at is not None and now - self.settled_at > _STATS_GRACE_S:
            return self._end()  # no exact spend: the sum of its responses
        if (
            self.working
            and self.interrupted_at is not None
            and self.settled_at is None
            and now - self.interrupted_at > _INTERRUPT_GRACE_S
        ):
            self._kill()  # its output closes now
        try:
            event = self.queue.get(timeout=timeout)
        except Empty:
            return None
        if event is not None:
            return self._event(event)
        self.gone = True
        if not self.working:
            return None
        if self.settled_at is None:
            if self.interrupted_at is not None:
                self.error = "interrupted"
            else:
                code = self._reap()
                self.error = last_line(
                    self.stderr.text(), f"pi exited with code {code}"
                )
        return self._end()

    def _event(self, event: dict) -> Event | None:
        etype = event.get("type")
        if etype == "message_end":
            message = event.get("message") or {}
            if message.get("role") == "assistant":
                return self._said(message)
        elif etype == "tool_execution_end":
            result = event.get("result") or {}
            return Results(
                [
                    {
                        "type": "tool_result",
                        "tool": event.get("toolCallId"),
                        "is_error": bool(event.get("isError")),
                        "content": text_of(result.get("content")),
                    }
                ]
            )
        elif etype == "agent_settled" and self.working:
            # Its retries and compactions are over too. The run's exact spend,
            # compactions included, comes with the answer to this.
            self.settled_at = time.monotonic()
            try:
                self._command(type="get_session_stats")
            except OSError:
                return self._end()
        elif etype == "response":
            return self._response(event)
        elif etype == "extension_error":
            print(f"[pi] extension error: {event.get('error')}", flush=True)
        elif etype == "_reader_error":
            self.error = str(event.get("error"))
        return None

    def _said(self, message: dict) -> Said:
        usage = message.get("usage") or {}
        self.responses += 1
        self.cost += cost_of(usage)
        self.tokens += tokens_of(usage)
        self.model = f"{message.get('provider')}/{message.get('model')}"
        # A failed response may be retried: only the turn's last one counts.
        self.error = (
            str(message.get("errorMessage") or "pi's model request failed")
            if message.get("stopReason") == "error"
            else None
        )
        blocks = []
        for block in message.get("content") or []:
            if block.get("type") == "text":
                blocks.append({"type": "text", "text": str(block.get("text") or "")})
            elif block.get("type") == "toolCall":
                blocks.append(tool_use(block))
        return Said(
            id=f"response-{self.responses}",
            blocks=blocks,
            cost=cost_of(usage),
            tokens=tokens_of(usage),
        )

    def _response(self, event: dict) -> TurnEnd | None:
        command, ok = event.get("command"), event.get("success")
        if command == "prompt" and not ok and self.working:
            self.error = str(event.get("error") or "pi refused the message")
            return self._end()
        if command == "get_session_stats" and self.settled_at is not None:
            data = event.get("data") or {}
            if ok:
                self.cost = float(data.get("cost") or 0.0)
                self.tokens = int((data.get("tokens") or {}).get("total") or 0)
            return self._end()
        return None

    def exited(self) -> bool:
        """Whether Pi is gone and everything it said was read."""
        return self.gone

    def _reap(self) -> int:
        try:
            self.proc.wait(timeout=_EXIT_GRACE_S)
        except subprocess.TimeoutExpired:
            self._kill()
        code = self.proc.wait()
        self.stderr.join(timeout=2)
        return code

    def close(self) -> str:
        """End a running turn and Pi; what it wrote on stderr."""
        self.interrupt()
        with contextlib.suppress(OSError):
            self.proc.stdin.close()  # an orderly exit
        self._reap()
        self._kill(signal.SIGTERM)  # a command that outlived it
        return self.stderr.text()


class Pi(Agent):
    """Pi, headless (`pi --mode rpc`)."""

    name = "pi"
    program = "Pi"
    vendor = "Pi"
    plan = "model provider's"
    # Open-ended (`model_id`): what `pi` alone means.
    models = (DEFAULT,)
    mid_turn_steers = True
    live_cost = True
    rules = (
        f"IMPORTANT: Commands get no input on stdin, and every command except "
        f"`python {RUNNER_NAME} ...` stops after {COMMAND_TIMEOUT_SECONDS // 60} "
        f"minutes. Call one tool at a time.\n"
        f"IMPORTANT: Write files only inside your working directory.\n"
    )

    def owns(self, model: str) -> bool:
        """Any `pi/` model."""
        return str(model).strip().lower().startswith(PREFIX)

    def model_id(self, name: str) -> str | None:
        """Any `pi/<provider>/<model>`, the model as Pi writes it.

        `pi/default` is the model the user's Pi starts with now, so a session keeps
        it when they pick another; it stays as it is when none is saved.
        """
        name = str(name).strip()
        if not self.owns(name):
            return None
        rest = name[len(PREFIX) :]
        if rest.lower() == "default":
            chosen = saved_default()
            return f"{PREFIX}{'/'.join(chosen)}" if chosen else DEFAULT
        provider, _, model = rest.partition("/")
        return f"{PREFIX}{provider}/{model}" if provider and model else None

    def executable(self) -> str:
        """`pi` on PATH."""
        return resolve_executable()

    def ready(self, model: str) -> None:
        """Pi is recent enough, knows `model` and has a sign-in for it."""
        from autofit.prerequisites import program_version

        exe = resolve_executable()
        version = program_version(exe)
        if version is not None and version < MIN_PI:
            found = ".".join(map(str, version))
            raise RuntimeError(f"Pi {found} is too old. {UPDATE_PI}")
        found = auth(exe, model)
        # No answer passes: the run says what is wrong.
        if found and found.get("status") != "ready":
            raise RuntimeError(self._not_ready(model, found))

    def _not_ready(self, model: str, found: dict) -> str:
        provider, name = provider_model(model) or ("", "")
        why = found.get("reason") or found.get("status")
        return (
            f"Pi cannot run {provider}/{name} ({why}): sign in with "
            f"`pi auth login {provider}`, or pick a model `pi --list-models` shows."
        )

    def account(self) -> str | None:
        """Who pays for the user's default model."""
        return self.account_for(DEFAULT)

    def account_for(self, model: str) -> str | None:
        """Who pays for `model`: each provider has a sign-in of its own."""
        try:
            return account_of(auth(resolve_executable(), self.model_id(model) or model))
        except RuntimeError:
            return None

    def checks(self) -> tuple[list[Check], str | None]:
        """Pi found, recent enough, and signed in for the model `pi` alone runs."""
        from autofit.prerequisites import program_version

        try:
            exe = resolve_executable()
        except RuntimeError as e:
            return [Check("pi", False, "Pi not found", str(e))], None
        version = program_version(exe)
        rows = [
            Check("pi", True, f"Pi at {exe}"),
            Check(
                "pi_version",
                version is None or version >= MIN_PI,
                f"Pi {'.'.join(map(str, version))}"
                if version
                else "Pi version unknown",
                UPDATE_PI,
            ),
        ]
        saved = saved_default()
        # Without one a run starts too, on a model Pi picks.
        chosen = saved or automatic(exe)
        if chosen is None:
            detail = "Pi has no default model saved and is not signed in"
            fix = (
                "Sign in with `pi auth login <provider>`, then save a model in Pi "
                "(/model, highlight it, Ctrl+S) or name one (`pi/<provider>/<model>`)."
            )
            return [*rows, Check("pi_login", False, detail, fix)], None
        name = "/".join(chosen)
        model = f"{PREFIX}{name}"
        found = auth(exe, model)
        ready = found.get("status") == "ready"
        if saved is None:
            name += ", which it picks as no default is saved"
        rows.append(
            Check(
                "pi_login",
                ready,
                f"Pi signed in for {name}" if ready else f"Pi cannot run {name}",
                None if ready else self._not_ready(model, found),
            )
        )
        return rows, account_of(found)

    def start(
        self,
        *,
        working_dir: Path,
        system_prompt: str,
        model: str,
        effort: str,
        env: dict[str, str],
        inbox: Path,
        nonce: str,
        run_dir: Path,
    ) -> Session:
        """`pi --mode rpc` with Autofit's guard and nothing else of an extension."""
        # A file: the prompt can be longer than one argument may be.
        prompt = run_dir / "system_prompt.md"
        prompt.write_text(system_prompt, encoding="utf-8")
        guard = {
            "runner": rf"(?:^|[\s/]){re.escape(RUNNER_NAME)}(?:\s|$)",
            "experimentSeconds": BASH_TIMEOUT_SECONDS,
            "commandSeconds": COMMAND_TIMEOUT_SECONDS,
            "inbox": str(inbox),
            "python": sys.executable,
            "steerHook": steer_hook.__file__,
            "codeEnv": steering.STEER_CODE_ENV,
        }
        argv = [
            resolve_executable(),
            "--mode",
            "rpc",
            *ISOLATED,
            "--extension",
            str(GUARD),
            "--tools",
            ",".join(TOOLS),
            *model_flags(model),
            "--thinking",
            effort,
            "--system-prompt",
            str(prompt),
            # Nor the user's APPEND_SYSTEM.md, which only an option replaces.
            "--append-system-prompt",
            "",
        ]
        return PiSession(argv, working_dir, {**env, GUARD_ENV: json.dumps(guard)})

    def ask(
        self, system: str, prompt: str, model: str, timeout: float, env: dict[str, str]
    ) -> tuple[str, float]:
        """`pi --print` without tools, in an empty folder.

        It gets no tokens of the session.
        """
        model = self.model_id(model) or model
        plain = {
            k: v for k, v in env.items() if not k.startswith(("TABPFN_", "AUTOFIT_"))
        }
        with tempfile.TemporaryDirectory(prefix="autofit-pi-ask-") as folder:
            argv = [
                resolve_executable(),
                "--print",
                "--mode",
                "json",
                *ISOLATED,
                "--no-tools",
                *model_flags(model),
                "--system-prompt",
                system,
                "--append-system-prompt",
                "",
            ]
            done = subprocess.run(
                argv,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=plain,
                check=False,
                cwd=folder,
            )
        text, cost, failed = "", 0.0, None
        # On "\n" alone: `splitlines` also splits at U+2028, legal inside JSON.
        for line in done.stdout.split("\n"):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = event.get("message") or {}
            if event.get("type") != "message_end" or message.get("role") != "assistant":
                continue
            cost += cost_of(message.get("usage") or {})
            text = text_of(message.get("content"))
            error = message.get("stopReason") == "error"
            failed = str(message.get("errorMessage") or "failed") if error else None
        if text and failed is None and done.returncode == 0:
            return text, cost
        raise RuntimeError(
            f"pi exited {done.returncode}: "
            + (failed or last_line(done.stderr or done.stdout or ""))
        )
