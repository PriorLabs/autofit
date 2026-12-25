"""A scripted stand-in for `pi --mode rpc`, for the Pi agent's unit tests.

`run(...)` writes it as the `pi` executable and runs the agent loop against it with
a Pi model. The n-th `prompt` command prints the n-th list of events in `turns` and
then settles, as Pi does. Pseudo-events act instead: `{"type": "_wait_abort"}`
waits for an `abort`, `{"type": "_hang_hard"}` ignores everything until it is
killed, `{"type": "_exit"}` quits with an error on stderr, and
`{"type": "_refuse"}` refuses the prompt. `get_session_stats` answers `stats`.
`pi auth check` answers `STUB_AUTH`, and `get_state` the model in `STUB_PICKS`. The
argv, the environment and every command go to a log the test reads.
"""

from __future__ import annotations

import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from autofit import hooks
from autofit.agents import pi
from autofit.core import agent

from .claude_stub import Run, work_dir

_SCRIPT = """#!{python}
import json, os, sys, time

if sys.argv[1:] == ["--version"]:
    print(os.environ.get("STUB_VERSION", "1.11.0"))
    sys.exit(0)
if sys.argv[1:3] == ["auth", "check"]:
    print(os.environ["STUB_AUTH"])
    sys.exit(0)

if "--system-prompt" not in sys.argv:  # asked for the model it picks
    model = json.loads(os.environ["STUB_PICKS"])
    data = {{"model": model}}
    print(json.dumps({{"type": "response", "command": "get_state", "data": data}}))
    sys.exit(0)

log = open(os.environ["STUB_LOG"], "a")


def note(entry):
    log.write(json.dumps(entry) + "\\n")
    log.flush()


def emit(event):
    print(json.dumps(event), flush=True)


prompt_file = sys.argv[sys.argv.index("--system-prompt") + 1]
system = open(prompt_file).read() if os.path.exists(prompt_file) else prompt_file
note({{"argv": sys.argv[1:], "env": dict(os.environ), "system": system}})
turns = json.loads(os.environ["STUB_TURNS"])
if "--print" in sys.argv:
    note({{"stdin": sys.stdin.read(), "cwd": os.getcwd()}})
    for event in turns[0]:
        emit(event)
    sys.exit(0)

n = 0
while line := sys.stdin.readline():
    command = json.loads(line)
    note({{"command": command}})
    kind = command["type"]
    if kind == "get_session_stats":
        stats = json.loads(os.environ["STUB_STATS"])
        emit({{"type": "response", "command": kind, "success": stats is not None,
              "data": stats}})
    if kind != "prompt":
        continue
    events = turns[n] if n < len(turns) else []
    n += 1
    if events and events[0]["type"] == "_refuse":
        emit({{"type": "response", "command": "prompt", "success": False,
              "error": "no model selected"}})
        continue
    emit({{"type": "response", "command": "prompt", "success": True}})
    aborted = False
    for event in events:
        if event["type"] == "_wait_abort":
            note({{"command": json.loads(sys.stdin.readline())}})
            aborted = True
        elif event["type"] == "_hang_hard":
            time.sleep(600)
        elif event["type"] == "_exit":
            print("pi: no such model", file=sys.stderr, flush=True)
            os._exit(3)
        else:
            emit(event)
    emit({{"type": "agent_end", "messages": [], "willRetry": False}})
    emit({{"type": "agent_settled", "aborted": aborted}})
"""


def answer(
    text: str = "",
    bash: str | None = None,
    *,
    cost: float = 0.0,
    tokens: int = 0,
    error: str | None = None,
) -> dict:
    """One response of the model: text, a bash call, or a failed request."""
    content = [{"type": "text", "text": text}] if text else []
    if bash is not None:
        content.append(
            {
                "type": "toolCall",
                "id": "call_1",
                "name": "bash",
                "arguments": {"command": bash},
            }
        )
    return {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "provider": "anthropic",
            "model": "claude-opus-5-6",
            "content": content,
            "usage": {"input": tokens, "output": 0, "cost": {"total": cost}},
            "stopReason": "error" if error else "stop",
            **({"errorMessage": error} if error else {}),
        },
    }


def result(text: str = "score 0.87\n", *, is_error: bool = False) -> dict:
    """The result of that bash call."""
    return {
        "type": "tool_execution_end",
        "toolCallId": "call_1",
        "toolName": "bash",
        "result": {"content": [{"type": "text", "text": text}]},
        "isError": is_error,
    }


WAIT_ABORT = {"type": "_wait_abort"}
HANG_HARD = {"type": "_hang_hard"}
EXIT = {"type": "_exit"}
REFUSE = {"type": "_refuse"}
READY = {"status": "ready", "provider": "anthropic", "authType": "api_key"}


class PiRun(Run):
    """What one loop run against the stub left: how it started and its commands."""

    @property
    def _entries(self) -> list[dict]:
        log = self.work.parent / "stub_log.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()]

    @property
    def started(self) -> dict:
        (started,) = [e for e in self._entries if "argv" in e]
        return started

    @property
    def commands(self) -> list[dict]:
        return [e["command"] for e in self._entries if "command" in e]

    @property
    def prompts(self) -> list[str]:
        return [c["message"] for c in self.commands if c["type"] == "prompt"]


def install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[dict]] | None = None,
    *,
    stats: dict | None = None,
    auth: dict = READY,
    default: tuple[str, str] | None = ("anthropic", "claude-opus-5-6"),
    picks: tuple[str, str] = ("unknown", "unknown"),
) -> None:
    """The stub as `pi`, with `default` as the model the user's Pi starts with.

    `picks` is the one it takes when none is saved.
    """
    script = tmp_path / "pi_stub"
    script.write_text(_SCRIPT.format(python=sys.executable))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(pi, "resolve_executable", lambda: str(script))
    monkeypatch.setenv("STUB_TURNS", json.dumps(turns or []))
    monkeypatch.setenv("STUB_STATS", json.dumps(stats))
    monkeypatch.setenv("STUB_AUTH", json.dumps(auth))
    model = {"provider": picks[0], "id": picks[1]}
    monkeypatch.setenv("STUB_PICKS", json.dumps(model))
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "stub_log.jsonl"))
    home = tmp_path / "pi-agent"
    home.mkdir(exist_ok=True)
    if default is not None:
        saved = {"defaultProvider": default[0], "defaultModel": default[1]}
        (home / "settings.json").write_text(json.dumps(saved))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(home))


def run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[dict]],
    *,
    stats: dict | None = None,
    max_iterations: int = 2,
    model: str = "pi",
    on_event: Callable[[dict], None] | None = None,
    **options: object,
) -> PiRun:
    """Run the agent loop on Pi against the stub; errors from the loop propagate."""
    install(tmp_path, monkeypatch, turns, stats=stats)
    work = work_dir(tmp_path)
    events: list[dict] = []

    def listen(event: dict) -> None:
        events.append(event)
        if on_event is not None:
            on_event(event)

    hooks.set_listener(listen)
    try:
        out = agent.run_agent_loop(
            str(work), max_iterations=max_iterations, model=model, **options
        )
    finally:
        hooks.set_listener(None)
    return PiRun(out, events, work, {})
