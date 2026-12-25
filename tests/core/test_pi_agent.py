from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from autofit import agents, hooks, steer_hook
from autofit.agents import pi

from .claude_stub import work_dir, write_session
from .pi_stub import (
    EXIT,
    HANG_HARD,
    READY,
    REFUSE,
    WAIT_ABORT,
    answer,
    install,
    result,
    run,
)

EXPERIMENT = "python run.py x/train.py"


@pytest.fixture(autouse=True)
def _clean_hooks() -> Iterator[None]:
    hooks.reset()
    yield
    hooks.reset()


def test__run_agent_loop__pi__runs_without_the_users_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = [answer("Buckets may help.", EXPERIMENT), result(), answer("done")]

    r = run(tmp_path, monkeypatch, [turn], effort="max")

    argv = r.started["argv"]
    assert argv[argv.index("--mode") + 1] == "rpc"
    assert set(pi.ISOLATED) <= set(argv)
    assert argv[argv.index("--extension") + 1] == str(pi.GUARD)
    assert argv[argv.index("--tools") + 1] == "read,bash,edit,write"
    assert argv[argv.index("--provider") + 1] == "anthropic"
    assert argv[argv.index("--model") + 1] == "claude-opus-5-6"
    assert argv[argv.index("--thinking") + 1] == "max"
    # Theirs would be added otherwise.
    assert argv[argv.index("--append-system-prompt") + 1] == ""
    nonce = re.search(r"Message from the user \[(\w+)\]", r.started["system"]).group(1)
    assert r.started["env"]["AUTOFIT_STEER_CODE"] == nonce
    assert "AUTOFIT_STEER_INBOX" not in r.started["env"]  # the guard delivers
    guard = json.loads(r.started["env"]["AUTOFIT_PI_GUARD"])
    assert (guard["experimentSeconds"], guard["commandSeconds"]) == (3600, 600)
    assert r.text == "done"
    assert r.of("agent.said")[0]["tool"] == f"bash: {EXPERIMENT}"
    started = r.of("agent.started")[0]
    assert (started["agent"], started["model"]) == (
        "pi",
        "pi/anthropic/claude-opus-5-6",
    )
    log = json.loads((r.work / "conversation_log.json").read_text())
    assert [t["role"] for t in log] == ["user", "assistant", "tool", "assistant"]


def test__run_agent_loop__pi_spend__live_then_pis_own_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = [answer("a", EXPERIMENT, cost=0.1, tokens=10), result()]
    turn.append(answer("done", cost=0.2, tokens=20))

    # The total holds a compaction the responses do not.
    r = run(tmp_path, monkeypatch, [turn], stats={"cost": 0.5, "tokens": {"total": 70}})

    costs = [e["stats"]["cost"] for e in r.of("agent.usage")]
    assert costs[0] == pytest.approx(0.1) and costs[1] == pytest.approx(0.3)
    stats = json.loads((r.work / "agent_stats.json").read_text())
    assert (stats["cost"], stats["tokens"]) == (0.5, {"total": 70})
    assert stats["model"] == "anthropic/claude-opus-5-6"


def test__run_agent_loop__pi_stops_with_budget_left__goes_on_in_the_same_pi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)

    r = run(tmp_path, monkeypatch, [[answer("A recap.")], [answer("Again.")]])

    assert len(r.prompts) == 2 and r.started
    assert "The experiment budget is NOT exhausted" in r.prompts[1]


@pytest.mark.parametrize("hang", [WAIT_ABORT, HANG_HARD])
def test__run_agent_loop__pi_stop__ends_the_turn_without_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hang: dict
) -> None:
    monkeypatch.setattr(pi, "_INTERRUPT_GRACE_S", 0.5)
    write_session(work_dir(tmp_path), records=1, max_iterations=5)
    threading.Timer(0.5, lambda: hooks.send_command({"type": "stop"})).start()

    r = run(tmp_path, monkeypatch, [[answer("a", EXPERIMENT), hang]])

    assert r.of("agent.stopping") and not r.of("agent.went_on")
    assert len(r.prompts) == 1


def test__run_agent_loop__pi_retries_a_failed_request__no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = [answer(error="529 overloaded"), answer("done")]

    assert run(tmp_path, monkeypatch, [turn]).text == "done"


@pytest.mark.parametrize(
    ("turn", "message"),
    [
        ([answer(error="404 model not found")], "404 model not found"),
        ([REFUSE], "no model selected"),
        ([EXIT], "pi: no such model"),
    ],
)
def test__run_agent_loop__pi_turn_fails__raises_with_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turn: list[dict], message: str
) -> None:
    with pytest.raises(RuntimeError, match=f"pi agent loop failed: {message}"):
        run(tmp_path, monkeypatch, [turn])
    assert (tmp_path / "work" / "conversation_log.json").exists()


def test__run_agent_loop__pi_usage_limit__says_so_and_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = "You've hit your usage limit. Try again at 3:00 PM."

    r = run(tmp_path, monkeypatch, [[answer(error=error)]])

    assert r.of("agent.limit")[0]["message"] == f"Pi's usage limit is reached: {error}"


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("pi", "pi/anthropic/claude-opus-5-6"),
        ("PI/default", "pi/anthropic/claude-opus-5-6"),
        ("pi/ollama/Qwen3:8b", "pi/ollama/Qwen3:8b"),
        ("pi/openrouter/openai/gpt-oss", "pi/openrouter/openai/gpt-oss"),
    ],
)
def test__model_id__pi__any_model_pi_knows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, model: str
) -> None:
    install(tmp_path, monkeypatch)

    assert agents.model_id(name) == model
    assert agents.for_model(name).name == "pi"


def test__model_id__pi_without_a_saved_model__pi_picks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(tmp_path, monkeypatch, default=None)

    assert agents.model_id("pi") == "pi/default"
    assert pi.model_flags("pi/default") == []
    with pytest.raises(ValueError, match="pi/<provider>/<model>"):
        agents.model_id("pi/opus")


def test__default_agent__from_the_environment() -> None:
    code = "from autofit import agents; print(agents.DEFAULT_AGENT.name)"
    for name, expected in (("pi", "pi"), ("", "claude"), ("nope", "claude")):
        out = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "AUTOFIT_AGENT": name},
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip() == expected


def test__pi__not_ready__says_how_to_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = {"status": "not_ready", "reason": "credentials_not_configured"}
    install(tmp_path, monkeypatch, auth=missing)
    agent = agents.by_name("pi")

    with pytest.raises(RuntimeError, match="pi auth login openai"):
        agent.ready("pi/openai/gpt-6.3-astra")
    rows, account = agent.checks()
    assert [(r.name, r.ok) for r in rows] == [
        ("pi", True),
        ("pi_version", True),
        ("pi_login", False),
    ]
    assert account is None

    monkeypatch.setenv("STUB_VERSION", "0.74.2")
    with pytest.raises(RuntimeError, match=r"0\.74\.2 is too old"):
        agent.ready("pi/openai/gpt-6.3-astra")


def test__pi__checks_without_a_saved_model__ready_when_pi_picks_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = agents.by_name("pi")

    install(tmp_path, monkeypatch, default=None, picks=("hf", "org/kimi"))
    rows, account = agent.checks()
    assert (rows[-1].name, rows[-1].ok, account) == ("pi_login", True, "api_key")
    assert "hf/org/kimi" in rows[-1].detail

    # Signed in nowhere: a run could not start.
    install(tmp_path, monkeypatch, default=None)
    rows, account = agent.checks()
    assert (rows[-1].name, rows[-1].ok, account) == ("pi_login", False, None)


@pytest.mark.parametrize(
    ("found", "account"),
    [
        (READY, "api_key"),
        ({**READY, "authType": "oauth"}, "plan"),
        ({**READY, "provider": "amazon-bedrock"}, "cloud"),
        ({**READY, "status": "not_ready"}, None),
    ],
)
def test__pi__account__by_the_models_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, found: dict, account: str | None
) -> None:
    install(tmp_path, monkeypatch, auth=found)

    assert agents.by_name("pi").account_for("pi/x/y") == account


def test__pi__ask__no_tools_no_session_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(tmp_path, monkeypatch, [[answer("a\u2028b", cost=0.01)]])
    env = {**os.environ, "TABPFN_TOKEN": "secret"}

    out = agents.by_name("pi").ask("Be brief.", "Hi", "pi/default", 30, env)

    assert out == ("a\u2028b", 0.01)
    started, asked = map(
        json.loads, (tmp_path / "stub_log.jsonl").read_text().splitlines()
    )
    assert "--no-tools" in started["argv"] and started["system"] == "Be brief."
    assert "TABPFN_TOKEN" not in started["env"]
    assert asked["stdin"] == "Hi" and asked["cwd"] != os.getcwd()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test__pi_guard__caps_commands_and_hands_over_steers(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / f"000001{steer_hook.USER_SUFFIX}").write_text("monthly is in dollars")
    guard = {
        "runner": r"(?:^|[\s/])run\.py(?:\s|$)",
        "experimentSeconds": 3600,
        "commandSeconds": 600,
        "inbox": str(inbox),
        "python": sys.executable,
        "steerHook": steer_hook.__file__,
        "codeEnv": "AUTOFIT_STEER_CODE",
    }
    # Pi loads the package's `.js` as a module; Node does so by the name `.mjs`.
    shutil.copyfile(pi.GUARD, tmp_path / "guard.mjs")
    script = tmp_path / "try.mjs"
    script.write_text(
        "import guard from './guard.mjs'\n"
        "const on = {}\n"
        "guard({ on: (name, handler) => { on[name] = handler } })\n"
        "const timeout = (toolName, input) => {\n"
        "  on.tool_call({ toolName, input }); return input.timeout ?? null }\n"
        "const result = { content: [{ type: 'text', text: 'score' }] }\n"
        "console.log(JSON.stringify({\n"
        "  experiment: timeout('bash', { command: 'python run.py a', timeout: 60 }),\n"
        "  other: timeout('bash', { command: 'ls' }),\n"
        "  long: timeout('bash', { command: 'ls', timeout: 9999 }),\n"
        "  short: timeout('bash', { command: 'ls', timeout: 5 }),\n"
        "  read: timeout('read', { path: 'run.py' }),\n"
        "  first: await on.tool_result(result),\n"
        "  second: (await on.tool_result(result)) ?? null }))\n"
    )

    out = subprocess.run(
        ["node", str(script)],
        env={
            **os.environ,
            "AUTOFIT_PI_GUARD": json.dumps(guard),
            "AUTOFIT_STEER_CODE": "c0de",
        },
        capture_output=True,
        text=True,
        check=True,
    )

    got = json.loads(out.stdout)
    timeouts = [got[k] for k in ("experiment", "other", "long", "short", "read")]
    assert timeouts == [3600, 600, 600, 5, None]
    kept, added = got["first"]["content"]
    assert kept["text"] == "score"
    assert "Message from the user [c0de]: monthly is in dollars" in added["text"]
    assert got["second"] is None and not list(inbox.iterdir())
