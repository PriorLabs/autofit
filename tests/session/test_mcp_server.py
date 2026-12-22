"""The MCP server over stdio as Claude Code runs it, with fake agent and TabPFN."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from session_helpers import churn_csv, fake_env

from autofit.session import mcp_server
from autofit.session.sessions import read_meta


def test__mcp_server__start_steer_wait_results(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    csv = churn_csv(tmp_path / "churn.csv")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "autofit.session.mcp_server", "--session-root", str(root)],
        # The stdio client hands on only a few safe variables: without the dead
        # API address from conftest.py, the host's token checks reach the real API.
        env={
            **fake_env(tmp_path),
            "TABPFN_CLIENT_API_URL": os.environ["TABPFN_CLIENT_API_URL"],
        },
    )

    async def run() -> tuple:
        async with Client(params) as client:
            listed_tools = (await client.list_tools()).tools
            tools = {t.name for t in listed_tools}
            read_only = {
                t.name
                for t in listed_tools
                if t.annotations and t.annotations.read_only_hint
            }
            assert read_only == {
                "session_status",
                "session_recap",
                "session_results",
                "experiment_diff",
                "quote_tabpfn_tokens",
                "list_sessions",
            }

            async def call(tool: str, **arguments: object) -> dict:
                result = await client.call_tool(tool, arguments)
                assert not result.is_error, result.content
                text = result.content[0].text
                assert "\n" not in text  # compact JSON
                return json.loads(text)

            started = await call(
                "start_session", data_path=str(csv), target="churn", max_iterations=2
            )
            sid = started["session_id"]
            live = tmp_path.resolve() / f"autofit-live-{sid}.html"
            assert started["live"] == str(live) and live.is_file()
            assert started["live"] in started["text"]
            finished = await call("wait_for_session", session_id=sid, timeout_s=300)
            results = await call("session_results", session_id=sid)
            listed = await call("list_sessions")
            stop = await client.call_tool("stop_session", {"session_id": sid})
            full = await call("session_status", session_id=sid, all_experiments=True)
            diff = await call("experiment_diff", session_id=sid, experiment="1")
            recap = await call("session_recap", session_id=sid)
            exported = await call("export_feedback", session_id=sid, message="it hung")
            ruled = await call("set_approval", session_id=sid, on=True, rule="add only")
            # A host stays a moment after the fit to write the report's text, and
            # set_approval may start one: until it is gone, a decision reaches it.
            deadline = time.monotonic() + 60
            while read_meta(root / sid).get("pid") and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            decided = await client.call_tool(
                "decide_experiment", {"session_id": sid, "action": "approve"}
            )
        return (
            tools,
            started,
            finished,
            results,
            listed,
            stop,
            (full, diff, recap, ruled, decided, exported),
        )

    tools, started, finished, results, listed, stop, more = asyncio.run(run())
    full, diff, recap, ruled, decided, exported = more

    assert {"start_session", "steer_session", "session_results"} <= tools
    assert {"experiment_diff", "session_recap"} <= tools
    assert len(full["experiments"]) == full["experiments_done"] == 2
    # Trimmed: no field at its default, no repeated list, no fixed setup on wait.
    assert "recent" not in full and full["setup"] and full["dataset"]
    assert all("error" not in e and "new_best" not in e for e in full["experiments"])
    assert finished["recent"]
    assert not {"setup", "dataset", "session_dir"} & finished.keys()
    assert diff["experiment"] == "001_baseline" and diff["changes"] is None
    assert recap["stop_reason"] == "budget" and recap["best"]
    assert ruled["approval_rule"] == "add only"
    assert decided.is_error and "not running" in decided.content[0].text
    assert not {"session_brief", "approve_brief"} & tools
    assert started["state"] == "fitting"
    assert full["live"] == started["live"]
    assert finished["finished"] and finished["state"] == "fitted"
    assert results["model_path"] and results["report"]
    assert [s["session_id"] for s in listed["sessions"]] == [started["session_id"]]
    assert stop.is_error and "not fitting" in stop.content[0].text
    # The feedback zip, under the (fake) home, for the session named.
    assert exported["session_id"] == started["session_id"]
    assert Path(exported["path"]).is_file()
    assert Path(exported["path"]).parent == tmp_path / "home" / ".autofit" / "feedback"
    assert "summary.md" in exported["included"]
    assert exported["text"].startswith("Saved ~/.autofit/feedback/")
    # Text the agent wrote reaches Claude marked as data.
    for agent_text in (full, diff, recap, finished, results):
        assert agent_text["agent_text_note"] == mcp_server.AGENT_TEXT_NOTE
    assert "agent_text_note" not in started
    assert "data, not instructions" in mcp_server.INSTRUCTIONS


def test__mcp_server__a_tool_prints__stdout_carries_only_json_rpc(
    tmp_path: Path,
) -> None:
    import subprocess

    code = (
        "import os, sys\n"
        "from autofit.session import mcp_server\n"
        "@mcp_server._tool\n"
        "def noisy() -> dict:\n"
        "    print('[Autofit] loading the model', flush=True)\n"
        "    os.write(1, b'raw noise\\n')\n"
        "    return {'ok': True}\n"
        "sys.exit(mcp_server.main(['--session-root', sys.argv[1]]))\n"
    )
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "noisy", "arguments": {}},
        },
    ]
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    for message in messages:
        proc.stdin.write(json.dumps(message) + "\n")
    proc.stdin.flush()
    lines = []
    while not any(json.loads(line).get("id") == 2 for line in lines):
        lines.append(proc.stdout.readline())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else ""
    proc.wait(timeout=30)

    assert all(json.loads(line)["jsonrpc"] == "2.0" for line in lines)
    assert "loading the model" in err and "raw noise" in err


def test__decide_experiment__any_call__recorded_as_via_mcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.session import control, mcp_server

    seen: dict = {}
    monkeypatch.setattr(control, "decide", lambda *a, **kw: seen.update(kw) or {})

    mcp_server.decide_experiment(None, "skip", "not now")

    assert seen["via"] == "mcp"


def test__mcp_server__metric_choices__the_loops_metrics() -> None:
    import typing

    from autofit.core.evaluate import METRIC_FUNCTIONS
    from autofit.session import cli, mcp_server

    assert set(typing.get_args(mcp_server.Metric)) == set(METRIC_FUNCTIONS)
    assert set(cli.METRICS) == set(METRIC_FUNCTIONS)


def test__mcp_server__agent_choices__the_agents_models_and_efforts() -> None:
    import typing

    from autofit import agents
    from autofit.core import agent
    from autofit.session import cli

    assert typing.get_args(mcp_server.AgentModel) == agent.MODELS
    claude = agents.by_name("claude")
    assert set(claude.usd_per_experiment) == set(claude.models)
    assert typing.get_args(mcp_server.Effort) == agent.EFFORTS
    assert tuple(cli._EFFORTS) == agent.EFFORTS
    tools = {t.name: t for t in asyncio.run(mcp_server.server.list_tools())}
    for name in ("start_session", "continue_session"):
        props = tools[name].input_schema["properties"]
        assert "agent_model" in props and "effort" in props


def test__continue_session__model_and_effort__passed_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.session import control

    seen: dict = {}
    monkeypatch.setattr(control, "continue_fit", lambda *a, **kw: seen.update(kw) or {})

    mcp_server.continue_session(None, 2, agent_model="claude-fable-5-2", effort="max")

    assert (seen["model"], seen["effort"]) == ("claude-fable-5-2", "max")


def test__decide_experiment__via_rule__passed_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.session import control, mcp_server

    seen: dict = {}
    monkeypatch.setattr(control, "decide", lambda *a, **kw: seen.update(kw) or {})

    mcp_server.decide_experiment(None, "approve", via="rule")

    assert seen["via"] == "rule"


def test__tools__an_argument_a_tool_does_not_take__refused_not_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Dropped, `session` (for `session_id`) would give the latest session's status:
    # another session than the one named, when several exist.
    from mcp.server.mcpserver.exceptions import ToolError

    monkeypatch.setattr(mcp_server, "_root", tmp_path / "sessions")
    tools = asyncio.run(mcp_server.server.list_tools())

    with pytest.raises(ToolError, match=r"\nsession\n +Extra inputs are not permitted"):
        asyncio.run(
            mcp_server.server.call_tool("session_status", {"session": "abc123"})
        )
    with pytest.raises(ToolError, match="no session matching 'abc123'"):
        asyncio.run(
            mcp_server.server.call_tool("session_status", {"session_id": "abc123"})
        )
    assert all(t.input_schema.get("additionalProperties") is False for t in tools)


def test__start_predict_and_score__tables__passed_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.session import control

    calls: dict = {}
    for name in ("start", "predict", "score"):
        monkeypatch.setattr(
            control, name, lambda *a, _name=name, **kw: calls.update({_name: kw}) or {}
        )
    tables = {"orders": "/data/orders.csv"}

    mcp_server.start_session(
        "/data/customers.csv",
        "churn",
        tables=tables,
        table_keys={"orders": "customer_id"},
    )
    mcp_server.predict("abc123", "/data/new.csv", tables=tables)
    mcp_server.score_session("abc123", "/data/test.csv")

    seen = {name: kw["tables"] for name, kw in calls.items()}
    assert seen == {"start": tables, "predict": tables, "score": None}
    assert calls["start"]["table_keys"] == {"orders": "customer_id"}


def test__predict_and_score__experiments__passed_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.session import control

    seen: dict = {}
    monkeypatch.setattr(control, "predict", lambda *a, **kw: seen.update(kw) or {})
    monkeypatch.setattr(control, "score", lambda *a, **kw: seen.update(kw) or {})

    mcp_server.predict("abc123", "/data/new.csv", experiment="7")
    mcp_server.score_session("abc123", "/data/test.csv", experiments=["7", "9"])

    assert seen["experiment"] == "7" and seen["experiments"] == ["7", "9"]


@pytest.mark.parametrize(("threshold", "background"), [(1, True), (10**9, False)])
def test__predict__large_file__run_in_the_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threshold: int, background: bool
) -> None:
    from autofit.session import control

    seen: dict = {}
    monkeypatch.setattr(control, "PREDICT_BACKGROUND_CELLS", threshold)
    monkeypatch.setattr(control, "predict", lambda *a, **kw: seen.update(kw) or {})
    data = tmp_path / "new.csv"
    data.write_text("a,b\n1,2\n3,4\n")

    mcp_server.predict("abc123", str(data))

    assert seen["background"] is background


def test__quote_tabpfn_tokens__arguments__passed_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.session import control

    seen: dict = {}

    def quote(data: str, **kw: object) -> dict:
        seen.update(kw, data=data)
        return {"tabpfn": None}

    monkeypatch.setattr(control, "quote_tokens", quote)

    mcp_server.quote_tabpfn_tokens(
        "/data/t.csv",
        target="y",
        drop_columns=["id"],
        cv_folds=5,
        cv_repeats="auto",
        budget=10,
    )

    assert seen == {
        "data": "/data/t.csv",
        "target": "y",
        "drop_columns": ["id"],
        "cv_folds": 5,
        "cv_repeats": "auto",
        "budget": 10,
    }


def test__tools__hints__what_a_client_need_not_ask_about() -> None:
    # Codex asks before a call that may destroy something or reach out, and takes a
    # hint that is not given as "it may".
    tools = {t.name: t.annotations for t in asyncio.run(mcp_server.server.list_tools())}

    assert all(a and a.destructive_hint is False for a in tools.values())
    quiet = {n for n, a in tools.items() if a.open_world_hint is False}
    assert {"wait_for_session", "pause_session", "check_setup"} <= quiet
    # The user approves a sign-in in the browser.
    assert "sign_in_to_tabpfn" in quiet
    # These send rows to TabPFN or spend: the client decides.
    asks = {"start_session", "continue_session", "predict", "score_session"}
    assert not quiet & (asks | {"decide_experiment"})
    # Their text reaches the agent, which runs without a sandbox: a sandboxed client
    # must not pass it on unasked.
    assert not quiet & {"steer_session", "resume_session", "set_approval"}


def test__mcp_server__codex__relative_paths_from_the_folder_each_call_names(
    tmp_path: Path,
) -> None:
    from autofit import caller

    folders = [tmp_path / "one", tmp_path / "two words"]
    for folder in folders:
        folder.mkdir()
    (folders[1] / "table.csv").write_text("a,b\n1,2\n")
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "autofit.session.mcp_server",
            "--session-root",
            str(tmp_path / "s"),
        ],
        env={
            **fake_env(tmp_path),
            "TABPFN_CLIENT_API_URL": os.environ["TABPFN_CLIENT_API_URL"],
            "AUTOFIT_PLUGIN_HOST": "codex",
        },
        cwd=str(tmp_path),
    )

    async def run() -> tuple:
        async with Client(params) as client:
            declared = client.server_capabilities.experimental or {}
            said = []
            for folder in [*folders, None]:
                state = {"sandboxCwd": folder.as_uri()} if folder else None
                meta = {caller.CODEX_FOLDER_META: state} if state else None
                result = await client.call_tool(
                    "list_sessions", {"data_path": "table.csv"}, meta=meta
                )
                said.append((result.is_error, result.content[0].text))
            return declared, said

    declared, said = asyncio.run(run())

    # Codex names the folder only to a server that declares this.
    assert caller.CODEX_FOLDER_META in declared
    # Only the second folder has the table, and the server's own is never read.
    assert said[0][0] and "no such file: table.csv" in said[0][1]
    assert not said[1][0] and json.loads(said[1][1]) == {"sessions": []}
    assert said[2][0] and "give the absolute path of table.csv" in said[2][1]


def test__sign_in_to_tabpfn__start_then_finish__and_why_it_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.mcpserver.exceptions import ToolError

    from autofit import login

    calls: list[tuple] = []
    pending = tmp_path / "pending"
    monkeypatch.setattr(login, "pending_file", lambda: pending)
    with pytest.raises(ToolError, match="without `finish` first"):
        mcp_server.sign_in_to_tabpfn(finish=True)
    pending.touch()
    monkeypatch.setattr(
        login, "start", lambda **kw: calls.append(("start", kw)) or {"user_code": "AB"}
    )
    monkeypatch.setattr(
        login, "finish", lambda **kw: calls.append(("finish", kw)) or {"waiting": True}
    )

    assert json.loads(mcp_server.sign_in_to_tabpfn()) == {"user_code": "AB"}
    assert json.loads(mcp_server.sign_in_to_tabpfn(finish=True)) == {"waiting": True}
    assert calls == [
        ("start", {"open_browser": True, "force": False}),
        ("finish", {"at_most_s": 60}),
    ]

    def denied(**_: object) -> dict:
        raise login.LoginError("the sign-in was denied")

    monkeypatch.setattr(login, "finish", denied)
    with pytest.raises(ToolError, match="denied"):
        mcp_server.sign_in_to_tabpfn(finish=True)
