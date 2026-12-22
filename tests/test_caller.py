"""Where Autofit is called from: the plugin's program and the user's folder."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

import pytest

from autofit import agents, caller


def _params(url: object) -> dict:
    return {"name": "x", "_meta": {caller.CODEX_FOLDER_META: {"sandboxCwd": url}}}


@pytest.fixture
def in_codex(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(caller.HOST_VARIABLE, "codex")
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)


@pytest.mark.parametrize(
    ("value", "host"),
    [("claude", caller.CLAUDE_CODE), ("codex", caller.CODEX), ("", None)],
)
def test__plugin_host__the_variable__names_it(
    monkeypatch: pytest.MonkeyPatch, value: str, host: caller.PluginHost | None
) -> None:
    monkeypatch.setenv(caller.HOST_VARIABLE, value)

    assert caller.plugin_host() is host


def test__plugin_host__a_name_it_does_not_know__refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(caller.HOST_VARIABLE, "other")

    with pytest.raises(ValueError, match="one of claude, codex, not 'other'"):
        caller.plugin_host()


def test__plugin_hosts__their_agents__exist() -> None:
    for host in (caller.CLAUDE_CODE, caller.CODEX):
        assert agents.by_name(host.agent).program == host.program


def test__resolve__codex_call__relative_to_the_folder_it_names(
    in_codex: None, tmp_path: Path
) -> None:
    project = tmp_path / "my data"
    project.mkdir()

    with caller.call_from(_params(project.as_uri())):  # the space as %20
        assert caller.project_dir() == project
        assert caller.resolve("a.csv") == project.resolve() / "a.csv"
        assert caller.resolve("/data/a.csv") == Path("/data/a.csv").resolve()
        # A worker thread started with the call's context sees it too.
        with ThreadPoolExecutor(1) as pool:
            seen = pool.submit(copy_context().run, caller.project_dir).result()
        assert seen == project
    assert caller.project_dir() is None  # the next call names its own


@pytest.mark.parametrize(
    "params",
    [
        None,
        {},
        {"_meta": None},
        _params(None),
        _params("https://x.example/a"),
        _params("file:a"),
        [],
    ],
)
def test__resolve__codex_call_without_a_folder__asks_for_an_absolute_path(
    in_codex: None, monkeypatch: pytest.MonkeyPatch, params: object
) -> None:
    # Never the server's own folder: that is the plugin's.
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", "/another/conversation's")
    with caller.call_from(params):
        assert caller.project_dir() is None
        with pytest.raises(ValueError, match="absolute path of a.csv"):
            caller.resolve("a.csv")


def test__project_dir__elsewhere__claude_codes_project_or_the_current_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(caller.HOST_VARIABLE, raising=False)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    assert caller.project_dir() == Path.cwd()

    monkeypatch.setenv("CLAUDE_PROJECT_DIR", "/work/project")
    assert caller.project_dir() == Path("/work/project")
    assert caller.resolve("a.csv") == Path.cwd() / "a.csv"
