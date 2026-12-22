"""The skill and its host files name only tools and commands that exist."""

from __future__ import annotations

import asyncio
import re

from autofit.session import mcp_server
from autofit.session.cli import _parser
from tests.plugin_install import PLUGIN

SKILL = PLUGIN / "skills" / "autofit" / "SKILL.md"
HOSTS = sorted((SKILL.parent / "hosts").glob("*.md"))


def test__skill__frontmatter__name_and_description() -> None:
    text = SKILL.read_text()
    head = text.split("---")[1]

    assert re.search(r"^name: autofit$", head, re.M)
    assert re.search(r"^description: .{80,}", head, re.M)


def test__skill__tools_and_commands__all_exist() -> None:
    text = "\n".join(path.read_text() for path in (SKILL, *HOSTS))
    tools = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
    commands = set(_parser()._subparsers._group_actions[0].choices)  # noqa: SLF001

    named_tools = set(
        re.findall(
            r"`([a-z_]+_(?:session|experiment|approval|budget|"
            r"ensemble|results|brief|sessions))[`(]",
            text,
        )
    )
    named_commands = set(re.findall(r"`autofit ([a-z]+)", text))

    assert named_tools and named_tools <= tools
    assert named_commands and named_commands <= commands
    # The skill itself covers every tool, for every host.
    assert tools <= set(re.findall(r"`([a-z_]+)`", SKILL.read_text()))


def test__skill__host_files__each_linked_and_with_the_same_sections() -> None:
    linked = re.findall(r"\]\((hosts/[a-z-]+\.md)\)", SKILL.read_text())
    sections = {
        path.name: set(re.findall(r"^## (.+)$", path.read_text(), re.M))
        for path in HOSTS
    }

    assert [f"hosts/{path.name}" for path in HOSTS] == sorted(linked)
    shared = {
        "Tools and commands",
        "Ask the user",
        "Sign in to TabPFN",
        "Wait for the session",
        "What the user sees",
    }
    for name, found in sections.items():
        assert shared <= found, name


def test__skill__what_only_claude_code_has__stays_in_its_host_file() -> None:
    codex = (SKILL.parent / "hosts" / "codex.md").read_text()
    for text in (SKILL.read_text(), codex):
        assert "AskUserQuestion" not in text
        assert not re.search(r"`/af (?!`)", text)


def test__skill__codex__says_the_agent_has_no_sandbox_before_a_start() -> None:
    text = (SKILL.parent / "hosts" / "codex.md").read_text()
    before = text.split("## Before the first start", 1)[1].split("\n## ", 1)[0]

    assert "without a sandbox" in " ".join(before.split())
