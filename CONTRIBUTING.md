# Contributing

Thanks for helping with Autofit. Bug reports, ideas and pull requests are welcome.

## Issues

Open an [issue](https://github.com/PriorLabs/autofit/issues) with what you did,
what you expected and what happened, plus the output of `/af doctor` (or
`autofit doctor`). The feedback zip (`/af feedback`) holds the conversations,
including rows of your data. Before you share it, publicly or privately, make
sure it holds nothing you are not comfortable sharing.

Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## Pull requests

For anything larger than a small fix, open an issue first so we can agree on the
approach.

## Development

To work on the plugin, load it from your checkout:

```bash
claude --plugin-dir /path/to/autofit
```

Run `claude --plugin-dir .` once after cloning: the first time Claude Code loads
the plugin, it writes the plugin API's types to `.claude-plugin/types/` (ignored
by git), which `tsconfig.json` and your editor need.

| Path | Contents |
| --- | --- |
| `src/autofit/core` | The Autofit loop: agent, evaluation, ensemble, TabPFN API calls |
| `src/autofit/session` | Background host, CLI and MCP server |
| `hooks/`, `skills/`, `.claude-plugin/`, `.mcp.json` | The Claude Code plugin |
| `tests/` | Python tests and the plugin's UI tests in `tests/mod` |
| `qa/` | Live test scenarios for `/autofit-qa` |

Before you open a pull request:

```bash
uv run ruff check .
uv run ruff format .
uv run pytest -n 4 tests
claude plugin test .        # when you change hooks/register.ts
claude plugin validate .    # when you change the plugin's manifests
uv run --only-group zizmor zizmor .github  # when you change .github/
```

CI runs the same checks, with the Python tests on Linux and macOS and on
Python 3.11 and 3.13. Without `GH_TOKEN`, zizmor skips its online audits (for
example, that each pinned SHA belongs to its action's repository); CI runs them
with its read-only token. The tests fake Claude and the TabPFN API, so they need
no keys.

To try Autofit live, the way a user does, ask Claude Code in this repository for
`/autofit-qa` (`smoke`, `full`, scenario names, or a test described in your own
words). It starts a clean Claude Code per scenario in a pane of your terminal
tool (Rex, Herdr, tmux or another), acts as the user through the scenarios in
`qa/scenarios`, and writes a report that compares each check with earlier runs.
It needs a Claude Code login and a TabPFN token and uses both for real, so it
costs money; it is optional and CI does not run it. `qa/README.md` covers the
cost, the permission modes and how to write a scenario.

Leave `uv.lock` alone unless your change needs a new dependency; maintainers
update the lock.

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
