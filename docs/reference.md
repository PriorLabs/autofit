# Autofit reference

Everything beyond the [README](../README.md): the command line, the MCP server,
the Python interface, how Autofit works, configuration and troubleshooting.

## Command line

The agent always runs in Claude Code, so Claude Code has to be installed and
logged in even when you drive Autofit from a shell.

```bash
uv tool install --exclude-newer "2 days" git+https://github.com/PriorLabs/autofit
autofit login     # or: export TABPFN_TOKEN=<an API key>
autofit doctor
autofit start churn.csv --target churn --context "Telco churn, one row per customer"
autofit status
autofit results
```

Every command returns right away; the run continues in its own process. Commands
act on the latest session unless you pass `-s ID`, and `--json` prints the data
only.

| Command | What it does |
| --- | --- |
| `autofit steer "Tenure is in months."` | Tell the agent a fact, a direction or an experiment to run next |
| `autofit log` | What the agent said and what you told it, with its answers |
| `autofit base 7` | Build the next experiments on experiment 7 |
| `autofit approval on` | Review each experiment: `autofit approve`, `autofit edit "..."` or `autofit skip` |
| `autofit pause` / `autofit resume` | Hold the next experiment |
| `autofit budget 30` | Total number of experiments |
| `autofit pin 7` / `autofit exclude 9` | Force an experiment into or out of the ensemble |
| `autofit single on` / `autofit single off` | Make the final model the best experiment alone, or the ensemble again |
| `autofit stop` | End the run with the best model so far |
| `autofit continue -n 5` | Run more experiments after the run ended |
| `autofit diff 7` / `autofit recap` | What experiment 7 changed; a summary of the session |
| `autofit predict new.csv` | Predict new rows with the final model |
| `autofit score test.csv` | Score Autofit and plain TabPFN on a labeled test set |
| `autofit sessions` | List all sessions |
| `autofit login` | Sign in to the TabPFN API in a browser on any device, and save the token in `~/.autofit/login_token`, readable by you only. `--no-browser` only prints the link and the code. A login token the API still accepts is kept; `--force` signs in again. `--start` prints the link and the code and returns, `--finish` then waits for the approval (`/af login` and Claude use them); `--status` says whether a token is there. Over SSH, and on Linux without a display, it never opens a browser. `TABPFN_TOKEN`, when set, is used before this one. In Claude Code, `/af login` does the same |
| `autofit doctor` | Check the setup |
| `autofit feedback -m "..."` | Zip the agent's conversation, the Claude Code conversation's messages and the Claude Code settings Autofit depends on, for a bug report; secrets, account details, your instructions files and other skills stay out; nothing is sent |

`autofit --help` lists the rest. Per session, `autofit start` takes `--model`,
`--effort`, `--max-iterations`, `--max-cost`, `--metric` and
`--experiment-timeout`. `--model` is `claude-opus-5-5` (default, or `opus`) or
`claude-fable-5-2` (`fable`); `--effort` is `low`, `medium`, `high` (default),
`xhigh` or `max`. `autofit continue` takes both too, for the rounds after.
`--metric-file churn_metric.py` scores with a metric of your own instead of
`--metric`: a Python file that defines `NAME`, `GREATER_IS_BETTER`, `DESCRIPTION`
and `score(y_true, y_pred, y_proba, y_train=None)`. A regression metric file may
also set `OUTPUT_TYPE = "median"` (default `"mean"`): the aggregation of TabPFN's
predicted distribution it is scored on. An experiment may try the other one.
The start is refused unless it
scores perfect predictions better than a constant guess on your target, and the
session keeps a locked copy of the file.

`--postprocess` adds a step fit on the out-of-fold predictions before the metric
scores them: `cut_points` with `--metric qwk` (quadratic weighted kappa on
whole-number grades) tunes where each grade starts, and `temperature` with
`--metric log_loss` tunes one temperature for the probabilities, and
`threshold` on two classes tunes where to call the second class for the
session's own metric: `accuracy`, `f1_macro`, or a `--metric-file` that scores
labels. Every
experiment and every blend the ensemble tries is scored after the step is fit on
its own out-of-fold predictions, so they are ranked as they will predict; the
final model fits it on its out-of-fold predictions, and `predict` and `score`
apply it (grades for `cut_points`). Every score is logged before the step
too (`score_raw`, `ensemble_score_raw` in `autofit status --json`). A metric
file can bring its own step:
`fit(y_true, y_pred, y_proba, y_train=None)` returning a state and
`transform(state, y_pred, y_proba)` returning the new `(y_pred, y_proba)`.

In Claude Code, `/autofit` (or `/af`) runs the same commands on the session you
are following, for example `/af pause`, `/af budget 30` or `/af stop`.
`/af doctor` runs `autofit doctor` and also checks the Claude Code settings the
sidebar needs: the fullscreen layout, saved with `/tui fullscreen`, and a window at
least 110 columns wide (144 for the sidebar to open by itself). Without them there
is no sidebar: the footer label and the approval card remain, and `/af` prints the
session with every experiment instead. The plugin runs these checks by itself at
the start of each session. Something that stops Autofit (no login, a failed
install) gets a line under the prompt every session until it is fixed. Without a
TabPFN sign-in the line says `not signed in to TabPFN: type /af login`; `/af login`
puts the code there while it waits for your approval, and the line clears once
you are signed in, however you signed in. So
does a layout or window without the sidebar; a fullscreen layout that is not saved
is named once after each install or update. The line goes away for the session
when you run `/af doctor`.

## MCP

`autofit-mcp` is a stdio MCP server with the same commands as tools
(`start_session`, `session_status`, `steer_session`, `predict`, ...):

```bash
claude mcp add autofit -- autofit-mcp
```

## Python

```python
from autofit.core import Autofit

model = Autofit(max_iterations=20).fit(X, y, context="Telco churn, one row each")
model.predict_proba(X_new)
```

This runs the loop in your own process, without a background session.

## How it works

- **Agent.** Claude Code runs headless as the agent (`claude-opus-5-5` by
  default, or `claude-fable-5-2`), without your settings, plugins or MCP
  servers. Your
  messages to it carry a code only Autofit knows, so text in your data cannot
  pose as you.
- **Sessions.** Each run is a background process that keeps going when you close
  Claude Code. Its files are in `~/.autofit/sessions`.
- **Cross-validation.** 8 shuffled folds by default, stratified for
  classification. Change this with `--cv-folds`, `--cv-repeats` or
  `--single-fold`, or put a `fold` column in the CSV to define the folds
  yourself (rows with a negative value only train). The folds are fixed once the
  baseline is scored.
- **Leaky columns.** `--drop COLUMN` removes a column before anything runs,
  including the baseline. Use it for columns recorded after the outcome.
- **Features from one row.** A feature of a row may use that row and what a
  step learned from the training rows, not the other rows predicted with it
  (per-group counts or means taken at predict time): such an experiment fails,
  as one row at a time would get other features than cross-validation scored.
  With `--test-set test.csv`, a fixed test set (a competition's test file),
  the steps may also learn from the rows to predict, without their target
  (`autofit.core.unlabeled_rows()` in `fit()`): each fold's validation rows
  in cross-validation, so the score shows whether it helps, and the test set in
  the final model.
- **Lookup tables.** `--table orders=orders.csv` adds a table whose rows join to
  the main table's rows by a key, such as each customer's orders. The agent
  writes the join and the features built from it, and they run inside each fold.
  The baseline uses the main table alone. `autofit predict` and `autofit score`
  use the tables from the fit, or newer versions of all of them with `--table`.
- **Large predictions.** Through Claude, a file of a million cells (rows times
  columns) or more is predicted in a process of its own, which keeps running
  past the time a tool call may take; `autofit status` shows its progress under
  `use`, and `autofit wait` returns when it ends (`woke` is `predicted`). A new
  prediction or score waits until it has ended.
- **Comparing sessions.** Scores from two sessions are shown side by side only
  when they used the same rows, target, metric, folds and lookup tables.

## The report and the live page

When a fit ends, Autofit writes `autofit-report-<session>.html` to the folder the
session was started from, and the same page plus `report_facts.json` into the
session folder.

- **Numbers.** Every number, percent and chart comes from `report_facts.json`,
  which Autofit computes from the session's records and the saved out-of-fold
  predictions. Code changes are diffs against the script each experiment started
  from, as on the approval card.
- **Text.** The page is written first with template sentences. Once the model
  is saved, one call to `claude-sonnet-5-5` writes the summary and groups the
  experiments by idea, from the facts (scores, counts, the agent's
  descriptions, the kind of each error; no rows). The text is checked before it
  replaces the template: every number in it must be in the facts with the same
  sign and unit, no word may judge a difference, and every experiment sits in
  exactly one group. A text that fails gets one more try, within two minutes
  in all; then the template stays. The page says which. A stopped session keeps
  the template. `autofit start --report-model none` (or `report_model="none"` in
  `start_session`, `Autofit(report_model=None)` in Python) skips the call.
- **The final model.** The report describes the model Autofit saved, as the fit
  records it in `final_model.json`, with the user's exclusions applied.

While the session runs, the host keeps `autofit-live-<session>.html` in the same
folder: the scores so far, the newest experiments first, what runs and what
waits. It reloads itself every 5 seconds and only shows; the controls stay in
Claude Code and the CLI.

The sidebar and the live page show what the agent's Claude use has cost. While a
fit runs, that is an estimate marked with `~`. It comes out low, because Claude
Code reports most of the agent's output only when its turn ends, and the
spending cap (`--max-cost`) checks this estimate, so a run can pass the cap
before it stops. Once the round ends, the figure is Claude Code's own. With a
claude.ai login (Pro, Max, Team, Enterprise) that figure is the use at API
prices: the plan counts it toward its usage limits instead of billing it. The
sidebar also shows the time per experiment and the time the budget left takes,
measured from the agent's experiments so far, and the TabPFN tokens the account
has left. `autofit status --json` has them as `pace` and `tabpfn_left`.

`autofit wait` returns when an experiment waits for a decision, the session is
paused, the fit ends, an experiment sets a new best, or `--every` more
experiments have finished (default 3). With `--every 0` it returns only for a
decision, a pause or the end.
`woke` says why and `since` lists what finished while it waited. The fitted
model's path is `model_path` in `autofit status --json` and `autofit results`.

## Configuration

| Setting | Meaning |
| --- | --- |
| `TABPFN_TOKEN` | A TabPFN API key, used before the token `autofit login` saved. For Claude Code, set it in the shell you start Claude Code from; a change takes a restart |
| `ANTHROPIC_API_KEY` | Optional. Without it the agent uses your Claude Code login |
| `AUTOFIT_SESSION_ROOT` | Where sessions are stored (default `~/.autofit/sessions`) |
| `AUTOFIT_BASH_TIMEOUT_SECONDS` | Time limit for one agent command (default 3600) |
| `AUTOFIT_SERVER_CV` | Set to `0` to score each fold with separate API calls instead of one job per experiment |
| `AUTOFIT_FOLD_WORKERS` | Folds fitted at once when each fold makes its own API calls (default 8, 1 with `AUTOFIT_BACKEND=local`; fewer on large tables) |
| `AUTOFIT_BACKEND` | Where the models run: `api` (default, TabPFN-4 through the TabPFN API), `local` or `remote` (open-weights TabPFN, see below) |
| `AUTOFIT_LOCAL_MODEL` | The open-weights version for `local` (default `v3.5`; any version the `tabpfn` package knows) |
| `AUTOFIT_REMOTE_URL`, `AUTOFIT_REMOTE_TOKEN` | The `autofit-serve` server for `remote`, and its shared secret |

### Open-weights models: on this machine or on a GPU server

By default every model is TabPFN-4 through the TabPFN API. With `AUTOFIT_BACKEND`
the experiments use an open-weights TabPFN from the
[`tabpfn` package](https://github.com/PriorLabs/TabPFN) instead (TabPFN-3.5 by
default), under its own licence, which the package asks you to accept once. No
TabPFN API token is needed, no tokens are counted, and the rows stay on your
machines. Scores are not comparable with sessions on TabPFN-4.

- `local`: the model runs in Autofit's own process, on CUDA, Apple MPS or the
  CPU. Install the package into Autofit's environment
  (`uv pip install "autofit[open-weights]"`, or `uv pip install tabpfn`). Folds
  run one at a time (`AUTOFIT_FOLD_WORKERS` changes it).
- `remote`: the model runs on a GPU server with `autofit-serve`, and Autofit, its
  agent and your data stay where you start the session. Each prediction sends
  the fold's training rows and the rows to predict (float arrays, no pickles);
  the server fits, predicts and keeps nothing. Requests run one at a time per
  server.

```bash
# On the GPU machine (installed with the `open-weights` extra)
export AUTOFIT_REMOTE_TOKEN=$(openssl rand -hex 32)
autofit-serve --port 8765 --model v3.5

# Where Autofit runs; set it in the shell you start Claude Code from
export AUTOFIT_BACKEND=remote
export AUTOFIT_REMOTE_URL=http://gpu-host:8765   # or an SSH tunnel to it
export AUTOFIT_REMOTE_TOKEN=<the same secret>
```

On a SLURM or Kubernetes cluster, `autofit-cluster` starts the server as a job,
connects to it and prints the variables (`deploy/README.md`):

```bash
autofit-cluster up slurm --ssh hpc --partition gpu --setup 'conda activate autofit-serve'
eval "$(autofit-cluster env)"
autofit-cluster down
```

Without a token the server listens on 127.0.0.1 only; reach it through an SSH
tunnel (`ssh -N -L 8765:<node>:8765 <login-host>`). `/af doctor` checks that
the backend is set up.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| "No TabPFN API token" | In Claude Code, type `/af login` (or ask Claude to sign you in), without a restart. In a shell or from Python, run `autofit login`. Or set `TABPFN_TOKEN` to an API key from [platform.priorlabs.ai](https://platform.priorlabs.ai/account/api-keys) |
| "TabPFN API token not valid", "TabPFN sign-in expired" | A sign-in lasts 30 days, and newer sign-ins can end it sooner: type `/af login` (or `autofit login` in a shell) again, without a restart; running sessions take the new token. If `TABPFN_TOKEN` is set, it comes first: replace it with a valid API key or unset it, then restart Claude Code |
| No `autofit` tools in Claude | The first install takes about a minute, and the line under the prompt says when it is done. If the tools are still missing after that, run `/mcp` and reconnect `autofit`. A failed install leaves `setup.log` in `~/.claude/plugins/data/autofit-*/installs/*/` |
| "uv ... cannot install Autofit" | Run `uv self update`, or update uv the way you installed it, then restart Claude Code. Autofit needs uv 0.11 or newer |
| "Claude Code is not logged in" | Run `claude auth login` or set `ANTHROPIC_API_KEY` |
| `autofit: command not found` | Use `~/.autofit/bin/autofit` or add `~/.autofit/bin` to your PATH. It is the `autofit` of the Claude Code session started last; inside Claude Code each plugin folder runs its own install |
| No sidebar, or it does not open | Run `/af doctor`. Usually: `/tui fullscreen`, in a window at least 110 columns wide; the sidebar opens by itself from 144 columns, or type `/af` |

## Development

To work on the plugin, load it from your checkout:

```bash
claude --plugin-dir /path/to/autofit
```

| Path | Contents |
| --- | --- |
| `src/autofit/core` | The Autofit loop: agent, evaluation, ensemble, TabPFN API calls |
| `src/autofit/session` | Background host, CLI and MCP server |
| `hooks/`, `skills/`, `.claude-plugin/`, `.mcp.json` | The Claude Code plugin |
| `tests/` | Python tests (no keys needed) and the plugin's UI tests in `tests/mod` |

```bash
uv run pytest -n 4 tests      # Python tests
claude plugin test .          # plugin UI tests
claude plugin validate .      # plugin manifests
```

CI runs all three, plus Ruff, with the Python tests on Linux and macOS and on
Python 3.11 and 3.13. Claude Code writes the plugin API's types
to `.claude-plugin/types/` (ignored by git) the first time it loads the plugin;
`tsconfig.json` and your editor need them, so run `claude --plugin-dir .` once
after cloning.

The tests fake Claude and the TabPFN API. To try Autofit live, the way a user
does, ask Claude Code in this repository for `/autofit-qa` (`smoke`, `full`,
scenario names, or a test described in your own words). It starts a clean Claude
Code per scenario in a pane of your terminal tool (Rex, Herdr, tmux or another),
acts as the user through the scenarios in `qa/scenarios`, and writes a report
that compares each check with earlier runs. It needs a Claude Code login and a
TabPFN token and uses both for real, so it costs money; CI does not run it.
`qa/README.md` covers the cost, the permission modes and how to write a
scenario.
