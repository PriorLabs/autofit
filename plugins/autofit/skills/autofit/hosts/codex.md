# Autofit in Codex

What is particular to Codex. `SKILL.md` holds the workflow.

## Tools and commands

Use the tools of the `autofit` MCP server for everything they cover. They run
outside Codex's sandbox; a shell command does not, so there `autofit login` has no
network and `~/.autofit` cannot be written. For the few things that need a shell
(a look at the data, a check of a metric file), use the Python with pandas at
`check_setup`'s `autofit_python`: put that path where `SKILL.md` names
`autofit-python`.

What only the `autofit` command does, such as `autofit configure --agent` (the agent
of every new session), the user runs in a terminal of their own. It is not on their
PATH: write it as `~/.autofit/bin/autofit`, also where a message says `autofit`.

Give every file to the tools as an absolute path.

If the `autofit` tools are missing, the plugin is still installing Autofit, which
takes about a minute after the first start or an update: tell the user so, and to
start a new conversation once it is done. If they are still missing then, read the
newest `~/.autofit/codex/installs/*/setup.log`, which says why the install failed
(without one, `uv` is probably missing: check `uv --version`), and ask the user to
run `/mcp`.

## Ask the user

There is no picker: a question call is one chat message that holds the questions
of its step, and you end your turn there. Number the questions when there are
several, and give each question's options as a short list with letters, your
default first, marked "(Recommended)", so the user can answer "1a, 2b" or in their
own words. Never take silence or an unclear answer as the default for a question
about the data, and never answer for them. Markdown is fine.

Ask one step at a time and wait for the answer. The setup summary is a message of
its own, with the question whether to start in its last line.

## Sign in to TabPFN

1. Call `sign_in_to_tabpfn`. It opens the browser where it can and returns
   `verification_uri_complete`, `user_code` and `browser_opened` (or
   `already: true` when a valid sign-in is there: go on).
2. Tell the user, in one short message: their browser opened with the code filled
   in (or, when `browser_opened` is false, to open the link on any device), the
   link and the code, to check that the code matches and approve. Add one line:
   with an API key they can set `TABPFN_TOKEN` in the shell they start Codex from
   instead.
3. In the same turn, call `sign_in_to_tabpfn` with `finish` true. It returns once
   they approve, or after a minute with `waiting: true`: call it again, up to
   about five times, then ask the user to say when they have approved. Then call
   `check_setup` again and go on with the setup. No restart is needed.

An endpoint's key: pass on `configure_tabpfn`'s `key_how`. The user runs that
command in a terminal of their own, never through you.

## Before the first start

Say in the setup summary that Autofit's agent is a separate process, of Codex or
Claude Code (name the one of the model they chose, else `default_agent`), that runs
commands without asking and without a sandbox, whatever sandbox and approval
settings this conversation has.

## Wait for the session

Nothing wakes you once your turn has ended, so follow the session within the turn:
call `wait_for_session` with `timeout_s` of 120, tell the user what is new, and
call it again while it is still working. The user can write in between; answer
them, then go on waiting. End the turn when something waits for the user (an
experiment, a question, a pause), when the fit ends, or when they ask you to stop
following it. Then say that the session goes on in the background and that they
can ask you for its state at any time.

## What the user sees

There is no sidebar, approval card or typed `/af` command. The user has this chat
and the live page: give its path in the message that ends your first turn after the
start (what you wrote earlier in the turn is folded away then), and again when they
ask how to follow the run. Write the path itself, in backticks: the terminal does
not show where a link goes. They pause, steer, approve and stop by telling you.

Codex may ask the user to allow a tool that spends, sends data or instructs the
agent, such as `start_session`, `decide_experiment` or `steer_session`, after they
already said yes to you. If they
wonder, "Allow for this session" stops it for that tool.

When an experiment waits for a decision, show what it changes and the diff
(`changes`) in chat, shortened to the lines that matter when it is long.

`export_feedback` packs the Autofit agent's conversation of the session, not this
Codex conversation: say so, and offer to put what the user tells you in `message`.
