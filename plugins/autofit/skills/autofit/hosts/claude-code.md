# Autofit in Claude Code

What is particular to Claude Code. `SKILL.md` holds the workflow.

## Tools and commands

The tools are `mcp__plugin_autofit_autofit__*` from the plugin,
`mcp__autofit__*` when added by hand. The plugin puts its own `autofit` and
`autofit-python` first on PATH in your shell commands; use those, not
`~/.autofit/bin/autofit`, which belongs to the Claude Code session started last
and can be another install's.

If the `autofit` tools are missing altogether, the plugin is still installing
Autofit, which takes about a minute and connects the tools when it is done: tell
the user so. If they are still missing after that, ask the user to run `/mcp` and
reconnect `autofit`.

## Ask the user

A question call is one AskUserQuestion call. It shows questions and options as
plain text, not Markdown: backticks and `**` show as typed. The templates in
`SKILL.md` mark names with backticks; write those names without them.

Each question has two to four options; the user can always pick "Type something
else" and type. A step that needs more than four questions takes a second call
right after its first, with the same name. Give the options a label and a
description only: Claude Code rejects an option with a `preview`.

The setup summary must be in front of the user at the moment they decide, so it
goes inside the question, not only in a message before it (text before a tool
call can stay hidden behind the picker): the whole list in the question text,
under its first line and a blank line. Without AskUserQuestion, write the list as
your message and ask in its last line.

Never use AskUserQuestion for a decision on an experiment: on the card, `1` and
`2` in an empty prompt approve and skip, so a picker's `1` can do the opposite of
what the user meant.

## Sign in to TabPFN

1. Run `autofit login --start --json`. It returns at once with
   `verification_uri`, `user_code` and `browser_opened` (or `already: true` when
   a valid sign-in is there: go on).
2. Tell the user, in one short message and nothing else: their browser opened
   with the code filled in (or, when `browser_opened` is false, to open the link
   on any device), to check that the code matches and approve. Add one line: with
   an API key they can set `TABPFN_TOKEN` in the shell they start Claude Code
   from instead, and `/af login` signs in again any time.
3. Run `autofit login --finish --json` in the background. It ends once they
   approve, with the token saved, or says why not (denied, expired); then call
   `check_setup` again and go on with the setup. No restart is needed.

An endpoint's key: `/af configure key` takes it in a field of its own, never
through the chat. For a new endpoint, give the user the `key_command`
`configure_tabpfn` returns, as it is; where it gives none, pass on its `key_how`.

## Wait for the session

Never wait in the foreground. While the session is fitting and nothing waits for
the user, keep one waiting command running in the background (Bash with
run_in_background),

    autofit wait -s <session id> --timeout 600 --json

Read its output as text (Read or `cat`), never with `json.load`: Claude Code adds
a line such as `[exited with code 0]` after the JSON. The plugin's sidebar also
brings you back when an experiment starts waiting or the fit ends. If you cannot
run background commands, call `wait_for_session` with `timeout_s` of 120 and tell
the user how it is going between calls.

## What the user sees

You cannot see the user's layout. The Autofit sidebar shows only in the
fullscreen layout, in a window at least 110 columns wide; elsewhere the user has
the footer label, the approval card and `/af`, which prints the session. When
they ask why there is no sidebar, why it does not open, or how to set up Claude
Code for Autofit, ask them to type `/af doctor`: it checks the layout setting and
the window width as well as the setup, each with its fix.

The card shows an experiment's diff itself: show the diff in chat only when there
is no card or they ask. The sidebar has no field to type in: it tells the user to
steer Autofit through you, here in the chat. It shows neither a message's state
nor the agent's answer: your background wait returns each answer once
(`answers`), to one you passed on or one they typed with `/af steer`.

The sidebar shows the change in percent only, with plus for better whichever way
the metric points: an RMSE that fell by 10% shows as +10.0% there. When the user
asks why it differs from your numbers, say so.

The sidebar follows the session this conversation started or worked on, and the
same one after a resume. The user switches with `/autofit sessions` and
`/autofit watch <id>` (`/af` for short), or stops following with
`/autofit detach`; the session goes on in the background.

## Typed commands

When you name a typed command, use one of these, never a guess: `/af` opens the
sidebar (without one, it prints the session); `/af p` pauses or resumes; `/af a`
turns approval on or off; `/af 1` approves and `/af 2` skips the waiting
experiment; `/af stop`, `/af budget <n>`, `/af steer <text>`, `/af continue [n]`;
`/af doctor` checks the setup and the layout; `/af login` signs in to TabPFN;
`/af configure` says which TabPFN is in use, and
`/af configure key [azure|container] [url]` takes an endpoint's key. `/autofit`
is the long form of `/af`.
