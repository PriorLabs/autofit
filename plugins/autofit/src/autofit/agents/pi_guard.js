/**
 * Loaded into the Pi that writes Autofit's experiments (`pi.py`), with nothing else.
 *
 * It is what Autofit's two hooks are in Claude Code:
 *
 * - before a bash call, a timeout: Pi's bash has none by default, so a stuck
 *   command would hold the run. An experiment (`python run.py ...`) gets the
 *   hour it may take, any other command the short cap. As `bash_hook.py`, any
 *   mention of the runner counts.
 * - after a tool call, the messages the user sent meanwhile: `steer_hook.py`
 *   takes them from the loop's inbox, and they go to the agent with the result.
 *
 * Its settings come in AUTOFIT_PI_GUARD, as JSON.
 */
import { execFile } from "node:child_process";
import { readdirSync } from "node:fs";
import { promisify } from "node:util";

const run = promisify(execFile);

export default function (pi) {
  const guard = JSON.parse(process.env.AUTOFIT_PI_GUARD);
  const runner = new RegExp(guard.runner);

  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash") return;
    const experiment = runner.test(event.input.command);
    const most = experiment ? guard.experimentSeconds : guard.commandSeconds;
    // An experiment's own shorter timeout is not kept: it would cut its folds off.
    event.input.timeout = experiment ? most : Math.min(event.input.timeout || most, most);
  });

  pi.on("tool_result", async (event) => {
    // Python starts only when something waits.
    if (!readdirSync(guard.inbox).some((name) => name.endsWith(".txt"))) return;
    const { stdout } = await run(guard.python, [guard.steerHook, guard.inbox, process.env[guard.codeEnv]]);
    if (!stdout.trim()) return; // a parallel call took them
    const text = JSON.parse(stdout).hookSpecificOutput.additionalContext;
    return { content: [...event.content, { type: "text", text: `\n\n${text}` }] };
  });
}
