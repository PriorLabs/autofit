#!/bin/sh
# Installs Autofit when it has to, then starts its MCP server, for Codex.
#
# Codex starts this in the plugin's folder (`cwd` in codex.mcp.json), with only the
# environment variables that file names. It runs a plugin's hooks only once the user
# has trusted them, so the install is here, not in a session-start hook: about a
# minute the first time and after an update, which `startup_timeout_sec` allows for.
# The install goes to ~/.autofit/codex, laid out as hooks/install.sh says. When it
# fails, why goes to standard error (uv's own output to setup.log in the install).

root="$(cd "$(dirname "$0")/.." && pwd -P)" || exit 1
data="$HOME/.autofit/codex"
export AUTOFIT_PLUGIN_HOST=codex

# Their readers take a relative path from the server's folder, which is no folder of
# the user's here: refused, or their settings would be missed without a word.
for name in AUTOFIT_CONFIG_FILE AUTOFIT_SESSION_ROOT AUTOFIT_LOGIN_TOKEN_FILE; do
    eval "value=\${$name:-/}"
    case "$value" in
    /* | "~/"*) ;;
    *) echo "$name must be an absolute path in Codex, not $value" >&2 && exit 1 ;;
    esac
done

# The Codex app starts without the PATH of the user's shell: where uv, Codex and
# Claude Code install themselves comes after what is there.
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin"

mkdir -p "$data" && chmod 700 "$HOME/.autofit"
. "$root/hooks/install.sh"
AUTOFIT_INSTALL_KEY="$(content_key)"
. "$root/hooks/install.sh"
# Standard output is the server's own: what the setup says goes to standard error.
AUTOFIT_INSTALL_KEY="$AUTOFIT_INSTALL_KEY" CLAUDE_PLUGIN_ROOT="$root" \
    CLAUDE_PLUGIN_DATA="$data" sh "$root/hooks/session_start.sh" </dev/null >&2
# Without a current install, the setup has said why.
{ [ -x "$venv/bin/autofit-mcp" ] && ! outdated; } || exit 1
# Codex removes the plugin's folder on an update: nothing may still work in it.
cd "$data" && exec "$venv/bin/autofit-mcp"
