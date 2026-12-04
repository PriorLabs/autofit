#!/bin/sh
# Autofit's setup for the mod (hooks/register.ts), when it finds this plugin folder
# without its install: right after `/plugin install` and `/reload-plugins`, where no
# session starts and the session-start hook does not run, or at a launch while
# that hook still installs.
#
#   CLAUDE_PLUGIN_ROOT=... CLAUDE_PLUGIN_DATA=... setup.sh [--check]
#
# Runs the session-start setup (hooks/session_start.sh), which waits for a setup
# already installing, and prints `{"ready": true}` once this folder has an install
# that works, else `{"ready": false}` (its setup log says why): a rebuild that
# failed keeps the install before, and the server runs from that one. `--check`
# only looks, and is ready only once the install is current, so that the mod
# runs the setup when the folder changed.

root="${CLAUDE_PLUGIN_ROOT:?plugin root}"
data="${CLAUDE_PLUGIN_DATA:?plugin data folder}"
. "$(dirname "$0")/install.sh"

if [ "${1:-}" = --check ]; then
    ready() { ! outdated && ! installing; }
else
    AUTOFIT_SETUP_BY=mod sh "$(dirname "$0")/session_start.sh" </dev/null >/dev/null
    ready() { usable && ! installing; }
fi
if ready; then echo '{"ready": true}'; else echo '{"ready": false}'; fi
