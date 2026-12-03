"""Setup for every test, set before any test module imports numpy or scikit-learn."""

import os
import tempfile
from pathlib import Path

# Each test process and the hosts it spawns fit small models; with one OpenMP
# thread per process they stop competing for cores. The BLAS and OpenMP pools
# read this once, when first loaded, so it is set here, before the test modules
# under `core/` and `session/` load.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# The real Claude Code must never run from a test (it would use the login): a
# `claude` that refuses comes first on PATH. Session tests put their fake ahead.
_REFUSE = Path(tempfile.mkdtemp(prefix="autofit-tests-bin-"))
(_REFUSE / "claude").write_text(
    '#!/bin/sh\necho "the real claude must not run in tests" >&2\nexit 97\n'
)
(_REFUSE / "claude").chmod(0o755)
os.environ["PATH"] = f"{_REFUSE}:{os.environ['PATH']}"

# Without keys, a test that would reach the TabPFN API or an LLM provider fails
# instead of calling it. Test doubles under tests/ stand in for both.
for _key in (
    "TABPFN_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
):
    os.environ.pop(_key, None)
# `autofit doctor` checks a token against the API: here it gets no answer.
os.environ["TABPFN_CLIENT_API_URL"] = "http://127.0.0.1:9"
# Nor the tokens the Claude Code plugin and `autofit login` saved for this user.
os.environ["AUTOFIT_TOKEN_FILE"] = str(_REFUSE / "no_tabpfn_token")
os.environ["AUTOFIT_LOGIN_TOKEN_FILE"] = str(_REFUSE / "no_login_token")
# Models through the (faked) TabPFN API unless a test picks another backend.
for _key in (
    "AUTOFIT_BACKEND",
    "AUTOFIT_LOCAL_MODEL",
    "AUTOFIT_REMOTE_URL",
    "AUTOFIT_REMOTE_TOKEN",
):
    os.environ.pop(_key, None)
# `autofit doctor` runs as from a shell unless a test says it is the plugin's.
os.environ.pop("AUTOFIT_VIA_PLUGIN", None)
# Nor the user's own sessions: a test that names no session root gets an empty
# one, never `~/.autofit/sessions`, where a command could reach a running fit.
os.environ["AUTOFIT_SESSION_ROOT"] = str(_REFUSE / "sessions")
# Nor reports in the checkout: a session started with no report folder writes
# its report to `$CLAUDE_PROJECT_DIR`.
os.environ["CLAUDE_PROJECT_DIR"] = str(_REFUSE / "project")
(_REFUSE / "project").mkdir()
