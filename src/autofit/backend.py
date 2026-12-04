"""Where the TabPFN models of Autofit's experiments run.

`AUTOFIT_BACKEND` picks it, for the whole process and the experiments it starts:

- `api` (the default): TabPFN-4 through the TabPFN API.
- `local`: an open-weights TabPFN on this machine (CUDA, Apple MPS or CPU), with
  the `tabpfn` package installed next to Autofit. `AUTOFIT_LOCAL_MODEL` names the
  version (`v3.5` by default; any `tabpfn.constants.ModelVersion`).
- `remote`: the same open-weights model on a GPU server that runs `autofit-serve`
  (`autofit.serve`), at `AUTOFIT_REMOTE_URL`, with the shared secret
  `AUTOFIT_REMOTE_TOKEN`. The server decides the model version.

The TabPFN API's token checks, token budget and server-side cross-validation
apply to `api` only. The open-weights models come under their own licence,
accepted once with the `tabpfn` package.
"""

from __future__ import annotations

import os

API = "api"
LOCAL = "local"
REMOTE = "remote"
BACKENDS = (API, LOCAL, REMOTE)
DEFAULT_LOCAL_MODEL = "v3.5"


def name() -> str:
    """The backend `AUTOFIT_BACKEND` names; `api` when unset.

    Raises:
        ValueError: If it names none of `BACKENDS`.
    """
    value = os.environ.get("AUTOFIT_BACKEND", "").strip().lower() or API
    if value not in BACKENDS:
        raise ValueError(
            f"AUTOFIT_BACKEND={value!r} is not one of {', '.join(BACKENDS)}"
        )
    return value


def is_api() -> bool:
    """Whether the models run through the TabPFN API (the default)."""
    return name() == API


def local_model() -> str:
    """The open-weights version the `local` backend loads (`AUTOFIT_LOCAL_MODEL`)."""
    return os.environ.get("AUTOFIT_LOCAL_MODEL", "").strip() or DEFAULT_LOCAL_MODEL


def remote_url() -> str:
    """The `autofit-serve` address of the `remote` backend.

    Raises:
        ValueError: If `AUTOFIT_REMOTE_URL` is not set.
    """
    url = os.environ.get("AUTOFIT_REMOTE_URL", "").strip().rstrip("/")
    if not url:
        raise ValueError(
            "AUTOFIT_BACKEND=remote needs AUTOFIT_REMOTE_URL, the address of an "
            "`autofit-serve` server (for example http://localhost:8765)"
        )
    return url


def remote_token() -> str | None:
    """The shared secret `autofit-serve` expects (`AUTOFIT_REMOTE_TOKEN`)."""
    return os.environ.get("AUTOFIT_REMOTE_TOKEN", "").strip() or None


def remote_model() -> str:
    """The model version the `autofit-serve` server loaded (its health check).

    Raises:
        RuntimeError: If the server does not answer with it.
    """
    import httpx

    token = remote_token()
    response = httpx.get(
        f"{remote_url()}/v1/health",
        headers={"Authorization": f"Bearer {token}"} if token else {},
        timeout=10.0,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"autofit-serve at {remote_url()} answered {response.status_code}"
        )
    return response.json()["model"]


def describe() -> str:
    """One line on where the models run, for the setup check."""
    backend = name()
    if backend == LOCAL:
        return f"TabPFN {local_model()} (open weights) on this machine"
    if backend == REMOTE:
        return f"open-weights TabPFN on the autofit-serve server at {remote_url()}"
    return "TabPFN-4 through the TabPFN API"


def problem() -> str | None:
    """What keeps the backend from running, with the fix; None when it can run.

    `local` needs the `tabpfn` package and a version it knows; `remote` needs an
    `autofit-serve` that answers its health check with the token.
    """
    try:
        backend = name()
        if backend == LOCAL:
            return _local_problem()
        if backend == REMOTE:
            return _remote_problem()
    except ValueError as e:
        return str(e)
    return None


def _local_problem() -> str | None:
    import importlib.util

    if importlib.util.find_spec("tabpfn") is None:
        return (
            "AUTOFIT_BACKEND=local needs the `tabpfn` package next to Autofit: "
            "install it into Autofit's environment (`uv pip install tabpfn`)."
        )
    from tabpfn.constants import ModelVersion

    known = [v.value for v in ModelVersion]
    if local_model() not in known:
        return f"AUTOFIT_LOCAL_MODEL={local_model()!r} is not one of {', '.join(known)}"
    return None


def _remote_problem() -> str | None:
    import httpx

    url = remote_url()
    token = remote_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = httpx.get(f"{url}/v1/health", headers=headers, timeout=10.0)
    except httpx.HTTPError as e:
        return (
            f"autofit-serve at {url} did not answer ({e}): start it, or fix "
            "AUTOFIT_REMOTE_URL"
        )
    if response.status_code == 401:
        return f"autofit-serve at {url} refused AUTOFIT_REMOTE_TOKEN"
    if response.status_code != 200:
        return f"autofit-serve at {url} answered {response.status_code}"
    return None
