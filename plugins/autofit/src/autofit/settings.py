"""Which TabPFN Autofit uses: the Prior Labs TabPFN API, or the user's own endpoint.

An endpoint is the TabPFN inference container, wherever it runs. They all take
the same request, so the setting is one address, of one of two kinds:

- `http`: `http(s)://host[:port]/path`, the URL its predictions go to (`/predict`
  when it names no path). The user's own container, an Azure AI Foundry
  deployment or any Azure ML online endpoint. Reached with
  `tabpfn_client.hosted`, with the endpoint's key as a Bearer token when it has
  one (`tabpfn_key`).
- `sagemaker`: `sagemaker://<region>/<endpoint-name>`, an AWS SageMaker endpoint.
  Reached with `tabpfn_client.sagemaker`, signed with the user's AWS credentials
  (`AWS_PROFILE`, SSO, a role): Autofit keeps no AWS secret.

The address comes from `AUTOFIT_TABPFN_URL`, else from `autofit configure` (in
Claude Code: `/af configure`), which keeps it in `CONFIG_FILE`; with neither,
Autofit uses the TabPFN API. A session keeps the TabPFN it started with
(`session/host.py` pins it in its processes' environment), so a change reaches
new sessions only. The key is read anew at each request, from
`AUTOFIT_TABPFN_KEY` or the key file beside `CONFIG_FILE`, and never kept in a
session or a saved model.

With an endpoint set, Autofit never calls the TabPFN API: no sign-in check, no
token budget, no server-side cross-validation, and no fallback when the endpoint
does not answer.

Standard library only, but for the check of a SageMaker endpoint, which imports
boto3: `autofit doctor` reads it on every Claude Code session start, without
paying for pandas, scikit-learn and the TabPFN client.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

# Autofit's own settings, readable by the user alone. `AUTOFIT_CONFIG_FILE` moves
# it (the tests point it at a temporary folder).
CONFIG_FILE = "~/.autofit/config.json"
# The endpoint's key, beside it and readable by the user alone: never in the
# settings `autofit configure --show` prints.
KEY_FILE_NAME = "tabpfn_key"

# The endpoint's address, ahead of the file: for CI and scripts, and how a session
# pins the TabPFN it started with in its processes. `API` there means the TabPFN
# API, whatever the file says.
URL_VARIABLE = "AUTOFIT_TABPFN_URL"
API = "api"
# The endpoint's key, ahead of the key file.
KEY_VARIABLE = "AUTOFIT_TABPFN_KEY"
# Which AWS profile signs for a SageMaker endpoint, over the saved one; neither:
# boto3's own choice (AWS_PROFILE, else the default).
PROFILE_VARIABLE = "AUTOFIT_AWS_PROFILE"

# The kinds of endpoint, as `TabPFN.kind` names them.
HTTP = "http"
SAGEMAKER = "sagemaker"
_SAGEMAKER_PREFIX = "sagemaker://"

# The model Autofit builds on, as an endpoint names it (`/health`'s
# `build.models`, a request's `model_version`).
SERVER_MODEL = "v4"
SERVER_MODEL_NAME = "TabPFN-4"

# The path an `http` address gets when it names none, and the health path beside
# it: the container's defaults. A SageMaker-shaped container serves `/ping`
# beside `/invocations`.
PREDICT_PATH = "/predict"
HEALTH_PATH = "/health"

# How long `check_server` waits for the health answer, and for the test
# prediction, which can wake a cold endpoint (an Azure deployment took 11 s).
_HEALTH_TIMEOUT_S = 5.0
_PROBE_TIMEOUT_S = 90.0

# The hosts of Azure AI Foundry and Azure ML online endpoints.
AZURE_HOSTS = (".inference.ml.azure.com", ".inference.ai.azure.com")

# AWS names, as SageMaker checks them.
_REGION = re.compile(r"^[a-z]{2}(-[a-z]+)+-\d+$")
_ENDPOINT_NAME = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$")

# How to change it, for messages: in Claude Code and in a shell.
CONFIGURE = "/af configure"
CONFIGURE_SHELL = "autofit configure"


def how_to_configure(flags: str = "") -> str:
    """How to change the setting, for messages: in a shell, and in Claude Code."""
    return f"`{CONFIGURE_SHELL}{flags}` (in Claude Code: {CONFIGURE})"


@dataclass(frozen=True)
class TabPFN:
    """The TabPFN Autofit uses, and where that was set.

    `url` is the endpoint's address (`normalize_url`), None for the TabPFN API.
    `source` is "variable" (`AUTOFIT_TABPFN_URL`), "file" (`autofit configure`)
    or "default" (nothing set: the TabPFN API).
    """

    url: str | None
    source: str

    @property
    def server(self) -> bool:
        """Whether it is an endpoint of the user's, not the TabPFN API."""
        return self.url is not None

    @property
    def kind(self) -> str:
        """`api`, `http` or `sagemaker`."""
        if self.url is None:
            return API
        return SAGEMAKER if self.url.startswith(_SAGEMAKER_PREFIX) else HTTP

    @property
    def sagemaker(self) -> tuple[str, str]:
        """A SageMaker endpoint's region and name.

        Raises:
            ValueError: If it is not a SageMaker endpoint.
        """
        if self.kind != SAGEMAKER:
            raise ValueError(f"{self.url} is not a SageMaker endpoint")
        return sagemaker_parts(str(self.url))


@dataclass(frozen=True)
class ServerCheck:
    """Whether Autofit can use an endpoint, and why.

    From what its health or a test prediction said.
    """

    ok: bool
    detail: str
    models: list[str] = field(default_factory=list)
    default_model: str | None = None
    devices: list[str] = field(default_factory=list)
    # The requests it takes at once, when its health says.
    max_concurrent_requests: int | None = None


def config_file() -> Path:
    """The settings file: `AUTOFIT_CONFIG_FILE`, else `CONFIG_FILE`."""
    return Path(os.environ.get("AUTOFIT_CONFIG_FILE") or CONFIG_FILE).expanduser()


def key_file() -> Path:
    """The key file, beside the settings file."""
    return config_file().with_name(KEY_FILE_NAME)


def normalize_url(text: str) -> str:
    """An endpoint's address as Autofit keeps it.

    `http(s)` keeps scheme, host, port and path, with `/predict` when the path
    is empty or is the health one: `gpu-box:8080` is
    `http://gpu-box:8080/predict`, and an Azure scoring URL stays as it is.
    `sagemaker://<region>/<endpoint-name>` names a SageMaker endpoint.

    Raises:
        ValueError: If it is empty, of another scheme, has no host, or carries a
            query, a fragment or a user name; or names no valid SageMaker region
            and endpoint.
    """
    raw = (text or "").strip()
    if not raw:
        raise ValueError("the TabPFN endpoint is empty")
    if raw.lower().startswith(_SAGEMAKER_PREFIX):
        region, name = sagemaker_parts(raw)
        return f"{_SAGEMAKER_PREFIX}{region}/{name}"
    if "://" not in raw:
        raw = f"http://{raw}"
    try:
        parts = urlsplit(raw)
        port = parts.port  # a port that is not a number raises here
    except ValueError as e:
        raise ValueError(f"{text!r} is not a URL: {e}") from None
    if parts.scheme not in ("http", "https"):
        raise ValueError(
            "the TabPFN endpoint must start with http://, https:// or "
            f"sagemaker://, not {text!r}"
        )
    if not parts.hostname:
        raise ValueError(f"{text!r} names no host")
    if parts.query or parts.fragment:
        raise ValueError(f"the TabPFN endpoint takes no query or fragment: {text!r}")
    if parts.username or parts.password:
        raise ValueError(
            "the TabPFN endpoint URL takes no user name or password: give its key "
            f"with {how_to_configure(' --tabpfn-key-stdin')}"
        )
    host = parts.hostname if ":" not in parts.hostname else f"[{parts.hostname}]"
    netloc = host if port is None else f"{host}:{port}"
    path = parts.path.rstrip("/") or PREDICT_PATH
    # The health address pasted for the scoring one.
    head, _, last = path.rpartition("/")
    if last.lower() in ("health", "ping"):
        path = f"{head}/{'invocations' if last.lower() == 'ping' else 'predict'}"
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def on_azure(url: str | None) -> bool:
    """Whether an endpoint's address is an Azure AI Foundry or Azure ML one."""
    return (urlsplit(url or "").hostname or "").endswith(AZURE_HOSTS)


def sagemaker_parts(text: str) -> tuple[str, str]:
    """The region and endpoint name of `sagemaker://<region>/<endpoint-name>`.

    Raises:
        ValueError: If either is missing or not a valid AWS name.
    """
    rest = text.strip()[len(_SAGEMAKER_PREFIX) :].strip("/")
    region, _, name = rest.partition("/")
    if not _REGION.match(region) or not _ENDPOINT_NAME.match(name):
        raise ValueError(
            f"{text!r} is not a SageMaker endpoint: write it "
            "sagemaker://<region>/<endpoint-name>, such as "
            "sagemaker://us-east-1/my-tabpfn-endpoint"
        )
    return region, name


def health_url(url: str) -> str:
    """The health URL beside an `http` endpoint's: its last path part replaced."""
    parts = urlsplit(url)
    head, _, last = parts.path.rpartition("/")
    health = "ping" if last == "invocations" else HEALTH_PATH.lstrip("/")
    return urlunsplit((parts.scheme, parts.netloc, f"{head}/{health}", "", ""))


def tabpfn() -> TabPFN:
    """The TabPFN Autofit uses now: `AUTOFIT_TABPFN_URL`, else the file, else the API.

    Raises:
        ValueError: If `AUTOFIT_TABPFN_URL` or the file holds an address that is
            not one (`normalize_url`): Autofit then uses neither, rather than the
            API.
    """
    variable = os.environ.get(URL_VARIABLE, "").strip()
    if variable:
        if variable.lower() == API:
            return TabPFN(None, "variable")
        try:
            return TabPFN(normalize_url(variable), "variable")
        except ValueError as e:
            raise ValueError(f"{URL_VARIABLE}: {e}") from None
    url = _read().get("tabpfn_url")
    if not url:
        return TabPFN(None, "default")
    try:
        return TabPFN(normalize_url(str(url)), "file")
    except ValueError as e:
        raise ValueError(f"{config_file()}: {e}") from None


def tabpfn_key() -> str | None:
    """The endpoint's key: `AUTOFIT_TABPFN_KEY`, else the key file; None without."""
    return key_source()[0]


def key_source() -> tuple[str | None, str | None]:
    """The endpoint's key and where it is set: "variable", "file", or neither."""
    variable = os.environ.get(KEY_VARIABLE, "").strip()
    if variable:
        return variable, "variable"
    try:
        key = key_file().read_text().strip()
    except OSError:
        return None, None
    return (key, "file") if key else (None, None)


def save_tabpfn_url(url: str | None) -> Path:
    """Keep the endpoint's address (normalized), or None for the API; the file."""
    settings = _read()
    if url is None:
        settings.pop("tabpfn_url", None)
    else:
        settings["tabpfn_url"] = normalize_url(url)
    return _write(settings)


def aws_profile() -> str | None:
    """The AWS profile for a SageMaker endpoint: `AUTOFIT_AWS_PROFILE`, else saved.

    None: boto3's own choice (AWS_PROFILE, else the default profile).
    """
    variable = os.environ.get(PROFILE_VARIABLE, "").strip()
    if variable:
        return variable
    saved = _read().get("aws_profile")
    return str(saved) if saved else None


def save_aws_profile(profile: str | None) -> Path:
    """Keep the AWS profile that signs for a SageMaker endpoint, or None; the file."""
    settings = _read()
    if profile:
        settings["aws_profile"] = profile
    else:
        settings.pop("aws_profile", None)
    return _write(settings)


def aws_session(region: str | None = None, profile: str | None = None) -> object:
    """A boto3 session signed by `profile`, else `aws_profile()`; "": boto3's own.

    Raises:
        botocore.exceptions.BotoCoreError: When the profile is not there.
    """
    import boto3

    chosen = aws_profile() if profile is None else profile
    return boto3.Session(profile_name=chosen or None, region_name=region)


def aws_info(profile: str | None = None) -> dict:
    """What the SageMaker steps of `/af configure` offer, and who AWS says you are.

    The profiles in the AWS config, the one `profile` names (else the one in use),
    the regions SageMaker runs in, the profile's default region, and its identity
    (account and ARN), or why there is none.
    """
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        return {"error": "boto3 is not installed: reinstall Autofit"}
    base = boto3.Session()
    chosen = profile or aws_profile() or os.environ.get("AWS_PROFILE") or None
    out: dict = {
        "profiles": sorted(base.available_profiles),
        "profile": chosen or "default",
        "saved_profile": _read().get("aws_profile"),
        "regions": base.get_available_regions("sagemaker"),
        "region": None,
        "identity": None,
        "error": None,
    }
    try:
        session = boto3.Session(profile_name=chosen)
        out["region"] = session.region_name
        if session.get_credentials() is None:
            out["error"] = (
                f"no AWS credentials for the profile {out['profile']}: sign in with "
                "`aws configure` or `aws sso login`"
            )
            return out
        quick = Config(connect_timeout=5, read_timeout=10, retries={"max_attempts": 1})
        sts = session.client(
            "sts", region_name=session.region_name or "us-east-1", config=quick
        )
        who = sts.get_caller_identity()
        out["identity"] = {"account": who.get("Account"), "arn": who.get("Arn")}
    except (BotoCoreError, ClientError) as e:
        code, message = _aws_error(e)
        out["error"] = f"{code}: {message}" if code != type(e).__name__ else message
    return out


def save_tabpfn_key(key: str | None) -> Path:
    """Keep the endpoint's key, readable by the user alone, or remove it; the file."""
    path = key_file()
    if not key:
        path.unlink(missing_ok=True)
        return path
    _write_private(path, key.strip() + "\n")
    return path


def pin_environment(url: str | None) -> dict[str, str]:
    """The environment entries that make a process use `url`, or the API for None.

    For a SageMaker endpoint, also the AWS profile that signs for it now.
    """
    pinned = {URL_VARIABLE: url or API}
    if url and url.startswith(_SAGEMAKER_PREFIX) and (profile := aws_profile()):
        pinned[PROFILE_VARIABLE] = profile
    return pinned


def check_server(
    url: str,
    *,
    key: str | None = None,
    use_saved_key: bool = True,
    aws_profile: str | None = None,
) -> ServerCheck:
    """Whether the endpoint at `url` (`normalize_url`) answers with TabPFN-4.

    An `http` endpoint is asked its health first, with its key: when the health
    names its models (`build.models`), that answers it, without running the
    model. When it does not (an older container, a platform that serves only the
    scoring path), a test prediction of a few rows does, as it does for a
    SageMaker endpoint, whose health only SageMaker reaches. The key is `key`,
    else the saved one unless not `use_saved_key`. A SageMaker endpoint is
    signed by `aws_profile`, else the one saved; "" is boto3's own choice.
    Follows no redirect.
    """
    try:
        url = normalize_url(url)
    except ValueError as e:
        return ServerCheck(False, str(e))
    if key is None and use_saved_key:
        key = tabpfn_key()
    if url.startswith(_SAGEMAKER_PREFIX):
        return _check_sagemaker(*sagemaker_parts(url), profile=aws_profile)
    health = _health(url, key)
    if health is not None:
        return health
    return _probe_http(url, key)


def probe_server(url: str) -> ServerCheck:
    """Whether the endpoint at `url` runs a test prediction, whatever its health says.

    With the saved key. For telling a broken endpoint from a request it refuses.
    """
    if url.startswith(_SAGEMAKER_PREFIX):
        return _check_sagemaker(*sagemaker_parts(url))
    return _probe_http(url, tabpfn_key())


def describe(t: TabPFN, *, plugin: bool = False) -> str:
    """The TabPFN in use and where it was set, for `doctor` and `configure --show`.

    `plugin`: said in Claude Code, where the setting is changed with `/af configure`.
    """
    if not t.server:
        if t.source == "variable":
            return f"the Prior Labs TabPFN API ({URL_VARIABLE}={API})"
        return "the Prior Labs TabPFN API"
    if t.source == "variable":
        where = f"set by {URL_VARIABLE}"
    else:
        where = f"set with {CONFIGURE if plugin else CONFIGURE_SHELL}"
    return f"{name_of(t)} ({where})"


def name_of(t: TabPFN) -> str:
    """The endpoint, as messages name it."""
    if t.kind == SAGEMAKER:
        region, name = t.sagemaker
        return f"your SageMaker endpoint {name} in {region}"
    return f"your TabPFN server at {t.url}"


# A few rows of two classes: what a test prediction sends. One estimator, so it
# takes a moment even on a small GPU.
_PROBE = {
    "task_config": {
        "task": "classification",
        "tabpfn_config": {"n_estimators": 1, "random_state": 0},
        "predict_params": {"output_type": "probas"},
    },
    "X_train": [[float(i), float(i % 3)] for i in range(12)],
    "y_train": [[i % 2] for i in range(12)],
    "X_test": [[0.5, 1.0], [7.5, 2.0]],
    "model_version": SERVER_MODEL,
    "tabpfn_systems": [],
}


def _health(url: str, key: str | None) -> ServerCheck | None:
    """The check from an `http` endpoint's health.

    None when a test prediction must tell.
    """
    target = health_url(url)
    try:
        status, body = _send(target, key, timeout_s=_HEALTH_TIMEOUT_S)
    except _NoAnswer as e:
        return ServerCheck(False, f"no answer from {url}: {e}")
    if status in (401, 403):
        return ServerCheck(False, _key_refused(url, key, status))
    if status in (404, 405):
        return None  # no health there: the scoring path may still answer
    if status != 200:
        return ServerCheck(False, f"{target} answered HTTP {status}")
    try:
        build = json.loads(body)["build"]
        if not isinstance(build["models"], list):
            raise TypeError("build.models is not a list")
        models = [str(m) for m in build["models"]]
        default = build.get("default_model")
        default = default if isinstance(default, str) else None
        devices = build.get("devices") or []
        devices = [str(d) for d in devices] if isinstance(devices, list) else []
        limit = build.get("max_concurrent_requests")
        limit = limit if isinstance(limit, int) and limit > 0 else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None  # an older container, or not one: a test prediction tells
    if SERVER_MODEL not in models:
        return ServerCheck(
            False,
            f"{url} has no {SERVER_MODEL_NAME} (it has {', '.join(models) or 'none'}): "
            f"Autofit needs {SERVER_MODEL_NAME}",
            models,
            default,
            devices,
            limit,
        )
    gpus = [d for d in devices if d.startswith("cuda")]
    on = f", {len(gpus)} GPU{'s' if len(gpus) != 1 else ''}" if gpus else ", no GPU"
    return ServerCheck(
        True,
        f"{SERVER_MODEL_NAME} available ({', '.join(models)}){on if devices else ''}",
        models,
        default,
        devices,
        limit,
    )


def _probe_http(url: str, key: str | None) -> ServerCheck:
    """The check from a test prediction to an `http` endpoint."""
    started = time.monotonic()
    try:
        status, body = _send(
            url, key, data=json.dumps(_PROBE).encode(), timeout_s=_PROBE_TIMEOUT_S
        )
    except _NoAnswer as e:
        return ServerCheck(False, f"no answer from {url}: {e}")
    if status in (401, 403):
        return ServerCheck(False, _key_refused(url, key, status))
    return _probe_answer(url, status, body, time.monotonic() - started)


def _check_sagemaker(
    region: str, name: str, *, profile: str | None = None
) -> ServerCheck:
    """The check of a SageMaker endpoint: its status, then a test prediction."""
    where = f"SageMaker endpoint {name} in {region}"
    try:
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        return ServerCheck(False, "boto3 is not installed: reinstall Autofit")
    try:
        session = aws_session(region, profile)
        credentials = session.get_credentials()
    except BotoCoreError as e:  # such as an AWS_PROFILE that is not there
        return ServerCheck(False, f"AWS cannot sign for the {where}: {e}")
    if credentials is None:
        return ServerCheck(
            False,
            f"no AWS credentials for the {where}: sign in to AWS (`aws configure`, "
            "`aws sso login`) or set AWS_PROFILE",
        )
    quick = Config(connect_timeout=5, read_timeout=10, retries={"max_attempts": 1})
    try:
        described = session.client("sagemaker", config=quick).describe_endpoint(
            EndpointName=name
        )
    except ClientError as e:
        code, message = _aws_error(e)
        if code == "ValidationException":
            return ServerCheck(False, f"there is no {where}: {message}")
        if code not in ("AccessDeniedException", "AccessDenied"):
            return ServerCheck(
                False, f"the {where} could not be read: {code}: {message}"
            )
        # Allowed to invoke but not to describe: the prediction tells.
    except BotoCoreError as e:
        return ServerCheck(False, f"no answer from AWS for the {where}: {e}")
    else:
        status = described.get("EndpointStatus")
        if status != "InService":
            reason = described.get("FailureReason")
            return ServerCheck(
                False, f"the {where} is {status}" + (f": {reason}" if reason else "")
            )
    runtime = session.client(
        "sagemaker-runtime",
        config=Config(
            connect_timeout=5,
            read_timeout=_PROBE_TIMEOUT_S,
            retries={"max_attempts": 1},
        ),
    )
    started = time.monotonic()
    try:
        answer = runtime.invoke_endpoint(
            EndpointName=name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(_PROBE).encode(),
        )
        body = answer["Body"].read()
    except ClientError as e:
        code, message = _aws_error(e)
        original = e.response.get("OriginalStatusCode")
        if code == "ModelError" and original:
            text = e.response.get("OriginalMessage") or message
            return _probe_answer(where, int(original), text.encode(), 0.0)
        return ServerCheck(
            False, f"the {where} refused a test prediction: {code}: {message}"
        )
    except BotoCoreError as e:
        return ServerCheck(False, f"no answer from the {where}: {e}")
    return _probe_answer(where, 200, body, time.monotonic() - started)


def _probe_answer(where: str, status: int, body: bytes, seconds: float) -> ServerCheck:
    """The check from a test prediction's answer."""
    try:
        answer = json.loads(body)
    except ValueError:
        answer = None
    if status == 200 and isinstance(answer, dict) and "prediction" in answer:
        return ServerCheck(
            True,
            f"{SERVER_MODEL_NAME} answered a test prediction in {seconds:.1f} s",
            [SERVER_MODEL],
        )
    if isinstance(answer, dict) and answer.get("message"):
        code = answer.get("error_code") or f"HTTP {status}"
        trace = answer.get("trace_id")
        text = f"{where} refused a test prediction ({code}): {answer['message']}"
        if code == "MODEL_VERSION_NOT_AVAILABLE" or "model_version" in str(
            answer["message"]
        ):
            text += f"; Autofit needs {SERVER_MODEL_NAME}"
        return ServerCheck(False, text + (f" (trace {trace})" if trace else ""))
    snippet = body.decode(errors="replace").strip().splitlines()
    return ServerCheck(
        False,
        f"{where} answered a test prediction with HTTP {status}"
        + (f": {snippet[0][:200]}" if snippet else ""),
    )


def _key_refused(url: str, key: str | None, status: int) -> str:
    """What a 401 or 403 means: the endpoint needs a key, or refused this one."""
    if key is None:
        return (
            f"{url} needs a key (HTTP {status}): give it with "
            f"{how_to_configure(' --tabpfn-url <URL> --tabpfn-key-stdin')}, or set "
            f"{KEY_VARIABLE}"
        )
    return f"{url} refused the key (HTTP {status}): check it, then set it again"


def _aws_error(e: Exception) -> tuple[str, str]:
    """An AWS error's code and message."""
    error = getattr(e, "response", {}).get("Error", {})
    return str(error.get("Code") or type(e).__name__), str(error.get("Message") or e)


class _NoAnswer(Exception):
    """The endpoint did not answer, or not in HTTP."""


def _send(
    url: str, key: str | None, *, data: bytes | None = None, timeout_s: float
) -> tuple[int, bytes]:
    """One GET (or POST of JSON `data`), with the key; the status and the body.

    Raises:
        _NoAnswer: When nothing answers in HTTP.
    """
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            return response.status, response.read(1_000_000)
    except urllib.error.HTTPError as e:
        return e.code, e.read(1_000_000)
    except (OSError, ValueError) as e:
        raise _NoAnswer(getattr(e, "reason", None) or e) from None
    except http.client.HTTPException as e:
        # Something that does not speak HTTP answered on that port.
        raise _NoAnswer(f"it does not answer HTTP: {e!r}") from None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect: an endpoint's answer is its own, not another's."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


# The environment's proxies and NO_PROXY apply, as they do to the predictions
# (`tabpfn_client.hosted` sends them with httpx, which reads the same variables).
_OPENER = urllib.request.build_opener(_NoRedirect)


def _read() -> dict:
    """The settings file's content; {} when there is none or it cannot be read."""
    try:
        settings = json.loads(config_file().read_text())
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def _write(settings: dict) -> Path:
    """Write the settings, readable by the user alone, whole or not at all."""
    path = config_file()
    _write_private(path, json.dumps(settings, indent=2) + "\n")
    return path


def _write_private(path: Path, text: str) -> None:
    """Write `text` to `path`, readable by the user alone, whole or not at all."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
