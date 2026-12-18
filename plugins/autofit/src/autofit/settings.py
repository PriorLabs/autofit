"""Which TabPFN Autofit uses: the Prior Labs TabPFN API, or the user's own endpoint.

An endpoint runs on one of three platforms, each reached through its own
`tabpfn_client` module (`autofit.core.endpoints`):

- `container`: a TabPFN container reached over HTTP (`tabpfn_client.hosted`);
- `azure`: an Azure AI Foundry / Azure ML deployment (`tabpfn_client.foundry`);
- `sagemaker`: an AWS SageMaker endpoint (`tabpfn_client.sagemaker`).

Where the choice comes from, first match wins:

1. `PIN_VARIABLE`: the whole choice, as JSON, that a session pins for the
   processes it starts (`pin`), so a later change does not reach it;
2. `AUTOFIT_TABPFN_URL` (a URL, `sagemaker://<region>/<name>` or `api`), with
   `AUTOFIT_TABPFN_PLATFORM` (`container` unless `azure`), and for SageMaker
   `AUTOFIT_AWS_PROFILE` and `AUTOFIT_TABPFN_S3` (async inference);
3. the settings file `autofit configure` writes (`~/.autofit/config.json`);
4. nothing set: the TabPFN API.

A settings file that is there but cannot be read raises `SettingsError` rather
than fall back to the API: an organization that set an endpoint so rows stay
in-house must not send them to the API by accident.

An endpoint's key is `AUTOFIT_TABPFN_KEY`, else the one saved for the endpoint's
origin (scheme, host and port) in a file readable by the user alone: a key is
only ever sent to the origin it was saved for.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

CONFIG_FILE = "~/.autofit/config.json"
KEY_FILE_NAME = "tabpfn_keys.json"

URL_VARIABLE = "AUTOFIT_TABPFN_URL"
PLATFORM_VARIABLE = "AUTOFIT_TABPFN_PLATFORM"
KEY_VARIABLE = "AUTOFIT_TABPFN_KEY"
PROFILE_VARIABLE = "AUTOFIT_AWS_PROFILE"
S3_VARIABLE = "AUTOFIT_TABPFN_S3"
CONCURRENCY_VARIABLE = "AUTOFIT_TABPFN_CONCURRENCY"
# Set by a session for the processes it starts: the endpoint as JSON, or `api`.
PIN_VARIABLE = "AUTOFIT_TABPFN_PINNED"

API = "api"
CONTAINER = "container"
AZURE = "azure"
SAGEMAKER = "sagemaker"
PLATFORMS = (CONTAINER, AZURE, SAGEMAKER)
_SAGEMAKER_SCHEME = "sagemaker://"

HOW_TO_CONFIGURE = (
    "`autofit configure` (or the AUTOFIT_TABPFN_URL variable; in Claude Code, "
    "/af configure)"
)


class SettingsError(ValueError):
    """The setting cannot be read or is not valid: Autofit runs on nothing."""


@dataclass(frozen=True)
class Endpoint:
    """The user's TabPFN endpoint.

    `url` is the scoring URL of a container or Azure endpoint; `region` and
    `name` name a SageMaker endpoint, signed by `aws_profile` (None: boto3's own
    choice of credentials). With `s3_bucket`, a SageMaker endpoint runs every
    request through SageMaker Async Inference, staged under `s3_prefix` in that
    bucket: no 6 MB or 60 s limit, as a real-time request has.
    """

    platform: str
    url: str | None = None
    region: str | None = None
    name: str | None = None
    aws_profile: str | None = None
    s3_bucket: str | None = None
    s3_prefix: str | None = None

    def __post_init__(self) -> None:
        """Refuse an endpoint that is not one (`SettingsError`)."""
        if self.platform not in PLATFORMS:
            raise SettingsError(
                f"platform must be one of {', '.join(PLATFORMS)}, not {self.platform!r}"
            )
        if self.platform == SAGEMAKER:
            if not self.region or not self.name:
                raise SettingsError("a SageMaker endpoint needs its region and name")
            return
        if self.aws_profile or self.s3_bucket:
            raise SettingsError("an AWS profile and S3 go with a SageMaker endpoint")
        parts = urlsplit(self.url or "")
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise SettingsError(
                f"{self.url!r} is not a URL: give it with http:// or https://"
            )
        if self.platform == AZURE and parts.scheme != "https":
            raise SettingsError(f"an Azure endpoint takes https, not {self.url}")

    @property
    def use_async(self) -> bool:
        """Whether requests go through SageMaker Async Inference."""
        return self.platform == SAGEMAKER and bool(self.s3_bucket)

    @property
    def label(self) -> str:
        """The endpoint, as messages name it."""
        if self.platform == SAGEMAKER:
            mode = " (async)" if self.use_async else ""
            return f"your SageMaker endpoint {self.name} in {self.region}{mode}"
        what = "Azure endpoint" if self.platform == AZURE else "TabPFN container"
        return f"your {what} at {self.url}"

    def to_dict(self) -> dict:
        """The settings that name it, as saved and pinned."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict) -> Endpoint:
        """The endpoint `to_dict` gave (`SettingsError` if it is not one)."""
        try:
            return cls(**data)
        except TypeError:
            raise SettingsError(f"not an endpoint: {data!r}") from None


def parse(
    url: str,
    platform: str | None = None,
    aws_profile: str | None = None,
    s3: str | None = None,
) -> Endpoint:
    """The endpoint at `url`: `sagemaker://<region>/<name>`, or an HTTP(S) URL.

    An HTTP URL is a `container` unless `platform` says `azure`; a container's
    URL without a path gets `/predict`, its scoring path. `s3`
    (`s3://<bucket>[/<prefix>]`) turns on a SageMaker endpoint's async inference.
    """
    url = url.strip()
    if url.startswith(_SAGEMAKER_SCHEME):
        region, _, name = url.removeprefix(_SAGEMAKER_SCHEME).partition("/")
        if platform not in (None, SAGEMAKER):
            raise SettingsError(f"{url} is a SageMaker endpoint, not {platform}")
        bucket, prefix = None, None
        if s3:
            if not s3.startswith("s3://") or not s3.removeprefix("s3://").strip("/"):
                raise SettingsError(f"{s3!r} is not s3://<bucket>[/<prefix>]")
            bucket, _, prefix = s3.removeprefix("s3://").strip("/").partition("/")
        return Endpoint(
            SAGEMAKER,
            region=region,
            name=name,
            aws_profile=aws_profile or None,
            s3_bucket=bucket,
            s3_prefix=prefix or None,
        )
    if aws_profile or s3:
        raise SettingsError("an AWS profile and S3 go with a SageMaker endpoint")
    platform = platform or CONTAINER
    if platform == SAGEMAKER:
        raise SettingsError("a SageMaker endpoint is sagemaker://<region>/<name>")
    if platform == CONTAINER and urlsplit(url).path in ("", "/"):
        url = url.rstrip("/") + "/predict"
    return Endpoint(platform, url=url)


def config_file() -> Path:
    """The settings file: `AUTOFIT_CONFIG_FILE`, else `CONFIG_FILE`."""
    return Path(os.environ.get("AUTOFIT_CONFIG_FILE") or CONFIG_FILE).expanduser()


def key_file() -> Path:
    """The keys file, beside the settings file."""
    return config_file().with_name(KEY_FILE_NAME)


@dataclass(frozen=True)
class Choice:
    """The TabPFN in use: an endpoint, or None for the API; and where that was set.

    `source`: "session", "variable", "file" or "default".
    """

    endpoint: Endpoint | None
    source: str


# A choice for this process alone, over every other, and the key to send it
# (`using`).
_override: Choice | None = None
_override_key: str | None = None
_override_lock = threading.Lock()


def choice() -> Choice:
    """The TabPFN Autofit uses now (see the module's docstring).

    Raises:
        SettingsError: If the choice set cannot be read or is not valid.
    """
    if _override is not None:
        return _override
    pinned = os.environ.get(PIN_VARIABLE, "").strip()
    if pinned:
        return Choice(_from_json(pinned, PIN_VARIABLE), "session")
    url = os.environ.get(URL_VARIABLE, "").strip()
    if url:
        if url.lower() == API:
            return Choice(None, "variable")
        try:
            endpoint = parse(
                url,
                os.environ.get(PLATFORM_VARIABLE, "").strip() or None,
                os.environ.get(PROFILE_VARIABLE, "").strip() or None,
                os.environ.get(S3_VARIABLE, "").strip() or None,
            )
        except SettingsError as e:
            raise SettingsError(f"{URL_VARIABLE}: {e}") from None
        return Choice(endpoint, "variable")
    saved_endpoint = saved()
    return Choice(saved_endpoint, "default" if saved_endpoint is None else "file")


def saved() -> Endpoint | None:
    """The endpoint `autofit configure` saved; None for the API.

    Raises:
        SettingsError: If the settings file cannot be read or is not valid.
    """
    settings = _read()
    if "tabpfn" not in settings:
        return None
    kept = settings["tabpfn"]
    if not isinstance(kept, dict):
        raise SettingsError(f"{config_file()}: not an endpoint: {kept!r}")
    try:
        return Endpoint.from_dict(kept)
    except SettingsError as e:
        raise SettingsError(f"{config_file()}: {e}") from None


def endpoint() -> Endpoint | None:
    """The endpoint in use, None for the TabPFN API (`choice`)."""
    return choice().endpoint


def describe(c: Choice) -> str:
    """The TabPFN in use and where it was set, for `doctor` and `configure --show`."""
    what = c.endpoint.label if c.endpoint else "the Prior Labs TabPFN API"
    where = {
        "session": "kept by the session",
        "variable": f"set by {URL_VARIABLE}",
        "file": "set with `autofit configure`",
    }.get(c.source)
    return f"{what} ({where})" if where else what


def save(endpoint: Endpoint | None) -> Path:
    """Keep `endpoint`, or the TabPFN API for None; the settings file.

    The saved keys stay, for an endpoint chosen again later.
    """
    settings = _read()
    if endpoint is None:
        settings.pop("tabpfn", None)
    else:
        settings["tabpfn"] = endpoint.to_dict()
    return _write_private(config_file(), settings)


def origin(url: str) -> str:
    """A URL's scheme, host and port: what a key is saved for."""
    parts = urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return f"{parts.scheme}://{(parts.hostname or '').lower()}:{port}"


def tabpfn_key(url: str) -> str | None:
    """The key to send to `url`: `AUTOFIT_TABPFN_KEY`, else its origin's saved one."""
    if _override is not None and _override_key is not None:
        return _override_key or None  # "": none, not the saved one
    variable = os.environ.get(KEY_VARIABLE, "").strip()
    if variable:
        return variable
    return _read(key_file()).get(origin(url))


def save_key(url: str, key: str | None) -> Path:
    """Keep `key` for `url`'s origin alone, or forget it for None or ""."""
    keys = _read(key_file())
    if key and key.strip():
        keys[origin(url)] = key.strip()
    else:
        keys.pop(origin(url), None)
    return _write_private(key_file(), keys)


def pin(endpoint: Endpoint | None) -> dict[str, str]:
    """The environment that keeps a process, and those it starts, on `endpoint`."""
    return {PIN_VARIABLE: json.dumps(endpoint.to_dict()) if endpoint else API}


@contextlib.contextmanager
def using(endpoint: Endpoint | None, key: str | None = None) -> Iterator[None]:
    """Run this process on `endpoint` (None: the API) for the `with` block.

    For one session's predictions in a process that serves many, such as the
    MCP server, and for a check of a key not saved yet (`key`). One block at a
    time.
    """
    global _override, _override_key
    with _override_lock:
        _override, _override_key = Choice(endpoint, "session"), key
        try:
            yield
        finally:
            _override, _override_key = None, None


def session_endpoint(meta: dict) -> Endpoint | None:
    """The endpoint a session's `session.json` kept; None for the API.

    The API only when it says so, or for a session from before endpoints (no
    `tabpfn` at all): a record that is there but not valid never sends the
    session's rows to the API.

    Raises:
        SettingsError: If the record is there and names neither.
    """
    if "tabpfn" not in meta or meta["tabpfn"] == API:
        return None
    kept = meta["tabpfn"]
    if not isinstance(kept, dict):
        raise SettingsError(
            f"the session's record of where TabPFN runs ({kept!r}) is not valid"
        )
    try:
        return Endpoint.from_dict(kept)
    except SettingsError as e:
        raise SettingsError(
            f"the session's record of where TabPFN runs is not valid: {e}"
        ) from None


def _from_json(text: str, where: str) -> Endpoint | None:
    if text == API:
        return None
    try:
        return Endpoint.from_dict(json.loads(text))
    except (ValueError, SettingsError) as e:
        raise SettingsError(f"{where}: {e}") from None


def _read(path: Path | None = None) -> dict:
    """A settings file's JSON; {} only when it is not there.

    Raises:
        SettingsError: If it is there and cannot be read, or is not a JSON object.
    """
    path = path or config_file()
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise SettingsError(f"{path} cannot be read: {e}") from None
    if not isinstance(data, dict):
        raise SettingsError(f"{path} is not a JSON object")
    return data


def _write_private(path: Path, data: dict) -> Path:
    """Write `data` as JSON, readable by the user alone, replacing the file whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    return path
