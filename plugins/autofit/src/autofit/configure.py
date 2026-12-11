"""`autofit configure`: which TabPFN Autofit uses, the TabPFN API or your own endpoint.

With a flag it runs without asking: `--show`, `--tabpfn-url URL` (checked first,
unless `--no-check`; only checked with `--check-only`; with the endpoint's key
read from standard input after `--tabpfn-key-stdin`) and `--tabpfn-api`. That
is what `/af configure`'s card and Claude call, with `--json`. Without one, in a
terminal, it asks; anywhere else it says which flag to give instead of waiting
for an answer nobody can type.

The setting itself lives in `autofit.settings`.
"""

from __future__ import annotations

import getpass
import os
from collections.abc import Callable
from dataclasses import asdict
from urllib.parse import urlsplit

from autofit import settings
from autofit.prerequisites import token_source

# How each choice reads in the questions and the card's JSON.
_API, _SERVER = "api", "server"
# What `ask` and the card offer to fill in for a container.
_LOCAL = "http://localhost:8080"


def show() -> dict:
    """What Autofit uses now, where that was set, and whether the API has a sign-in.

    A setting that holds a URL that is not one is shown as a server without a URL,
    with the reason in `error`: it is fixed here, by saving another choice.
    """
    signed_in = _signed_in()
    try:
        in_use = settings.tabpfn()
    except ValueError as e:
        return {
            "tabpfn": _SERVER,
            "url": None,
            "source": "variable" if os.environ.get(settings.URL_VARIABLE) else "file",
            "config_file": str(settings.config_file()),
            "kind": None,
            "platform": None,
            "key_set": settings.tabpfn_key() is not None,
            "aws_profile": settings.aws_profile(),
            "signed_in": signed_in,
            "error": str(e),
            "text": f"The TabPFN setting is not valid: {e}.",
        }
    key, key_source = settings.key_source()
    text = f"Autofit uses {settings.describe(in_use)}."
    if not in_use.server:
        text += " Signed in." if signed_in else " Not signed in: run `autofit login`."
    elif in_use.kind == settings.HTTP:
        text += {
            "variable": f" Its key is set by {settings.KEY_VARIABLE}.",
            "file": " Its key is saved.",
        }.get(key_source or "", " No key is set.")
    return {
        "tabpfn": _SERVER if in_use.server else _API,
        "url": in_use.url,
        "kind": in_use.kind,
        "platform": platform_of(in_use.url),
        "key_set": key is not None,
        "aws_profile": settings.aws_profile(),
        "source": in_use.source,
        "config_file": str(settings.config_file()),
        "signed_in": signed_in,
        "text": text,
    }


def platform_of(url: str | None) -> str:
    """Where an endpoint runs, as `/af configure` asks it.

    `api`, `container`, `azure` or `sagemaker`.
    """
    if url is None:
        return _API
    if url.startswith("sagemaker://"):
        return "sagemaker"
    return "azure" if settings.on_azure(url) else "container"


def aws(profile: str | None = None) -> dict:
    """The AWS profiles, regions and identity the SageMaker steps offer."""
    return settings.aws_info(profile)


def use_server(
    url: str,
    *,
    key: str | None = None,
    aws_profile: str | None = None,
    check: bool = True,
    save: bool = True,
) -> dict:
    """Use the TabPFN endpoint at `url` from the next session on.

    It is checked first (`settings.check_server`), unless not `check`: it must
    answer with TabPFN-4. `key` is an `http` endpoint's key, saved with it; None
    keeps the saved key, unless it was saved for another host, which it is never
    sent to: it is then removed. An empty `key` removes it. A SageMaker endpoint
    takes no key: it signs with the AWS profile `aws_profile` (saved with it),
    else the one saved, else boto3's own; "" drops the saved one for boto3's
    own. With not `save`, only checks.

    Raises:
        ValueError: If `url` is not an endpoint's address, a key is given for a
            SageMaker endpoint, or the endpoint does not answer with TabPFN-4.
    """
    url = settings.normalize_url(url)
    sagemaker = url.startswith("sagemaker://")
    if key is not None:
        key = key.strip()
    if sagemaker and key:
        raise ValueError(
            "a SageMaker endpoint takes no key: Autofit signs its requests with your "
            "AWS credentials (an AWS profile, or `aws configure`)"
        )
    if aws_profile and not sagemaker:
        raise ValueError("an AWS profile goes with a SageMaker endpoint only")
    saved_key = settings.tabpfn_key() if _same_host(url) else None
    use_key = (key or None) if key is not None else saved_key
    out: dict = {"tabpfn": _SERVER, "url": url, "saved": False}
    checked = "Not checked. "
    if check:
        server = settings.check_server(
            url, key=use_key, use_saved_key=False, aws_profile=aws_profile
        )
        if not server.ok:
            raise ValueError(server.detail)
        out["check"] = asdict(server)
        checked = f"The {_name(url)} answers: {server.detail}. "
    if not save:
        out["text"] = f"{checked}Nothing saved."
        return out
    path = settings.save_tabpfn_url(url)
    # The profile goes with a SageMaker endpoint; another endpoint drops it.
    if aws_profile is not None or not sagemaker:
        settings.save_aws_profile(aws_profile if sagemaker else None)
    note = ""
    if sagemaker or key is not None or (saved_key is None and _key_saved()):
        dropped = _key_saved() and not key
        settings.save_tabpfn_key(None if sagemaker else key)
        if key:
            note = " Its key is saved, readable by you alone."
        elif dropped:
            note = " The key saved for the endpoint before is removed."
    out.update(
        saved=True,
        config_file=str(path),
        key_set=settings.tabpfn_key() is not None,
        aws_profile=settings.aws_profile() if sagemaker else None,
        text=f"{checked}Saved in {path}.{note} New sessions use the {_name(url)}; "
        "running sessions keep the TabPFN they started with." + _variable_note(url),
    )
    return out


def _name(url: str) -> str:
    return settings.name_of(settings.TabPFN(url, "file")).removeprefix("your ")


def _key_saved() -> bool:
    return settings.key_source()[1] == "file"


def _same_host(url: str) -> bool:
    """Whether the key saved is for `url`'s host: the endpoint saved has it.

    A key set by `AUTOFIT_TABPFN_KEY` goes with whatever endpoint is used.
    """
    if settings.key_source()[1] == "variable":
        return True
    try:
        saved = settings.tabpfn()
    except ValueError:
        return False
    if saved.kind != settings.HTTP or url.startswith("sagemaker://"):
        return False
    return urlsplit(str(saved.url)).netloc == urlsplit(url).netloc


def use_api() -> dict:
    """Use the Prior Labs TabPFN API from the next session on."""
    path = settings.save_tabpfn_url(None)
    signed_in = _signed_in()
    text = f"Saved in {path}. New sessions use the Prior Labs TabPFN API."
    if not signed_in:
        text += " Sign in with `autofit login` (in Claude Code: /af login)."
    return {
        "tabpfn": _API,
        "url": None,
        "saved": True,
        "config_file": str(path),
        "signed_in": signed_in,
        "text": text + _variable_note(None),
    }


def ask(
    *,
    read: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    sign_in: Callable[[], dict] | None = None,
    read_secret: Callable[[str], str] = getpass.getpass,
) -> dict:
    """Ask which TabPFN to use, in a terminal, step by step; what was saved.

    First where TabPFN runs, then only what that needs: a container's address;
    an Azure endpoint's scoring URL and key (unechoed; empty keeps the one saved
    for it); a SageMaker endpoint's region, name and AWS profile. The endpoint
    is checked, then saved once the user says yes. A failed check says why and
    asks again, the answers so far as the defaults. For the API without a
    sign-in, it offers `sign_in`. Ctrl-C or the end of input changes nothing.
    """
    try:
        return _ask(read, say, sign_in, read_secret)
    except (EOFError, KeyboardInterrupt):
        say("")
        return {"saved": False, "text": "Nothing changed."}


_PLATFORMS = (
    (_API, "Prior Labs TabPFN API", "sign in, no setup"),
    ("container", "My own container", "a server you run, such as localhost:8080"),
    ("azure", "Azure AI Foundry or Azure ML", "an online endpoint, with a key"),
    ("sagemaker", "AWS SageMaker", "an endpoint, signed with your AWS profile"),
)


def _ask(
    read: Callable[[str], str],
    say: Callable[[str], None],
    sign_in: Callable[[], dict] | None,
    read_secret: Callable[[str], str],
) -> dict:
    now = show()
    if now.get("error"):
        say(f"✗ {now['error']}")
    current = now.get("platform") or _API
    say("Where does TabPFN run?")
    for i, (platform, label, aside) in enumerate(_PLATFORMS, start=1):
        mark = " (now)" if platform == current else ""
        say(f"  {i}) {label}{mark}: {aside}")
    default = str([p for p, _, _ in _PLATFORMS].index(current) + 1)
    while (choice := read(f"> [{default}] ").strip() or default) not in "1234":
        say("Type 1, 2, 3 or 4.")
    platform = _PLATFORMS[int(choice) - 1][0]
    if platform == _API:
        wants = not now["signed_in"] and sign_in is not None
        if wants:
            answer = read("Sign in to the TabPFN API now? [Y/n] ").strip().lower()
            wants = answer in ("", "y", "yes")
        out = use_api()
        if wants:
            out["text"] = f"{out['text']}\n{_sign_in(sign_in)}".strip()
        return out
    was = now["url"] if platform == current else None
    while True:
        asked = _ask_endpoint(platform, was, read, say, read_secret)
        if asked is None:
            return {"saved": False, "text": "Nothing changed."}
        url, key, profile = asked
        say(f"Checking the {_name(url)} …")
        try:
            checked = use_server(url, key=key, aws_profile=profile, save=False)
        except ValueError as e:
            say(f"✗ {e}")
            say("Try again: Enter keeps each answer; an empty address gives up.")
            was = url
            continue
        say(f"✓ {checked['check']['detail']}")
        answer = read(f"Use the {_name(url)}? [Y/n] ").strip().lower()
        if answer not in ("", "y", "yes"):
            return {"saved": False, "text": "Nothing changed."}
        out = use_server(url, key=key, aws_profile=profile, check=False)
        # Checked a moment ago: said so, not "Not checked".
        detail = checked["check"]["detail"]
        out["check"] = checked["check"]
        out["text"] = out["text"].replace(
            "Not checked. ", f"The {_name(url)} answers: {detail}. ", 1
        )
        return out


def _sign_in(sign_in: Callable[[], dict]) -> str:
    """What the sign-in said; Ctrl-C stops it, the choice of the API saved."""
    try:
        return sign_in().get("text", "")
    except KeyboardInterrupt:
        return "Sign-in stopped: run `autofit login` (in Claude Code: /af login)."


def _ask_endpoint(
    platform: str,
    was: str | None,
    read: Callable[[str], str],
    say: Callable[[str], None],
    read_secret: Callable[[str], str],
) -> tuple[str, str | None, str | None] | None:
    """An endpoint's address, key and AWS profile, as `platform` needs; None: none.

    `was`: the address to offer as each answer's default.
    """

    def answer(prompt: str, default: str = "") -> str:
        hint = f" [{default}]" if default else ""
        return read(f"{prompt}{hint}: ").strip() or default

    if platform == "sagemaker":
        info = aws()
        region, name = settings.sagemaker_parts(was) if was else ("", "")
        region = answer("Region", region or info.get("region") or "us-east-1")
        name = answer("Endpoint name", name)
        if not name:
            return None
        profiles = info.get("profiles") or []
        if profiles:
            say(f"AWS profiles: {', '.join(profiles)}")
        profile = answer("AWS profile", info.get("profile") or "default")
        who = aws(profile)
        if who.get("identity"):
            say(f"Signed in as {who['identity']['arn']}")
        elif who.get("error"):
            say(f"✗ {who['error']}")
        try:
            url = settings.normalize_url(f"sagemaker://{region}/{name}")
        except ValueError as e:
            say(f"✗ {e}")
            return _ask_endpoint(platform, None, read, say, read_secret)
        # "default": boto3's own choice, not a profile saved before.
        return url, None, "" if profile == "default" else profile
    hint = (
        "the scoring URL: Foundry → your endpoint → Consume → REST endpoint"
        if platform == "azure"
        else "its address; /predict unless you give another path"
    )
    say(f"The endpoint: {hint}.")
    text = answer("Address", was or ("" if platform == "azure" else _LOCAL))
    if not text:
        return None
    try:
        url = settings.normalize_url(text)
    except ValueError as e:
        say(f"✗ {e}")
        return _ask_endpoint(platform, None, read, say, read_secret)
    key = None
    if platform == "azure":
        keep = " (empty keeps the saved one)" if _same_host(url) else ""
        say("Its key: the same page, Primary key.")
        key = read_secret(f"Key{keep}: ").strip() or None
    return url, key, None


def _signed_in() -> bool:
    """Whether the TabPFN API has a sign-in or a token to use."""
    return token_source()[0] is not None


def _variable_note(saved: str | None) -> str:
    """A note when `AUTOFIT_TABPFN_URL` is set: it comes first, over what was saved."""
    try:
        in_use = settings.tabpfn()
    except ValueError:
        return ""
    if in_use.source != "variable" or in_use.url == saved:
        return ""
    return (
        f" {settings.URL_VARIABLE} is set in this shell and comes first: unset it "
        "to use this."
    )
