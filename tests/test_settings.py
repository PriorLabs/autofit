"""Which TabPFN Autofit uses (`autofit.settings`) and `autofit configure`."""

from __future__ import annotations

import json
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

from autofit import configure, settings
from autofit.session.cli import main
from tests.fake_tabpfn_server import fake_tabpfn_server


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "autofit" / "config.json"
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(path))
    monkeypatch.delenv(settings.URL_VARIABLE, raising=False)
    return path


@pytest.mark.parametrize(
    ("text", "url"),
    [
        ("gpu-box:8080", "http://gpu-box:8080/predict"),
        ("http://gpu-box:8080/", "http://gpu-box:8080/predict"),
        ("http://gpu-box:8080/predict", "http://gpu-box:8080/predict"),
        ("  https://GPU-box/health/ ", "https://gpu-box/predict"),
        ("https://ml.corp/tabpfn/score", "https://ml.corp/tabpfn/score"),
        ("http://box/ping", "http://box/invocations"),
        ("http://[::1]:8080", "http://[::1]:8080/predict"),
        (
            "https://ep.eastus.inference.ml.azure.com/predict",
            "https://ep.eastus.inference.ml.azure.com/predict",
        ),
        (
            " SageMaker://us-east-1/tabpfn-4-smoke/ ",
            "sagemaker://us-east-1/tabpfn-4-smoke",
        ),
    ],
)
def test_normalize_url__the_scoring_path_kept__predict_by_default(
    text: str, url: str
) -> None:
    assert settings.normalize_url(text) == url


@pytest.mark.parametrize(
    "text",
    [
        "",
        "ftp://gpu-box",
        "http://",
        "http://gpu-box:port",
        "http://gpu-box/?a=1",
        "http://user:pw@gpu-box",
        "sagemaker://us-east-1",
        "sagemaker://not a region/ep",
        "sagemaker://us-east-1/bad_name",
    ],
)
def test_normalize_url__not_a_server_url__refused(text: str) -> None:
    with pytest.raises(ValueError):
        settings.normalize_url(text)


def test_tabpfn__the_variable_then_the_file_then_the_api(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert settings.tabpfn() == settings.TabPFN(None, "default")

    saved = settings.save_tabpfn_url("gpu-box:8080/")
    assert settings.tabpfn() == settings.TabPFN("http://gpu-box:8080/predict", "file")
    assert saved == config_file
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o600

    monkeypatch.setenv(settings.URL_VARIABLE, "other:9000")
    assert settings.tabpfn() == settings.TabPFN("http://other:9000/predict", "variable")
    monkeypatch.setenv(settings.URL_VARIABLE, "api")
    assert settings.tabpfn() == settings.TabPFN(None, "variable")

    monkeypatch.delenv(settings.URL_VARIABLE)
    settings.save_tabpfn_url(None)
    assert settings.tabpfn().url is None
    assert json.loads(config_file.read_text()) == {}


def test_tabpfn__a_setting_that_is_not_a_url__an_error_not_the_api(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file.parent.mkdir(parents=True)
    config_file.write_text(json.dumps({"tabpfn_url": "ftp://x"}))
    with pytest.raises(ValueError, match=r"config\.json: .*ftp://x'$"):
        settings.tabpfn()  # the callers say how to fix it, each once
    monkeypatch.setenv(settings.URL_VARIABLE, "ftp://x")
    with pytest.raises(ValueError, match=settings.URL_VARIABLE):
        settings.tabpfn()


def test_check_server__tabpfn_4_there__ok_with_what_it_serves() -> None:
    with fake_tabpfn_server(["v3.5", "v4"]) as server:
        check = settings.check_server(server.url)
    assert check.ok
    assert check.models == ["v3.5", "v4"]
    assert check.detail == "TabPFN-4 available (v3.5, v4), 2 GPUs"


def test_check_server__not_http_on_the_port__refused_not_raised() -> None:
    import socket
    import threading

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def answer_like_ssh() -> None:
        conn, _ = listener.accept()
        with conn:
            conn.recv(1024)
            conn.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")

    thread = threading.Thread(target=answer_like_ssh, daemon=True)
    thread.start()
    with listener:
        check = settings.check_server(f"http://127.0.0.1:{port}")
    thread.join(timeout=5)
    assert not check.ok
    assert check.detail.startswith(f"no answer from http://127.0.0.1:{port}/predict")
    assert "does not answer HTTP" in check.detail


@pytest.mark.parametrize(
    "health",
    [
        {"build": {"models": "v4"}},
        {"build": ["v4"]},
        ["v4"],
    ],
)
def test_check_server__health_that_names_no_list_of_models__refused(
    health: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = {"health": json.dumps(health).encode(), "predict": b"<html>"}
    monkeypatch.setattr(settings._OPENER, "open", _answering(answers))
    check = settings.check_server("http://gpu-box:8080")
    # Not a container's health: a test prediction tells, and fails.
    assert not check.ok and "test prediction" in check.detail


def test_check_server__devices_not_a_list__ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    health = json.dumps({"build": {"models": ["v4"], "devices": 2}}).encode()
    monkeypatch.setattr(settings._OPENER, "open", _answering({"health": health}))
    check = settings.check_server("http://gpu-box:8080")
    assert check.ok and check.devices == []


def test_show__a_setting_that_is_not_a_url__shown_with_its_error_to_fix_it(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_file.parent.mkdir(parents=True)
    config_file.write_text(json.dumps({"tabpfn_url": "ftp://x"}))

    assert main(["configure", "--show", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["tabpfn"] == "server" and shown["url"] is None
    assert shown["source"] == "file" and "ftp://x" in shown["error"]

    said: list[str] = []
    out = configure.ask(read=_script("1"), say=said.append)
    assert out["saved"] and said[0].startswith("✗ ") and "ftp://x" in said[0]
    assert settings.tabpfn().url is None


def test_check_server__no_tabpfn_4__refused_with_what_it_has() -> None:
    with fake_tabpfn_server(["v3.5"]) as server:
        check = settings.check_server(server.url)
    assert not check.ok
    assert (
        check.detail
        == f"{server.url}/predict has no TabPFN-4 (it has v3.5): Autofit needs TabPFN-4"
    )


def test_check_server__an_error_or_no_answer__refused_with_why() -> None:
    with fake_tabpfn_server() as server:
        server.health_status = 503
        failing = settings.check_server(server.url)
        url = server.url
    gone = settings.check_server(url)
    assert not failing.ok and failing.detail == f"{url}/health answered HTTP 503"
    assert not gone.ok and gone.detail.startswith(f"no answer from {url}/predict: ")


def test_configure__check_only__checks_and_saves_nothing(config_file: Path) -> None:
    with fake_tabpfn_server() as server:
        out = configure.use_server(server.url + "/predict", save=False)
    assert out["url"] == server.url + "/predict" and out["saved"] is False
    assert out["check"]["ok"] and out["check"]["models"] == ["v3.5", "v4"]
    assert not config_file.exists()


def test_configure__a_server_that_fails_its_check__not_saved(config_file: Path) -> None:
    with (
        fake_tabpfn_server(["v3"]) as server,
        pytest.raises(ValueError, match="no TabPFN-4"),
    ):
        configure.use_server(server.url)
    assert not config_file.exists()


def test_configure__no_check__saved_while_the_server_is_down(config_file: Path) -> None:
    out = configure.use_server("127.0.0.1:9", check=False)
    assert out["saved"] and "Not checked." in out["text"]
    assert settings.tabpfn().url == "http://127.0.0.1:9/predict"


def test_configure__the_api__saved_and_a_sign_in_asked_for_without_one(
    config_file: Path,
) -> None:
    settings.save_tabpfn_url("gpu-box:8080")
    out = configure.use_api()
    assert out == {
        "tabpfn": "api",
        "url": None,
        "saved": True,
        "config_file": str(config_file),
        "signed_in": False,
        "text": out["text"],
    }
    assert "autofit login" in out["text"]
    assert settings.tabpfn().url is None


def test_configure__the_variable_comes_first__said_when_saving(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(settings.URL_VARIABLE, "other:9000")
    out = configure.use_server("gpu-box:8080", check=False)
    assert "AUTOFIT_TABPFN_URL is set in this shell and comes first" in out["text"]


def _answering(bodies: dict[str, bytes]) -> Callable[..., object]:
    """`_OPENER.open` that answers by the request's last path part, 404 else."""
    import io
    import urllib.error

    class Response(io.BytesIO):
        status = 200

    def open_(request: object, **_: object) -> Response:
        last = request.full_url.rsplit("/", 1)[-1]  # type: ignore[attr-defined]
        if last not in bodies:
            raise urllib.error.HTTPError(
                request.full_url,  # type: ignore[attr-defined]
                404,
                "Not Found",
                {},  # type: ignore[arg-type]
                io.BytesIO(b""),
            )
        return Response(bodies[last])

    return open_


def _script(*answers: str) -> Callable[[str], str]:
    """`read` for `configure.ask`: the answers in turn, then the end of input."""
    queue = list(answers)

    def read(prompt: str) -> str:
        if not queue:
            raise EOFError
        return queue.pop(0)

    return read


def test_ask__container__asks_again_until_it_answers_then_saves_on_yes(
    config_file: Path,
) -> None:
    said: list[str] = []
    with fake_tabpfn_server() as server:
        out = configure.ask(
            read=_script("2", "127.0.0.1:9", server.url, "y"),
            say=said.append,
            read_secret=_script(),
        )
    assert out["saved"] and out["url"] == server.url + "/predict"
    assert settings.tabpfn().url == server.url + "/predict"
    assert any(line.startswith("✗ no answer from http://127.0.0.1:9") for line in said)
    assert "✓ TabPFN-4 available (v3.5, v4), 2 GPUs" in said


def test_ask__azure__the_url_then_the_key_unechoed(config_file: Path) -> None:
    said: list[str] = []
    with fake_tabpfn_server() as server:
        server.key = "k1"
        out = configure.ask(
            read=_script("3", server.url, ""),
            say=said.append,
            read_secret=_script("k1"),
        )
    assert out["saved"] and out["key_set"]
    assert settings.tabpfn_key() == "k1"
    assert not any("k1" in line for line in said)


def test_ask__a_passing_check_not_confirmed__nothing_saved(config_file: Path) -> None:
    with fake_tabpfn_server() as server:
        out = configure.ask(
            read=_script("2", server.url, "n"),
            say=lambda _: None,
            read_secret=_script(),
        )
    assert out == {"saved": False, "text": "Nothing changed."}
    assert not config_file.exists()


def test_ask__sagemaker__region_name_and_profile(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[tuple[str, str | None]] = []

    def check(url: str, **kwargs: object) -> settings.ServerCheck:
        checked.append((url, kwargs.get("aws_profile")))  # type: ignore[arg-type]
        return settings.ServerCheck(True, "TabPFN-4 answered a test prediction")

    monkeypatch.setattr(settings, "check_server", check)
    monkeypatch.setattr(
        configure,
        "aws",
        lambda profile=None: {
            "profiles": ["default", "mfa"],
            "profile": profile or "default",
            "region": "eu-west-1",
            "identity": {"arn": "arn:aws:iam::1:user/me"},
        },
    )
    said: list[str] = []
    out = configure.ask(read=_script("4", "", "tabpfn-4", "mfa", "y"), say=said.append)
    assert out["saved"] and out["url"] == "sagemaker://eu-west-1/tabpfn-4"
    assert checked == [("sagemaker://eu-west-1/tabpfn-4", "mfa")]
    assert settings.aws_profile() == "mfa"
    assert "Signed in as arn:aws:iam::1:user/me" in said
    assert configure.show()["platform"] == "sagemaker"


def test_ask__sagemaker__the_default_profile_drops_the_one_saved(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str | None] = []

    def check(url: str, **kwargs: object) -> settings.ServerCheck:
        checked.append(kwargs.get("aws_profile"))  # type: ignore[arg-type]
        return settings.ServerCheck(True, "TabPFN-4 answered a test prediction")

    configure.use_server("sagemaker://eu-west-1/old", aws_profile="mfa", check=False)
    monkeypatch.setattr(settings, "check_server", check)
    monkeypatch.setattr(
        configure,
        "aws",
        lambda profile=None: {"profiles": ["default", "mfa"], "region": "eu-west-1"},
    )
    out = configure.ask(
        read=_script("4", "", "tabpfn-4", "default", "y"), say=lambda _: None
    )
    assert out["saved"] and out["url"] == "sagemaker://eu-west-1/tabpfn-4"
    assert checked == [""]
    assert settings.aws_profile() is None


def test_ask__api_without_a_sign_in__offers_it(config_file: Path) -> None:
    signed: list[bool] = []
    out = configure.ask(
        read=_script("1", ""),
        say=lambda _: None,
        sign_in=lambda: signed.append(True) or {"text": "Signed in."},
    )
    assert signed == [True]
    assert out["text"].endswith("Signed in.")


def test_ask__api__ctrl_c_at_the_sign_in_question__changes_nothing(
    config_file: Path,
) -> None:
    configure.use_server("gpu-box:8080", check=False)

    def read(prompt: str) -> str:
        if prompt.startswith("Sign in"):
            raise KeyboardInterrupt
        return "1"

    out = configure.ask(read=read, say=lambda _: None, sign_in=lambda: {})
    assert out == {"saved": False, "text": "Nothing changed."}
    assert settings.tabpfn().url == "http://gpu-box:8080/predict"


def test_ask__api__ctrl_c_in_the_sign_in__the_api_saved_and_said(
    config_file: Path,
) -> None:
    configure.use_server("gpu-box:8080", check=False)

    def sign_in() -> dict:
        raise KeyboardInterrupt

    out = configure.ask(read=_script("1", ""), say=lambda _: None, sign_in=sign_in)
    assert out["saved"] and not settings.tabpfn().server
    assert out["text"].endswith(
        "Sign-in stopped: run `autofit login` (in Claude Code: /af login)."
    )


def test_ask__an_empty_url_or_the_end_of_input__changes_nothing(
    config_file: Path,
) -> None:
    assert configure.ask(read=_script("3", ""), say=lambda _: None)["saved"] is False
    assert (
        configure.ask(read=_script(), say=lambda _: None)["text"] == "Nothing changed."
    )
    assert not config_file.exists()


def test__main__configure_json__the_card_and_claude_read_it(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with fake_tabpfn_server() as server:
        assert main(["configure", "--tabpfn-url", server.url, "--json"]) == 0
        saved = json.loads(capsys.readouterr().out)
        assert main(["configure", "--show", "--json"]) == 0
        shown = json.loads(capsys.readouterr().out)
    assert saved["saved"] and saved["check"]["detail"].startswith("TabPFN-4 available")
    assert shown["tabpfn"] == "server" and shown["source"] == "file"
    assert shown["url"] == server.url + "/predict"


def test__main__configure_a_failed_check__exit_1_and_the_reason(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(["configure", "--tabpfn-url", "127.0.0.1:9", "--check-only", "--json"])
        == 1
    )
    assert json.loads(capsys.readouterr().out)["error"].startswith(
        "no answer from http://127.0.0.1:9"
    )


def test__main__configure_without_a_flag_or_a_terminal__says_which_flag(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["configure", "--json"]) == 1
    assert "--tabpfn-url" in json.loads(capsys.readouterr().out)["error"]
    assert main(["configure", "--check-only", "--json"]) == 1


def test_check_server__a_key_needed__missing_refused_and_the_right_one_ok() -> None:
    with fake_tabpfn_server() as server:
        server.key = "k1"
        missing = settings.check_server(server.url, use_saved_key=False)
        wrong = settings.check_server(server.url, key="k2")
        right = settings.check_server(server.url, key="k1")
    assert not missing.ok and "needs a key (HTTP 403)" in missing.detail
    assert not wrong.ok and "refused the key (HTTP 401)" in wrong.detail
    assert right.ok and right.models == ["v3.5", "v4"]


def test_check_server__no_health_route__a_test_prediction_tells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = json.dumps({"prediction": [[0.5, 0.5], [0.5, 0.5]]}).encode()
    monkeypatch.setattr(settings._OPENER, "open", _answering({"score": answer}))
    check = settings.check_server("https://ml.corp/tabpfn/score")
    assert check.ok and check.detail.startswith("TabPFN-4 answered a test prediction")


def test_configure__a_key__checked_with_saved_private_and_shown(
    config_file: Path,
) -> None:
    with fake_tabpfn_server() as server:
        server.key = "k1"
        out = configure.use_server(server.url, key=" k1 \n")
        shown = configure.show()
        # The same host again, no key given: the saved one is used and kept.
        again = configure.use_server(server.url + "/predict")
    key_file = settings.key_file()
    assert out["saved"] and out["key_set"] and "Its key is saved" in out["text"]
    assert key_file.read_text() == "k1\n"
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert "k1" not in config_file.read_text()
    assert shown["kind"] == "http" and shown["key_set"] is True
    assert "Its key is saved." in shown["text"]
    assert again["check"]["ok"] and key_file.exists()


def test_configure__another_host__the_saved_key_never_sent_and_removed(
    config_file: Path,
) -> None:
    settings.save_tabpfn_url("http://first-box:8080")
    settings.save_tabpfn_key("k1")
    with fake_tabpfn_server() as server:
        out = configure.use_server(server.url)
    assert all("Authorization" not in h for h in server.headers)
    assert not out["key_set"] and "removed" in out["text"]
    assert not settings.key_file().exists()


def test_configure__sagemaker__no_key_taken(config_file: Path) -> None:
    with pytest.raises(ValueError, match="takes no key"):
        configure.use_server("sagemaker://us-east-1/ep", key="k1", check=False)
    out = configure.use_server("sagemaker://us-east-1/ep", check=False)
    assert out["url"] == "sagemaker://us-east-1/ep"
    assert "SageMaker endpoint ep in us-east-1" in out["text"]
    assert configure.show()["kind"] == "sagemaker"


def test__main__configure_key_stdin__read_from_standard_input(
    config_file: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    with fake_tabpfn_server() as server:
        server.key = "k1"
        monkeypatch.setattr("sys.stdin", io.StringIO("k1\n"))
        code = main(
            ["configure", "--tabpfn-url", server.url, "--tabpfn-key-stdin", "--json"]
        )
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["saved"] and out["key_set"]
    assert "k1" not in json.dumps(out)
    assert settings.tabpfn_key() == "k1"


class _FakeAWS:
    """boto3's `Session` for an endpoint of `status` whose runtime is `runtime`."""

    def __init__(self, runtime: object, status: str = "InService") -> None:
        self.runtime, self.status = runtime, status

    def __call__(self, region_name: str, **_: object) -> _FakeAWS:
        self.region = region_name
        return self

    def get_credentials(self) -> object:
        return object()

    def client(self, service: str, config: object = None) -> object:
        if service == "sagemaker-runtime":
            return self.runtime
        status = self.status

        class SageMaker:
            def describe_endpoint(self, EndpointName: str) -> dict:
                return {"EndpointStatus": status, "FailureReason": "no capacity"}

        return SageMaker()


def test_check_server__sagemaker__its_status_then_a_test_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boto3

    from tests.fake_tabpfn_server import FakeSageMakerRuntime

    with fake_tabpfn_server() as server:
        aws = _FakeAWS(FakeSageMakerRuntime(server, "us-east-1"))
        monkeypatch.setattr(boto3, "Session", aws)
        ok = settings.check_server("sagemaker://us-east-1/tabpfn-4")
        aws.status = "Failed"
        failed = settings.check_server("sagemaker://us-east-1/tabpfn-4")
    assert ok.ok and ok.detail.startswith("TabPFN-4 answered a test prediction")
    assert server.requests[0]["model_version"] == "v4"
    assert not failed.ok
    assert failed.detail == (
        "the SageMaker endpoint tabpfn-4 in us-east-1 is Failed: no capacity"
    )


def test_check_server__sagemaker_without_credentials__says_to_sign_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boto3

    aws = _FakeAWS(None)
    monkeypatch.setattr(aws, "get_credentials", lambda: None)
    monkeypatch.setattr(boto3, "Session", aws)
    check = settings.check_server("sagemaker://us-east-1/tabpfn-4")
    assert not check.ok and "no AWS credentials" in check.detail


def test_check_server__sagemaker_with_an_aws_profile_not_there__refused_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "not-there")
    check = settings.check_server("sagemaker://us-east-1/tabpfn-4")
    assert not check.ok
    assert check.detail.startswith(
        "AWS cannot sign for the SageMaker endpoint tabpfn-4 in us-east-1: "
    )
    assert "not-there" in check.detail


def test_aws_profile__the_variable_then_saved__pinned_with_a_sagemaker_url(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert settings.aws_profile() is None
    settings.save_aws_profile("mfa")
    assert settings.aws_profile() == "mfa"
    assert settings.pin_environment("sagemaker://us-east-1/ep") == {
        settings.URL_VARIABLE: "sagemaker://us-east-1/ep",
        settings.PROFILE_VARIABLE: "mfa",
    }
    assert settings.pin_environment("http://box/predict") == {
        settings.URL_VARIABLE: "http://box/predict"
    }
    monkeypatch.setenv(settings.PROFILE_VARIABLE, "other")
    assert settings.aws_profile() == "other"


def test_configure__another_endpoint__the_aws_profile_dropped(
    config_file: Path,
) -> None:
    configure.use_server("sagemaker://us-east-1/ep", aws_profile="mfa", check=False)
    assert settings.aws_profile() == "mfa"
    with pytest.raises(ValueError, match="SageMaker endpoint only"):
        configure.use_server("gpu-box:8080", aws_profile="mfa", check=False)
    configure.use_server("gpu-box:8080", check=False)
    assert settings.aws_profile() is None


def test_configure__sagemaker__an_empty_profile_drops_the_saved_one(
    config_file: Path,
) -> None:
    configure.use_server("sagemaker://us-east-1/ep", aws_profile="mfa", check=False)
    configure.use_server("sagemaker://us-east-1/ep", check=False)
    assert settings.aws_profile() == "mfa"
    configure.use_server("sagemaker://us-east-1/ep", aws_profile="", check=False)
    assert settings.aws_profile() is None


@pytest.mark.parametrize(
    ("url", "platform"),
    [
        ("https://ep.eastus.inference.ml.azure.com/predict", "azure"),
        ("https://ep.eastus.inference.ai.azure.com/score", "azure"),
        ("https://inference.ml.azure.com.evil.example/predict", "container"),
        ("http://gpu-box:8080/predict", "container"),
    ],
)
def test_platform_of__azure_ml_and_foundry_hosts(url: str, platform: str) -> None:
    assert configure.platform_of(url) == platform
    assert settings.on_azure(url) is (platform == "azure")


def test__main__configure_aws__without_credentials__says_so(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["configure", "--aws", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["identity"] is None and "no AWS credentials" in out["error"]
    assert "us-east-1" in out["regions"]
