"""Which TabPFN Autofit uses: parsing, where it comes from, keys, failing closed."""

from __future__ import annotations

import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from autofit import settings


@pytest.fixture(autouse=True)
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "config.json"
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(path))
    return path


# --- parse -------------------------------------------------------------------


def test_parse__a_container_without_a_path__gets_predict() -> None:
    endpoint = settings.parse("http://gpu-box:8080")

    assert endpoint == settings.Endpoint("container", url="http://gpu-box:8080/predict")


def test_parse__a_container_with_a_path__keeps_it() -> None:
    assert settings.parse("http://gpu:8080/v1/score").url == "http://gpu:8080/v1/score"


def test_parse__azure__takes_https_only() -> None:
    url = "https://tabpfn.westeurope.inference.ml.azure.com/score"

    assert settings.parse(url, "azure").platform == "azure"
    with pytest.raises(settings.SettingsError, match="takes https"):
        settings.parse(url.replace("https", "http"), "azure")


def test_parse__no_scheme__refused_rather_than_guessed() -> None:
    with pytest.raises(settings.SettingsError, match="http:// or https://"):
        settings.parse("gpu-box:8080")


def test_parse__sagemaker__region_name_profile_and_async_s3() -> None:
    endpoint = settings.parse(
        "sagemaker://eu-west-1/tabpfn", aws_profile="prod", s3="s3://bkt/a/b"
    )

    assert endpoint == settings.Endpoint(
        "sagemaker",
        region="eu-west-1",
        name="tabpfn",
        aws_profile="prod",
        s3_bucket="bkt",
        s3_prefix="a/b",
    )
    assert endpoint.use_async
    assert endpoint.label == "your SageMaker endpoint tabpfn in eu-west-1 (async)"


@pytest.mark.parametrize("s3", ["bkt/p", "s3://", "s3:///"])
def test_parse__s3_not_an_s3_uri__refused(s3: str) -> None:
    with pytest.raises(settings.SettingsError, match="s3://<bucket>"):
        settings.parse("sagemaker://us-east-1/x", s3=s3)


def test_parse__aws_settings_on_http__refused() -> None:
    with pytest.raises(settings.SettingsError, match="SageMaker"):
        settings.parse("http://gpu:8080", aws_profile="prod")


# --- choice ------------------------------------------------------------------


def test_choice__nothing_set__the_api() -> None:
    assert settings.choice() == settings.Choice(None, "default")


def test_choice__saved__the_file(config: Path) -> None:
    endpoint = settings.parse("http://gpu:8080")
    settings.save(endpoint)

    assert settings.choice() == settings.Choice(endpoint, "file")
    assert stat.S_IMODE(config.stat().st_mode) == 0o600


def test_choice__variables_win_over_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    settings.save(settings.parse("http://gpu:8080"))
    monkeypatch.setenv("AUTOFIT_TABPFN_URL", "https://x.example/score")
    monkeypatch.setenv("AUTOFIT_TABPFN_PLATFORM", "azure")

    assert settings.choice() == settings.Choice(
        settings.Endpoint("azure", url="https://x.example/score"), "variable"
    )
    monkeypatch.setenv("AUTOFIT_TABPFN_URL", "api")
    assert settings.choice() == settings.Choice(None, "variable")


def test_choice__a_pin_wins_over_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    pinned = settings.parse("sagemaker://us-east-1/a", aws_profile="prod")
    monkeypatch.setenv("AUTOFIT_TABPFN_URL", "http://gpu:8080")
    monkeypatch.setenv("AUTOFIT_AWS_PROFILE", "other")
    monkeypatch.setenv(*settings.pin(pinned).popitem())

    assert settings.endpoint() == pinned


def test_choice__a_pin_of_the_api_holds_over_a_saved_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.save(settings.parse("http://gpu:8080"))
    monkeypatch.setenv(*settings.pin(None).popitem())

    assert settings.endpoint() is None


def test_choice__a_pin_keeps_default_credentials_over_a_profile_saved_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = settings.parse("sagemaker://us-east-1/a")  # boto3's own credentials
    monkeypatch.setenv(*settings.pin(started).popitem())
    settings.save(settings.parse("sagemaker://us-east-1/a", aws_profile="other"))

    assert settings.endpoint().aws_profile is None


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_choice__a_settings_file_not_readable__fails_closed(
    config: Path, text: str
) -> None:
    config.write_text(text)

    with pytest.raises(settings.SettingsError, match=str(config)):
        settings.choice()


@pytest.mark.parametrize("record", [{}, None, "", False, []])
def test_choice__an_empty_saved_record__fails_closed_not_the_api(
    config: Path, record: object
) -> None:
    config.write_text(json.dumps({"tabpfn": record}))

    with pytest.raises(settings.SettingsError, match=str(config)):
        settings.choice()


def test_choice__a_saved_endpoint_not_valid__fails_closed(config: Path) -> None:
    config.write_text(json.dumps({"tabpfn": {"platform": "azure", "url": "http://x"}}))

    with pytest.raises(settings.SettingsError, match="https"):
        settings.endpoint()


def test_choice__a_variable_not_valid__fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTOFIT_TABPFN_URL", "gpu-box")

    with pytest.raises(settings.SettingsError, match="AUTOFIT_TABPFN_URL"):
        settings.endpoint()


def test_using__overrides_for_the_block_alone() -> None:
    endpoint = settings.parse("http://gpu:8080")

    with settings.using(endpoint):
        assert settings.endpoint() == endpoint
    assert settings.endpoint() is None


def test_using__this_thread_and_its_workers_alone() -> None:
    """Another thread of the process (another MCP tool call) keeps the setting."""
    endpoint = settings.parse("http://gpu:8080")
    seen: dict[str, object] = {}

    def other() -> None:
        seen["other"] = settings.endpoint()

    with settings.using(endpoint):
        with ThreadPoolExecutor(2) as pool:
            pool.submit(other).result()
            seen["worker"] = pool.submit(
                settings.run_in_context(settings.endpoint)
            ).result()

    assert seen == {"other": None, "worker": endpoint}


def test_using__its_key_for_its_origin_alone() -> None:
    settings.save_key("https://b.example/score", "KB")

    with settings.using(settings.parse("http://gpu:8080"), key="K"):
        assert settings.tabpfn_key("http://gpu:8080/predict") == "K"
        assert settings.tabpfn_key("https://b.example/score") == "KB"


def test_session_endpoint__api_or_none__the_api() -> None:
    endpoint = settings.parse("http://gpu:8080")

    assert settings.session_endpoint({"tabpfn": endpoint.to_dict()}) == endpoint
    assert settings.session_endpoint({"tabpfn": "api"}) is None
    assert settings.session_endpoint({}) is None  # from before endpoints


@pytest.mark.parametrize("kept", [None, "", {}, [], "container", {"url": "x"}])
def test_session_endpoint__a_record_not_valid__refused_never_the_api(
    kept: object,
) -> None:
    with pytest.raises(settings.SettingsError, match="is not valid"):
        settings.session_endpoint({"tabpfn": kept})


# --- keys --------------------------------------------------------------------


def test_key__only_for_the_origin_it_was_saved_for() -> None:
    settings.save_key("https://a.example/score", "KA")

    assert settings.tabpfn_key("https://a.example:443/other") == "KA"
    assert settings.tabpfn_key("https://b.example/score") is None
    # Not over plain http to the same host, nor another port.
    assert settings.tabpfn_key("http://a.example/score") is None
    assert settings.tabpfn_key("https://a.example:8443/score") is None
    assert stat.S_IMODE(settings.key_file().stat().st_mode) == 0o600


def test_key__the_variable_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    settings.save_key("https://a.example/score", "KA")
    monkeypatch.setenv("AUTOFIT_TABPFN_KEY", "KV")

    assert settings.tabpfn_key("https://b.example") == "KV"


def test_key__the_variable_with_its_url__for_that_origin_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.save_key("https://a.example/score", "KA")
    monkeypatch.setenv("AUTOFIT_TABPFN_URL", "https://b.example/score")
    monkeypatch.setenv("AUTOFIT_TABPFN_KEY", "KB")

    assert settings.tabpfn_key("https://b.example/score") == "KB"
    # A session pinned to a.example keeps its own key, never b's.
    assert settings.tabpfn_key("https://a.example/score") == "KA"
    assert settings.tabpfn_key("https://c.example/score") is None


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_save__a_file_not_readable__replaced(config: Path, text: str) -> None:
    config.write_text(text)
    settings.key_file().write_text(text)
    endpoint = settings.parse("https://a.example/score", "azure")

    settings.save(endpoint)
    settings.save_key(str(endpoint.url), "KA")

    assert settings.endpoint() == endpoint
    assert settings.tabpfn_key(str(endpoint.url)) == "KA"


def test_key__an_empty_one_forgets_it() -> None:
    settings.save_key("https://a.example", "KA")
    settings.save_key("https://a.example", "")

    assert settings.tabpfn_key("https://a.example") is None


def test_save__the_api__the_saved_keys_kept() -> None:
    settings.save_key("https://a.example", "KA")
    settings.save(settings.parse("https://a.example/score", "azure"))

    settings.save(None)

    assert settings.endpoint() is None
    assert settings.tabpfn_key("https://a.example/score") == "KA"


def test_pin__json_without_a_key() -> None:
    settings.save_key("https://a.example", "KA")
    env = settings.pin(settings.parse("https://a.example/score", "azure"))

    assert "KA" not in json.dumps(env)
    assert os.environ.get(settings.PIN_VARIABLE, "") == ""


@pytest.mark.parametrize(
    "named",
    ["api", "sagemaker://us-east-1/x", "HTTPS://b.example/score", "http://b:bad"],
)
def test_key__the_variable_with_another_url__not_sent_elsewhere(
    monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    monkeypatch.setenv("AUTOFIT_TABPFN_URL", named)
    monkeypatch.setenv("AUTOFIT_TABPFN_KEY", "KV")

    assert settings.tabpfn_key("https://c.example/score") is None


def test_key__the_variable_with_its_url_in_capitals__for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTOFIT_TABPFN_URL", "HTTPS://B.example/score")
    monkeypatch.setenv("AUTOFIT_TABPFN_KEY", "KB")

    assert settings.tabpfn_key("https://b.example/other") == "KB"


def test_run_in_context__one_wrapper_for_a_whole_pool() -> None:
    endpoint = settings.parse("http://gpu:8080")
    with settings.using(endpoint), ThreadPoolExecutor(4) as pool:
        seen = settings.run_in_context(lambda _: settings.endpoint())
        assert list(pool.map(seen, range(8))) == [endpoint] * 8


# --- the agent -----------------------------------------------------------------


def test_agent_choice__variable_then_file_then_program_then_claude_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def chosen() -> tuple[str, str]:
        c = settings.agent_choice()
        return c.agent.name, c.source

    assert chosen() == ("claude", "default")
    monkeypatch.setenv("AUTOFIT_PLUGIN_HOST", "codex")
    assert chosen() == ("codex", "host")
    settings.save_agent("claude")
    assert chosen() == ("claude", "file")
    monkeypatch.setenv("AUTOFIT_AGENT", "codex")
    assert chosen() == ("codex", "variable")

    monkeypatch.delenv("AUTOFIT_AGENT")
    settings.save_agent(None)
    assert chosen() == ("codex", "host")


def test_agent_choice__no_agent_of_that_name__refused_not_the_default(
    monkeypatch: pytest.MonkeyPatch, config: Path
) -> None:
    with pytest.raises(settings.SettingsError, match="one of claude, codex"):
        settings.save_agent("gemini")
    assert not config.exists()
    monkeypatch.setenv("AUTOFIT_AGENT", "gemini")
    with pytest.raises(settings.SettingsError, match="AUTOFIT_AGENT.*'gemini'"):
        settings.agent_choice()


def test_save_agent__a_file_not_readable__left_as_it_is(config: Path) -> None:
    # It may hold the user's endpoint: without it, rows would go to the API.
    config.write_text('{"tabpfn": {"platform": BROKEN')

    for name in ("codex", None):
        with pytest.raises(settings.SettingsError, match="cannot be read"):
            settings.save_agent(name)

    assert config.read_text() == '{"tabpfn": {"platform": BROKEN'


def test_save_agent__the_saved_endpoint_kept_and_the_other_way() -> None:
    endpoint = settings.parse("http://gpu:8080")
    settings.save(endpoint)
    settings.save_agent("codex")
    assert settings.endpoint() == endpoint

    settings.save(None)
    assert settings.agent_choice().agent.name == "codex"
