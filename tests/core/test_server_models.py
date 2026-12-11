"""TabPFN on the user's own server: `get_model()` with a TabPFN server set.

The requests go over real HTTP to a fake server (`tests/fake_tabpfn_server.py`),
through `tabpfn_client.hosted`, as they would to a TabPFN container.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

import autofit.core.models as models
from autofit import settings
from autofit.core import server_cv, usage
from autofit.core.models import ServerError, get_model
from tests.fake_tabpfn_server import (
    Answer,
    FakeSageMakerRuntime,
    FakeServer,
    fake_tabpfn_server,
)

X = pd.DataFrame(
    {
        "a": [0.1, 0.5, np.nan, 0.9, 0.3, 0.7],
        "region": ["n", "s", "n", "e", "s", "n"],
        "w": [1.0, 2.0, 1.0, 1.0, 3.0, 1.0],
    }
)
y = pd.Series(["no", "yes", "no", "yes", "no", "yes"])


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    """A fake TabPFN server, set as the one Autofit uses; no waits between retries."""
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    with fake_tabpfn_server() as fake:
        monkeypatch.setenv(settings.URL_VARIABLE, fake.url)
        yield fake


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test_get_model__server_set__the_server_model_with_autofits_settings(
    server: FakeServer, name: str
) -> None:
    model = get_model(name)
    params = model.get_params()

    assert isinstance(model, models.allowed_model_classes())
    assert type(model) is models.SERVER_MODEL_REGISTRY[name]
    assert params["model_version"] == "v4" and params["tabpfn_systems"] == []
    assert params["n_estimators"] == 4 and params["payload_format"] == "parquet"
    assert params["model_path"] is None and "endpoint_url" not in params
    assert not server_cv.supported(Pipeline([("model", model)]))


def test_predict__what_the_server_gets__autofits_request(server: FakeServer) -> None:
    server.prediction = [0.25, 0.75]
    model = get_model(
        "tabpfn",
        categorical_features=["region"],
        sample_weight_column="w",
        softmax_temperature=0.9,
    )
    model.fit(X, y)
    proba = model.predict_proba(X.iloc[:2])

    sent = server.requests[0]
    config = sent["task_config"]["tabpfn_config"]
    assert proba.shape == (2, 2)
    assert sent["model_version"] == "v4" and sent["tabpfn_systems"] == []
    assert config["categorical_features_indices"] == [1]  # `w` is not a feature
    assert config["softmax_temperature"] == 0.9
    assert config["inference_config"] == {
        "TRANSFORM_TEXT": False,
        "TRANSFORM_DATES": False,
    }
    assert "model_path" not in config and "presets" not in config
    assert sent["sample_weight"] == [1.0, 2.0, 1.0, 1.0, 3.0, 1.0]
    assert "Authorization" not in server.headers[0]


def test_predict__presets_and_output_type__sent_to_the_server(
    server: FakeServer,
) -> None:
    model = get_model("tabpfn-regressor", presets="zero_inflated", output_type="median")
    model.fit(X[["a"]], np.arange(6.0))
    model.predict(X[["a"]])

    sent = server.requests[0]["task_config"]
    assert sent["tabpfn_config"]["presets"] == "zero_inflated"
    assert sent["predict_params"]["output_type"] == "median"


def test_pickle__keeps_no_address__predicts_on_the_server_set_where_it_runs(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = Pipeline([("id", FunctionTransformer()), ("model", get_model("tabpfn"))])
    pipeline.fit(X[["a"]], y)
    blob = pickle.dumps(clone(pipeline).fit(X[["a"]], y))
    assert server.url.encode() not in blob and b"127.0.0.1" not in blob

    with fake_tabpfn_server() as moved:
        monkeypatch.setenv(settings.URL_VARIABLE, moved.url)
        pickle.loads(blob).predict(X[["a"]])
    assert len(moved.requests) == 1 and not server.requests


def test_predict__busy_server__retried_as_its_retry_after_asks(
    server: FakeServer,
) -> None:
    busy = Answer(503, {"message": "at the request limit"}, {"Retry-After": "1"})
    server.answers = [busy, busy]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    assert len(model.predict(X[["a"]])) == 6
    assert len(server.requests) == 3


def test_predict__refused_request__a_server_error_with_its_message_at_once(
    server: FakeServer,
) -> None:
    server.answers = [
        Answer(422, {"message": "Config overrides not allowed for: model_path"})
    ]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError) as e:
        model.predict(X[["a"]])
    assert str(e.value) == (
        f"the TabPFN server at {server.url}/predict answered HTTP 422: Config "
        "overrides not "
        "allowed for: model_path"
    )
    assert len(server.requests) == 1


def test_predict__server_fails_the_request__not_retried(
    server: FakeServer,
) -> None:
    server.answers = [Answer(500, ["out of memory"])]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError) as e:
        model.predict(X[["a"]])
    # A body that is JSON but not an object: its text is the reason.
    assert str(e.value) == (
        f"the TabPFN server at {server.url}/predict answered HTTP 500: "
        '["out of memory"]'
    )
    assert len(server.requests) == 1


def test_call_with_retry__server_timeout__not_sent_again() -> None:
    calls: list[bool] = []

    def fit() -> None:
        calls.append(True)
        raise httpx.ReadTimeout("the fit took longer than timeout_s")

    with pytest.raises(httpx.ReadTimeout):
        models._call_with_retry(fit, server=True)
    assert len(calls) == 1


def test_predict__server_down__a_few_tries_then_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    monkeypatch.setenv(settings.URL_VARIABLE, "http://127.0.0.1:9")
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(
        ServerError, match=r"^no answer from the TabPFN server at http://127.0.0.1:9"
    ):
        model.predict(X[["a"]])


def test_api_model__with_a_server_set__refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_model = get_model("tabpfn-regressor")  # no server set yet: the API's
    monkeypatch.setenv(settings.URL_VARIABLE, "http://gpu-box:8080")
    called: list[bool] = []

    with pytest.raises(ServerError, match="does not call the Prior Labs TabPFN API"):
        models._call_with_retry(lambda: called.append(True))
    assert not called
    assert isinstance(api_model, models._TabPFNRegressor)


def test_server_model__with_the_api_set__says_to_set_the_server(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))
    monkeypatch.setenv(settings.URL_VARIABLE, "api")

    with pytest.raises(ServerError, match="built on a TabPFN server"):
        model.predict(X[["a"]])


def test_usage__on_a_server__no_limit_and_no_call_to_the_api(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(usage, "_ask", lambda call: pytest.fail("asked the API"))
    assert usage.tokens_left() == usage.TokensLeft(None, None, None)
    assert usage.experiment_tokens(1000, 10, 8, 8) is None


def test_settings__the_tests_start_on_the_api(tmp_path: Path) -> None:
    # conftest keeps the user's own settings out: no test runs on their server.
    assert settings.tabpfn() == settings.TabPFN(None, "default")


def test_predict__an_endpoint_with_a_key__sent_as_bearer_never_kept(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.key = "s3cret"
    monkeypatch.setenv(settings.KEY_VARIABLE, "s3cret")
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))
    model.predict(X[["a"]])

    assert server.headers[0]["Authorization"] == "Bearer s3cret"
    assert b"s3cret" not in pickle.dumps(model)


def test_predict__azure_wraps_the_containers_error__its_code_and_trace_said(
    server: FakeServer,
) -> None:
    server.answers = [
        Answer(
            424,
            {"message": "y has NaN", "error_code": "USER_ERROR", "trace_id": "t-1"},
        )
    ]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError) as e:
        model.predict(X[["a"]])
    assert str(e.value) == (
        f"the TabPFN server at {server.url}/predict answered HTTP 424 USER_ERROR: "
        "y has NaN (trace t-1)"
    )


def test_predict__a_retryable_code_in_azures_wrapping__retried(
    server: FakeServer,
) -> None:
    server.answers = [Answer(424, {"message": "busy", "error_code": "BUSY"})]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    assert len(model.predict(X[["a"]])) == 6
    assert len(server.requests) == 2


def test_predict__internal_error_and_a_test_prediction_fails_too__endpoint_broken(
    server: FakeServer,
) -> None:
    broken = Answer(424, {"message": "boom", "error_code": "INTERNAL_ERROR"})
    server.answers = [broken, broken]  # the request, then the test prediction
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(models.EndpointBroken, match="fails every request"):
        model.predict(X[["a"]])
    assert len(server.requests) == 2


def test_predict__internal_error_the_requests_own__a_server_error_only(
    server: FakeServer,
) -> None:
    server.answers = [Answer(500, {"message": "bad", "error_code": "INTERNAL_ERROR"})]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError) as e:
        model.predict(X[["a"]])
    assert not isinstance(e.value, models.EndpointBroken)
    assert len(server.requests) == 2  # the test prediction answered


@pytest.mark.parametrize(
    ("url", "variable", "cap"),
    [
        ("http://gpu-box:8080", "", None),
        ("https://ep.eastus.inference.ml.azure.com/predict", "", 3),
        ("https://ep.eastus.inference.ai.azure.com/score", "", 3),
        ("sagemaker://us-east-1/ep", "", 1),
        ("sagemaker://us-east-1/ep", "4", 4),
    ],
)
def test_concurrency__per_platform__the_variable_first(
    url: str, variable: str, cap: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOFIT_TABPFN_CONCURRENCY", variable)
    endpoint = settings.TabPFN(settings.normalize_url(url), "file")
    assert models._concurrency(endpoint) == cap


@pytest.mark.parametrize(
    ("url", "timeout_s"),
    [
        ("https://ep.eastus.inference.ml.azure.com/predict", models._AZURE_TIMEOUT_S),
        ("https://ep.eastus.inference.ai.azure.com/score", models._AZURE_TIMEOUT_S),
        ("http://gpu-box:8080", models._SERVER_TIMEOUT_S),
    ],
)
def test_get_model__azure_ml_and_foundry__azures_timeout(
    url: str, timeout_s: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(settings.URL_VARIABLE, url)
    assert models.get_model("tabpfn").timeout_s == timeout_s


@pytest.fixture
def sagemaker(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[FakeServer, FakeSageMakerRuntime]]:
    """A SageMaker endpoint set, whose runtime client sends to a fake server."""
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    with fake_tabpfn_server() as fake:
        runtime = FakeSageMakerRuntime(fake, "eu-west-1")
        monkeypatch.setenv(settings.URL_VARIABLE, "sagemaker://eu-west-1/tabpfn-4")
        monkeypatch.setattr(
            models._SageMakerMixin, "_runtime_client", lambda self: runtime
        )
        yield fake, runtime


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test_get_model__sagemaker_set__the_sagemaker_model(
    sagemaker: tuple[FakeServer, FakeSageMakerRuntime], name: str
) -> None:
    model = get_model(name)
    assert isinstance(model, models.allowed_model_classes())
    assert type(model) is models.SAGEMAKER_MODEL_REGISTRY[name]
    assert "endpoint_name" not in model.get_params()
    assert model.endpoint_name == "tabpfn-4" and model.region_name == "eu-west-1"


def test_predict__on_sagemaker__the_request_an_http_endpoint_gets(
    sagemaker: tuple[FakeServer, FakeSageMakerRuntime],
) -> None:
    server, runtime = sagemaker
    server.prediction = [0.25, 0.75]
    model = get_model("tabpfn", categorical_features=["region"], presets="default")
    model.fit(X[["a", "region"]], y)
    proba = model.predict_proba(X[["a", "region"]].iloc[:2])

    sent = server.requests[0]
    config = sent["task_config"]["tabpfn_config"]
    assert proba.shape == (2, 2) and runtime.endpoints == ["tabpfn-4"]
    assert sent["model_version"] == "v4" and sent["tabpfn_systems"] == []
    assert config["categorical_features_indices"] == [1]
    assert config["presets"] == "default" and "model_path" not in config
    assert config["inference_config"] == {
        "TRANSFORM_TEXT": False,
        "TRANSFORM_DATES": False,
    }


def test_predict__sagemakers_model_error__the_containers_reason(
    sagemaker: tuple[FakeServer, FakeSageMakerRuntime],
) -> None:
    server, _ = sagemaker
    server.answers = [
        Answer(400, {"message": "too many rows", "error_code": "USER_ERROR"})
    ]
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError) as e:
        model.predict(X[["a"]])
    assert str(e.value) == (
        "the SageMaker endpoint tabpfn-4 in eu-west-1 answered HTTP 400 USER_ERROR: "
        "too many rows"
    )


def test_pickle__on_sagemaker__no_client_and_no_endpoint_kept(
    sagemaker: tuple[FakeServer, FakeSageMakerRuntime],
) -> None:
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))
    model.predict(X[["a"]])
    blob = pickle.dumps(model)
    assert b"tabpfn-4" not in blob and b"eu-west-1" not in blob
    assert len(pickle.loads(blob).predict(X[["a"]])) == 6


def test_sagemaker_model__with_an_http_endpoint_set__says_so(
    sagemaker: tuple[FakeServer, FakeSageMakerRuntime],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))
    monkeypatch.setenv(settings.URL_VARIABLE, "http://gpu-box:8080")
    with pytest.raises(ServerError, match="built on a SageMaker endpoint"):
        model.predict(X[["a"]])


def test_predict__on_sagemaker_with_an_aws_profile_not_there__says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(settings.URL_VARIABLE, "sagemaker://eu-west-1/tabpfn-4")
    monkeypatch.setenv("AWS_PROFILE", "not-there")
    model = get_model("tabpfn-regressor").fit(X[["a"]], np.arange(6.0))

    with pytest.raises(ServerError, match="AWS cannot reach the SageMaker endpoint"):
        model.predict(X[["a"]])
