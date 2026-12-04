"""The open-weights backends: model choice, encoding, and `autofit-serve`."""

import threading
from collections.abc import Iterator

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from autofit import backend
from autofit.core import models, open_models
from autofit.serve import _Server

from . import tabpfn_fake as serve_fakes


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Server]:
    """`autofit-serve` on a free port with a fake TabPFN, and the remote backend."""
    serve_fakes.install(monkeypatch)
    srv = _Server(("127.0.0.1", 0), model="v3.5", device="cpu", token="s3cret")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("AUTOFIT_BACKEND", "remote")
    monkeypatch.setenv(
        "AUTOFIT_REMOTE_URL", f"http://127.0.0.1:{srv.server_address[1]}"
    )
    monkeypatch.setenv("AUTOFIT_REMOTE_TOKEN", "s3cret")
    yield srv
    srv.shutdown()
    srv.server_close()


def _table(n: int = 60, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "kind": rng.choice(["x", "y", "z"], size=n),
            "flag": rng.random(n) < 0.5,
        }
    )
    y = np.where(X["a"] > 0, "yes", "no")
    return X, y


def test_backend_default_and_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    assert backend.name() == "api" and backend.problem() is None
    monkeypatch.setenv("AUTOFIT_BACKEND", "gpu")
    with pytest.raises(ValueError, match="not one of"):
        backend.name()
    assert "not one of" in backend.problem()


def test_remote_needs_a_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOFIT_BACKEND", "remote")
    assert "AUTOFIT_REMOTE_URL" in backend.problem()


def test_get_model_on_remote_backend_keeps_params_through_clone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTOFIT_BACKEND", "remote")
    model = models.get_model(
        "tabpfn-regressor", categorical_features=["kind"], output_type="median"
    )
    assert isinstance(model, models._RemoteTabPFNRegressor)
    assert isinstance(model, models.allowed_model_classes())
    copy = clone(model)
    assert copy.categorical_features == ["kind"] and copy.output_type == "median"
    params = copy.tabpfn_params
    assert params["n_estimators"] == models.N_ESTIMATORS
    assert "model_path" not in params and "paper_version" not in params
    with pytest.raises(ValueError, match="fixed"):
        models.get_model("tabpfn", n_estimators=16)


def test_encode_frame_codes_strings_and_marks_unseen_missing() -> None:
    X = pd.DataFrame(
        {"n": [1.0, 2.0, np.nan], "s": ["b", "a", None], "f": [True, False, True]}
    )
    train, categories = open_models.encode_frame(X)
    assert categories == {"s": ["a", "b"]}
    np.testing.assert_array_equal(train[:, 1], [1.0, 0.0, np.nan])
    np.testing.assert_array_equal(train[:, 2], [1.0, 0.0, 1.0])
    test, _ = open_models.encode_frame(
        pd.DataFrame({"n": [3.0], "s": ["c"], "f": [False]}), categories
    )
    assert np.isnan(test[0, 1])


def test_unpack_refuses_pickled_objects() -> None:
    import io

    buffer = io.BytesIO()
    np.savez(buffer, X=np.array([{"a": 1}], dtype=object))
    with pytest.raises(ValueError):
        open_models.unpack(buffer.getvalue())


def test_remote_classifier_round_trip(server: _Server) -> None:
    X, y = _table()
    model = models.get_model("tabpfn", categorical_features=["kind"])
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2) and np.allclose(proba.sum(axis=1), 1)
    assert set(model.predict(X)) <= {"no", "yes"}
    request = serve_fakes.LAST[-1]
    # `kind` (named) and the string column itself are categorical; `flag` is not.
    assert request["categorical"] == [1]
    assert request["classifier"] and request["X_train"].shape == (len(X), 3)
    # A pickled model predicts the same, with the training rows it kept.
    again = cloudpickle.loads(cloudpickle.dumps(model))
    np.testing.assert_allclose(again.predict_proba(X), proba)


def test_server_runs_every_model_on_one_thread(server: _Server) -> None:
    # Per-request handler threads each kept a malloc arena: memory grew per
    # request until the pod was killed. One worker thread keeps it flat.
    X, y = _table()
    model = models.get_model("tabpfn")
    model.fit(X, y)
    for _ in range(3):
        model.predict_proba(X)
    threads = {request["thread"] for request in serve_fakes.LAST[-3:]}
    assert len(threads) == 1 and threads.pop().startswith("gpu")
    assert server.served == 3


def test_remote_model_name_is_the_servers(server: _Server) -> None:
    assert models.model_name() == "TabPFN-3.5 (open weights)"
    assert models.MODEL_NAME == "TabPFN-4"


def test_open_weights_backends_fit_and_predict_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.core.evaluate import fit_workers, predict_workers

    assert fit_workers(1000) == 8  # the API
    for name in ("local", "remote"):
        monkeypatch.setenv("AUTOFIT_BACKEND", name)
        assert fit_workers(1000) == 1
    monkeypatch.setenv("AUTOFIT_BACKEND", "local")
    assert predict_workers(1000, n_members=5) == 1


def test_remote_regressor_passes_output_type_and_row_weights(server: _Server) -> None:
    X, _ = _table()
    X["w"] = np.linspace(1, 2, len(X))
    y = X["a"].to_numpy() * 3
    model = models.get_model("tabpfn-regressor", sample_weight_column="w")
    model.fit(X, y)
    pred = model.predict(X.drop(columns="w"), output_type="median")
    assert pred.shape == (len(X),)
    request = serve_fakes.LAST[-1]
    assert request["kind"] == "median" and request["X_train"].shape[1] == 3
    np.testing.assert_allclose(request["sample_weight"], X["w"])


def test_server_refuses_a_wrong_token(
    server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOFIT_REMOTE_TOKEN", "wrong")
    assert "refused" in backend.problem()
    X, y = _table()
    model = models.get_model("tabpfn").fit(X, y)
    with pytest.raises(RuntimeError, match="401"):
        model.predict_proba(X)
    monkeypatch.setenv("AUTOFIT_REMOTE_TOKEN", "s3cret")
    assert backend.problem() is None


def test_server_reports_a_failed_fit(
    server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serve_fakes, "FAIL", "out of memory")
    X, y = _table()
    model = models.get_model("tabpfn").fit(X, y)
    with pytest.raises(RuntimeError, match="out of memory"):
        model.predict_proba(X)


def test_local_backend_fits_once_and_pickles_without_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_fakes.install(monkeypatch)
    monkeypatch.setenv("AUTOFIT_BACKEND", "local")
    X, y = _table()
    model = models.get_model("tabpfn").fit(X, y)
    model.predict_proba(X)
    model.predict_proba(X)
    assert serve_fakes.FITS == 1
    state = cloudpickle.loads(cloudpickle.dumps(model)).__dict__
    assert "_model" not in state and "X_train_" in state
