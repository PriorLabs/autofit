import threading
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autofit import hooks
from autofit.core import models, server_cv
from autofit.core.models import get_model


def test__supported__non_tabpfn_model__is_false() -> None:
    from sklearn.linear_model import LogisticRegression

    assert server_cv.supported(Pipeline([("model", get_model("tabpfn"))]))
    assert not server_cv.supported(Pipeline([("model", LogisticRegression())]))


def test__as_frame__array_with_columns__string_names_and_fresh_index() -> None:
    frame = server_cv._as_frame(np.ones((2, 2)), columns=pd.Index([0, 1]))

    assert list(frame.columns) == ["0", "1"]
    assert list(frame.index) == [0, 1]


class _Doubler(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: object = None) -> "_Doubler":  # noqa: N803
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        return X * 2


def test__fit_transform_prefix__step_without_fitted_attributes__transforms_both() -> (
    None
):
    X_train = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=[5, 6, 7])
    X_val = pd.DataFrame({"a": [4.0]}, index=[9])
    prefix = [
        ("double", _Doubler()),
        ("skip", "passthrough"),
        ("scale", StandardScaler()),
    ]

    out_train, out_val = server_cv._fit_transform_prefix(
        prefix, X_train, pd.Series([0, 1, 0]), X_val
    )

    np.testing.assert_allclose(out_train["0"], [-1.224745, 0.0, 1.224745], rtol=1e-5)
    np.testing.assert_allclose(out_val["0"], [2.449490], rtol=1e-5)
    assert list(out_val.index) == [0]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, True), ("1", True), ("0", False), ("off", False), ("false", False)],
)
def test__enabled__on_by_default__off_by_setting(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
) -> None:
    if value is None:
        monkeypatch.delenv("AUTOFIT_SERVER_CV", raising=False)
    else:
        monkeypatch.setenv("AUTOFIT_SERVER_CV", value)

    assert server_cv.enabled() is expected


def _folds(n_rows: int, n_folds: int) -> list[server_cv.Fold]:
    rows = np.arange(n_rows)
    return [
        (0, k, n_folds, np.setdiff1d(rows, val), val)
        for k, val in enumerate(np.array_split(rows, n_folds))
    ]


class _IndexChecker(TransformerMixin, BaseEstimator):
    """Fails unless the targets are labelled like the rows they belong to."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_IndexChecker":  # noqa: N803
        assert X.index.equals(y.index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        return X


def _client_cv(
    monkeypatch: pytest.MonkeyPatch, model: Any, outcome: Any = None
) -> dict[str, Any]:
    """Replace the client's `cross_val_predict_splits`; record what it is sent.

    It returns one row of 0.5 per test row and class, or runs `outcome(splits)`.
    """
    sent: dict[str, Any] = {"retried": 0}

    def fake(self: Any, splits: list[Any], **kwargs: Any) -> list[np.ndarray]:
        sent.update(kwargs, splits=splits)
        if outcome is not None:
            return outcome(splits)
        return [np.full((len(x_test), 2), 0.5) for _, _, x_test in splits]

    def retry(fn: Any) -> Any:
        sent["retried"] += 1
        return fn()

    monkeypatch.setattr(type(model), "cross_val_predict_splits", fake)
    monkeypatch.setattr(server_cv, "_call_with_retry", retry)
    return sent


def test__cross_val_predict_splits__fitted_steps__each_fold_sent_through_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = get_model("tabpfn", categorical_features=["c"])
    sent = _client_cv(monkeypatch, model)
    X = pd.DataFrame(
        {"a": np.arange(9.0), "c": list("xyzxyzxyz")}, index=np.arange(100, 109)
    )
    y = pd.Series([0, 1] * 4 + [0], index=X.index)
    folds = _folds(9, 3)
    pipeline = Pipeline([("check", _IndexChecker()), ("model", model)])

    outputs, meta = server_cv.cross_val_predict_splits(
        pipeline,
        X,
        y,
        folds,
        is_classification=True,
        workers=2,
        timeout_s=60,
    )

    assert sent["retried"] == 1
    assert sent["method"] == "predict_proba"
    assert sent["categorical_features_indices"] == [[1], [1], [1]]
    for (_, _, _, train, val), (x_train, y_train, x_test), output in zip(
        folds, sent["splits"], outputs, strict=True
    ):
        assert x_train["a"].tolist() == X["a"].iloc[train].tolist()
        assert y_train.tolist() == y.iloc[train].tolist()
        assert len(x_test) == len(val) == len(output)
    assert meta["jobs"] == 1
    assert set(meta) == {"prepare_s", "job_s", "jobs"}


def test__cross_val_predict_splits__regressor__sends_the_output_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = get_model("tabpfn-regressor", output_type="median")
    sent = _client_cv(
        monkeypatch, model, lambda splits: [np.zeros(len(x)) for _, _, x in splits]
    )
    X = pd.DataFrame({"a": np.arange(6.0)})

    server_cv.cross_val_predict_splits(
        Pipeline([("model", model)]),
        X,
        pd.Series(np.arange(6.0)),
        _folds(6, 2),
        is_classification=False,
        workers=1,
        timeout_s=60,
    )

    assert sent["output_type"] == "median"
    assert sent["categorical_features_indices"] == [None, None]


def test__cross_val_predict_splits__job_past_its_time__job_timeout_and_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    scopes: list[threading.Event | None] = []

    def hang(splits: list[Any]) -> list[np.ndarray]:
        scopes.append(getattr(models._scope, "event", None))
        release.wait(10)
        return []

    model = get_model("tabpfn-regressor")
    _client_cv(monkeypatch, model, hang)

    with pytest.raises(server_cv.JobTimeout):
        server_cv.cross_val_predict_splits(
            Pipeline([("model", model)]),
            pd.DataFrame({"a": np.arange(4.0)}),
            pd.Series(np.arange(4.0)),
            _folds(4, 2),
            is_classification=False,
            workers=1,
            timeout_s=0.2,
        )

    release.set()
    (scope,) = scopes
    assert scope is not None and scope.is_set()


def test__cross_val_predict_splits__slow_transform__job_ends_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    release = threading.Event()

    def hang(splits: list[Any]) -> list[np.ndarray]:
        release.wait(10)
        return []

    class _Slow(_Doubler):
        def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
            time.sleep(0.3)
            return super().transform(X)

    model = get_model("tabpfn-regressor")
    _client_cv(monkeypatch, model, hang)

    started = time.time()
    try:
        # The job alone may take 60 s, but the command must end 1 s from now,
        # and the transform takes part of that.
        with pytest.raises(server_cv.JobTimeout):
            server_cv.cross_val_predict_splits(
                Pipeline([("slow", _Slow()), ("model", model)]),
                pd.DataFrame({"a": np.arange(4.0)}),
                pd.Series(np.arange(4.0)),
                _folds(4, 2),
                is_classification=False,
                workers=1,
                timeout_s=60,
                deadline=started + 1.0,
            )
    finally:
        release.set()
    assert time.time() - started < 3


def test__cross_val_predict_splits__stop_while_the_job_runs__stopped_and_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    scopes: list[threading.Event | None] = []

    def hang(splits: list[Any]) -> list[np.ndarray]:
        scopes.append(getattr(models._scope, "event", None))
        hooks.send_command({"type": "stop"})
        release.wait(10)
        return []

    model = get_model("tabpfn-regressor")
    _client_cv(monkeypatch, model, hang)

    try:
        with hooks.stoppable(), pytest.raises(hooks.Stopped):
            server_cv.cross_val_predict_splits(
                Pipeline([("model", model)]),
                pd.DataFrame({"a": np.arange(4.0)}),
                pd.Series(np.arange(4.0)),
                _folds(4, 2),
                is_classification=False,
                workers=1,
                timeout_s=60,
            )
    finally:
        release.set()
        hooks.reset()
    (scope,) = scopes
    assert scope is not None and scope.is_set()


def test__within__stopped_before_the_call__call_never_made() -> None:
    made: list[int] = []
    hooks.send_command({"type": "stop"})

    try:
        with hooks.stoppable(), pytest.raises(hooks.Stopped):
            server_cv._within(60, lambda: made.append(1))
    finally:
        hooks.reset()

    assert not made


def test__within__call_returns_after_a_stop__result_kept() -> None:
    import time

    def finish() -> str:
        hooks.send_command({"type": "stop"})
        time.sleep(0.2)  # returns within the stop's poll
        return "outputs"

    try:
        with hooks.stoppable():
            result = server_cv._within(60, finish)
    finally:
        hooks.reset()

    assert result == "outputs"


def test__cross_val_predict_splits__job_fails__its_error_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(splits: list[Any]) -> list[np.ndarray]:
        raise RuntimeError("[HTTP 422] refused")

    model = get_model("tabpfn-regressor")
    _client_cv(monkeypatch, model, fail)

    with pytest.raises(RuntimeError, match="422"):
        server_cv.cross_val_predict_splits(
            Pipeline([("model", model)]),
            pd.DataFrame({"a": np.arange(4.0)}),
            pd.Series(np.arange(4.0)),
            _folds(4, 2),
            is_classification=False,
            workers=1,
            timeout_s=60,
        )


class _RowIndexWeight(TransformerMixin, BaseEstimator):
    """Adds a weight column: each row's `a`, minus the largest `a` it was fitted on.

    So a training row's weight shows which rows the step was fitted on.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> "_RowIndexWeight":  # noqa: N803
        self.top_ = X["a"].max()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        return X.assign(w=X["a"] - self.top_ + 100.0)


@pytest.mark.parametrize("param", ["sample_weight", "label_reliability"])
def test__cross_val_predict_splits__weight_column__training_rows_weights_per_split(
    monkeypatch: pytest.MonkeyPatch, param: str
) -> None:
    model = get_model("tabpfn", **{f"{param}_column": "w"})
    sent = _client_cv(monkeypatch, model)
    X = pd.DataFrame({"a": np.arange(9.0)})
    folds = _folds(9, 3)

    server_cv.cross_val_predict_splits(
        Pipeline([("weight", _RowIndexWeight()), ("model", model)]),
        X,
        pd.Series([0, 1] * 4 + [0]),
        folds,
        is_classification=True,
        workers=2,
        timeout_s=60,
    )

    other = "label_reliability" if param == "sample_weight" else "sample_weight"
    assert other not in sent
    for (_, _, _, train, _), (x_train, _, x_test), weights in zip(
        folds, sent["splits"], sent[param], strict=True
    ):
        a = X["a"].iloc[train].to_numpy()
        np.testing.assert_array_equal(weights, a - a.max() + 100.0)
        assert list(x_train.columns) == list(x_test.columns) == ["a"]


def test__cross_val_predict_splits__no_weight_columns__no_weights_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = get_model("tabpfn")
    sent = _client_cv(monkeypatch, model)

    server_cv.cross_val_predict_splits(
        Pipeline([("weight", _RowIndexWeight()), ("model", model)]),
        pd.DataFrame({"a": np.arange(6.0)}),
        pd.Series([0, 1] * 3),
        _folds(6, 2),
        is_classification=True,
        workers=1,
        timeout_s=60,
    )

    assert "sample_weight" not in sent and "label_reliability" not in sent
    assert list(sent["splits"][0][0].columns) == ["a", "w"]


def test__cross_val_predict_splits__large_table__jobs_in_turn_each_holding_its_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import weakref

    jobs: list[list[float]] = []
    held: list[weakref.ref] = []
    timeouts: list[float] = []

    def job(splits: list[Any]) -> list[np.ndarray]:
        gc.collect()
        # The earlier jobs' transformed folds are gone before this one's are sent.
        assert all(ref() is None for ref in held)
        held.extend(weakref.ref(x_train) for x_train, _, _ in splits)
        jobs.append([float(x_test["a"].iloc[0]) for _, _, x_test in splits])
        return [x_test["a"].to_numpy() * 2 for _, _, x_test in splits]

    within = server_cv._within

    def timed(timeout_s: float, call: Any) -> Any:
        timeouts.append(timeout_s)
        return within(timeout_s, call)

    model = get_model("tabpfn-regressor")
    _client_cv(monkeypatch, model, job)
    monkeypatch.setattr(server_cv, "_within", timed)
    X = pd.DataFrame({"a": np.arange(12.0)})
    folds = _folds(12, 6)

    outputs, meta = server_cv.cross_val_predict_splits(
        Pipeline([("double", _Doubler()), ("model", model)]),
        X,
        pd.Series(np.arange(12.0)),
        folds,
        is_classification=False,
        workers=2,
        timeout_s=60,
        folds_per_job=4,
    )

    # Two jobs of even size: 3 and 3, not 4 and 2.
    assert jobs == [[0.0, 4.0, 8.0], [12.0, 16.0, 20.0]]
    for (_, _, _, _, val), output in zip(folds, outputs, strict=True):
        np.testing.assert_array_equal(output, X["a"].iloc[val].to_numpy() * 4)
    assert meta["jobs"] == 2
    # The jobs share the time: the second gets what the first left.
    assert timeouts[0] == 60
    assert timeouts[1] < 60


def test__cross_val_predict_splits__job_without_a_class__columns_of_every_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def job(splits: list[Any]) -> list[np.ndarray]:
        # Each class's column holds the class + 1, so its place shows.
        classes = np.unique(np.concatenate([y for _, y, _ in splits]))
        return [np.tile(classes + 1.0, (len(x), 1)) for _, _, x in splits]

    model = get_model("tabpfn")
    _client_cv(monkeypatch, model, job)
    X = pd.DataFrame({"a": np.arange(6.0)})
    # Class 2 is only in the first fold's validation rows: that fold's job never
    # sees it.
    y = pd.Series([2, 0, 0, 1, 1, 0])

    outputs, meta = server_cv.cross_val_predict_splits(
        Pipeline([("model", model)]),
        X,
        y,
        _folds(6, 3),
        is_classification=True,
        workers=1,
        timeout_s=60,
        folds_per_job=1,
    )

    assert meta["jobs"] == 3
    np.testing.assert_array_equal(outputs[0], [[1.0, 2.0, 0.0]] * 2)
    np.testing.assert_array_equal(outputs[1], [[1.0, 2.0, 3.0]] * 2)
    np.testing.assert_array_equal(outputs[2], [[1.0, 2.0, 3.0]] * 2)


def test__cross_val_predict_splits__time_used_up__next_job_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    sent: list[int] = []

    def slow(splits: list[Any]) -> list[np.ndarray]:
        sent.append(len(splits))
        time.sleep(0.3)
        return [np.zeros(len(x)) for _, _, x in splits]

    model = get_model("tabpfn-regressor")
    _client_cv(monkeypatch, model, slow)

    with pytest.raises(server_cv.JobTimeout):
        server_cv.cross_val_predict_splits(
            Pipeline([("model", model)]),
            pd.DataFrame({"a": np.arange(6.0)}),
            pd.Series(np.arange(6.0)),
            _folds(6, 3),
            is_classification=False,
            workers=1,
            timeout_s=0.2,
            folds_per_job=1,
        )

    assert sent == [1]  # the first job used the time; no other was sent


def test__cross_val_predict_splits__later_job_fails__later_job_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def second_fails(splits: list[Any]) -> list[np.ndarray]:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("[HTTP 500] job failed")
        return [np.zeros(len(x)) for _, _, x in splits]

    model = get_model("tabpfn-regressor")
    _client_cv(monkeypatch, model, second_fails)

    with pytest.raises(server_cv.LaterJobFailed, match="job 2/3 failed after 1 fold"):
        server_cv.cross_val_predict_splits(
            Pipeline([("model", model)]),
            pd.DataFrame({"a": np.arange(6.0)}),
            pd.Series(np.arange(6.0)),
            _folds(6, 3),
            is_classification=False,
            workers=1,
            timeout_s=60,
            folds_per_job=1,
        )

    assert len(calls) == 2
