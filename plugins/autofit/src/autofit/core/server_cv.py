"""Cross-validation as one TabPFN API job: every split runs on the server.

The per-fold path makes a fit and a predict call for each split. Here each split's
steps before the model are fitted locally on its training rows, and the client's
`cross_val_predict_splits()` uploads every transformed split and fits and predicts
the model on all of them in one job.

On by default; `AUTOFIT_SERVER_CV=0` turns it off. When the job cannot run or
fails, `evaluate()` runs the splits one by one instead.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from tabpfn_client.estimator import TabPFNClassifier, TabPFNRegressor

from autofit import hooks
from autofit.core.models import _call_with_retry, cancel_scope
from autofit.core.unlabeled import providing

Fold = tuple[int, int, int, np.ndarray, np.ndarray]


class JobTimeout(TimeoutError):
    """A cross-validation job that did not finish within the experiment's time."""


def enabled() -> bool:
    """On unless `AUTOFIT_SERVER_CV` turns it off."""
    return os.environ.get("AUTOFIT_SERVER_CV", "").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def supported(pipeline: Pipeline) -> bool:
    """Whether the pipeline ends in a TabPFN API model, which the server can run."""
    return isinstance(pipeline.steps[-1][1], (TabPFNClassifier, TabPFNRegressor))


def _as_frame(X: object, columns: pd.Index | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(X)
    if columns is not None:
        frame.columns = columns
    frame.columns = [str(c) for c in frame.columns]
    return frame.reset_index(drop=True)


def _fit_transform_prefix(
    prefix: list[tuple[str, object]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fresh copies of the steps fitted on the training rows, applied to both sets.

    Each step is fitted and applied on its own: a `Pipeline` of them refuses to
    transform when its last step stores no fitted attributes.
    """
    steps = [clone(s) for _, s in prefix if s is not None and s != "passthrough"]
    for step in steps:
        X_train = step.fit_transform(X_train, y_train)
    for step in steps:
        X_val = step.transform(X_val)
    X_train = _as_frame(X_train)
    return X_train, _as_frame(X_val, columns=X_train.columns)


def _within(timeout_s: float, call: Any) -> Any:
    """`call()` under a cancel scope, given up after `timeout_s` (`JobTimeout`).

    It runs on a daemon thread: once given up, it makes no further retry, but the
    attempt in flight runs on, holding its data, until the client returns; the
    server finishes a submitted job either way. A stop (`hooks.check_stop`) gives
    it up the same way, with `hooks.Stopped`; a call that has returned is kept.
    """
    hooks.check_stop()  # before the upload and the job's submission
    ended = threading.Event()
    outcome: dict[str, Any] = {}

    def run() -> None:
        with cancel_scope(ended):
            try:
                outcome["value"] = call()
            except BaseException as e:
                outcome["error"] = e

    thread = threading.Thread(target=run, name="server-cv", daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout_s
    try:
        while thread.is_alive() and time.monotonic() < deadline:
            thread.join(min(1.0, deadline - time.monotonic()))
            if thread.is_alive():
                hooks.check_stop()
    finally:
        ended.set()
    if thread.is_alive():
        raise JobTimeout(f"the server CV job did not finish within {timeout_s:.0f}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def cross_val_predict_splits(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[Fold],
    *,
    is_classification: bool,
    workers: int,
    timeout_s: float,
    deadline: float | None = None,
    unlabeled: bool = False,
) -> tuple[list[np.ndarray], dict]:
    """Per fold, the predictions for its validation rows, and job metadata.

    `workers` splits are transformed at once: each holds its own copy of the
    table. The job gets `timeout_s` once the splits are transformed (`JobTimeout`),
    and never runs past `deadline` (a `time.time()`), which counts the transform.

    Each fold's steps before the model are fitted here on its training rows and
    transform its training and validation rows; the server fits and predicts the
    model on every transformed fold in one job, with the model's
    `categorical_features` resolved on each fold's columns, and the row weights
    of each fold's training rows (`_RowWeightsMixin`). With `unlabeled`, the
    steps also get each fold's validation rows, without the target
    (`unlabeled_rows`). A classifier's output has one column per class of any
    fold's training rows, sorted; a regressor's is one value per row.
    """
    prefix = pipeline.steps[:-1]
    model = pipeline.steps[-1][1]
    # The targets keep the rows' labels, so steps that align on the index see
    # each row's own target.
    y = pd.Series(np.asarray(y), index=X.index, name=getattr(y, "name", None))

    def prepare(
        fold: Fold,
    ) -> tuple[tuple[pd.DataFrame, pd.Series, pd.DataFrame], dict[str, np.ndarray]]:
        _, _, _, train_idx, val_idx = fold
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y.iloc[train_idx]
        if prefix:
            # With a test set, the steps also see the validation rows, without
            # their target (`unlabeled_rows`).
            with providing(X_val if unlabeled else None):
                X_train, X_val = _fit_transform_prefix(prefix, X_train, y_train, X_val)
        # The weights of the training rows go with the split, as the model's own
        # fit takes them; the validation rows' weight columns are dropped.
        X_train, weights = model.split_row_weights(_as_frame(X_train))
        X_val = model.drop_row_weights(_as_frame(X_val))
        return (X_train, y_train.reset_index(drop=True), X_val), weights

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(folds)))) as pool:
        prepared_folds = list(pool.map(prepare, folds))
    prepared = time.monotonic()
    splits = [split for split, _ in prepared_folds]

    kwargs: dict[str, Any] = (
        {"method": "predict_proba"}
        if is_classification
        else {"output_type": getattr(model, "output_type", None) or "mean"}
    )
    for param in model.weight_columns():
        kwargs[param] = [weights[param] for _, weights in prepared_folds]
    resolve = getattr(model, "_resolve_categorical_indices", None)
    categorical = [resolve(x) if resolve else None for x, _, _ in splits]
    if deadline is not None:
        timeout_s = max(1.0, min(timeout_s, deadline - time.time()))
    outputs = _within(
        timeout_s,
        lambda: _call_with_retry(
            lambda: clone(model).cross_val_predict_splits(
                splits, categorical_features_indices=categorical, **kwargs
            )
        ),
    )
    meta = {
        "prepare_s": round(prepared - started, 2),
        "job_s": round(time.monotonic() - prepared, 2),
    }
    return outputs, meta
