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


# The folds of one job, transformed and serialized for upload, hold about two
# copies of the table each, all at once. A job gets as many folds as fit in this
# many cells of the input table (rows times columns): every fold of a table up to
# 6.25M cells (8 folds) in one job, one fold per job from 50M cells.
_CELLS_PER_JOB = 50_000_000


def folds_per_job(n_cells: int) -> int:
    """How many folds of a table of `n_cells` cells one server job takes.

    Each fold of a job is held, transformed, until the job is sent, so a job's
    memory grows with its folds; a large table is sent as several jobs, one after
    the other, each holding fewer folds.
    """
    return max(1, _CELLS_PER_JOB // max(n_cells, 1))


def _widen(
    output: np.ndarray, classes: np.ndarray, all_classes: np.ndarray
) -> np.ndarray:
    """A job's class probabilities with a column for each of `all_classes`.

    A job's output has a column for each class of its own folds' training rows;
    a class none of them has gets probability 0, as the server gives a class a
    fold's training rows lack.
    """
    if len(classes) == len(all_classes):
        return output
    wide = np.zeros((len(output), len(all_classes)), dtype=output.dtype)
    wide[:, np.searchsorted(all_classes, classes)] = output
    return wide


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

    The folds go to the server in jobs of `folds_per_job(X.size)`, one job after
    the other, so a large table never holds every fold at once. Within a job,
    `workers` splits are transformed at once. The jobs get `timeout_s` together,
    not counting the transforms (`JobTimeout`), and never run past `deadline` (a
    `time.time()`), which counts the transforms.

    Each fold's steps before the model are fitted here on its training rows and
    transform its training and validation rows; the server fits and predicts the
    model on every transformed fold of a job, with the model's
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

    kwargs: dict[str, Any] = (
        {"method": "predict_proba"}
        if is_classification
        else {"output_type": getattr(model, "output_type", None) or "mean"}
    )
    resolve = getattr(model, "_resolve_categorical_indices", None)
    size = folds_per_job(X.size)
    jobs = [folds[i : i + size] for i in range(0, len(folds), size)]
    all_classes = (
        np.unique(np.concatenate([np.unique(y.iloc[f[3]]) for f in folds]))
        if is_classification and len(jobs) > 1
        else None
    )

    def run(job: list[Fold], time_left: float) -> tuple[list[np.ndarray], float]:
        """The job's outputs, and the time it took to transform its folds.

        Its folds are dropped on return, before the next job's are transformed.
        """
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(job)))) as pool:
            prepared_folds = list(pool.map(prepare, job))
        prepare_s = time.monotonic() - started
        splits = [split for split, _ in prepared_folds]
        job_kwargs = dict(kwargs)
        for param in model.weight_columns():
            job_kwargs[param] = [weights[param] for _, weights in prepared_folds]
        categorical = [resolve(x) if resolve else None for x, _, _ in splits]
        if deadline is not None:
            time_left = min(time_left, deadline - time.time())
        outputs = _within(
            max(1.0, time_left),
            lambda: _call_with_retry(
                lambda: clone(model).cross_val_predict_splits(
                    splits, categorical_features_indices=categorical, **job_kwargs
                )
            ),
        )
        if all_classes is not None:
            classes = np.unique(np.concatenate([y_train for _, y_train, _ in splits]))
            outputs = [_widen(o, classes, all_classes) for o in outputs]
        return outputs, prepare_s

    outputs: list[np.ndarray] = []
    prepare_s = job_s = 0.0
    for job in jobs:
        started = time.monotonic()
        job_outputs, job_prepare_s = run(job, timeout_s - job_s)
        outputs.extend(job_outputs)
        prepare_s += job_prepare_s
        job_s += time.monotonic() - started - job_prepare_s
    meta = {
        "prepare_s": round(prepare_s, 2),
        "job_s": round(job_s, 2),
        "jobs": len(jobs),
    }
    return outputs, meta
