"""A stand-in for the `tabpfn` package behind the open-weights backends.

`install` replaces `open_models.fit_tabpfn` and `predict_tabpfn`, which the
`local` backend calls in-process and `autofit-serve` per request; each fit is
recorded in `LAST` (its arguments) and counted in `FITS`.
"""

import threading

import numpy as np
import pytest

from autofit.core import open_models

LAST: list[dict] = []
FITS = 0
# A message the next fit fails with, if set.
FAIL: str | None = None


class _Model:
    def __init__(self, classifier: bool, X: np.ndarray, y: np.ndarray) -> None:
        self.classifier = classifier
        self.n_classes = int(y.max()) + 1 if classifier else 0
        self.mean = float(np.mean(y))

    def predict(self, X: np.ndarray) -> np.ndarray:
        a = np.nan_to_num(X[:, 0])
        if not self.classifier:
            return np.full(len(X), self.mean) + a
        p = 1 / (1 + np.exp(-a))
        if self.n_classes == 2:
            return np.c_[1 - p, p]
        return np.full((len(X), self.n_classes), 1 / self.n_classes)


def _fit(
    *,
    classifier: bool,
    version: str,
    X: np.ndarray,
    y: np.ndarray,
    categorical: list[int],
    params: dict,
    weights: dict,
    device: str = "auto",
) -> _Model:
    global FITS
    if FAIL:
        raise MemoryError(FAIL)
    FITS += 1
    LAST.append(
        {
            "classifier": classifier,
            "version": version,
            "X_train": X,
            "categorical": categorical,
            "params": params,
            "thread": threading.current_thread().name,
            **weights,
        }
    )
    return _Model(classifier, X, y)


def _predict(model: _Model, X: np.ndarray, kind: str) -> np.ndarray:
    LAST[-1]["kind"] = kind
    return model.predict(X)


def install(monkeypatch: pytest.MonkeyPatch) -> None:
    global FITS, FAIL
    LAST.clear()
    FITS = 0
    FAIL = None
    monkeypatch.setattr(open_models, "fit_tabpfn", _fit)
    monkeypatch.setattr(open_models, "predict_tabpfn", _predict)
