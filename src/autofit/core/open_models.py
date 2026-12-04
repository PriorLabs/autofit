"""Open-weights TabPFN for the `local` and `remote` backends (`autofit.backend`).

The estimators here stand in for the API client's in `get_model()`, with the same
parameters Autofit adds: `categorical_features` (column names), the row-weight
columns and, for regression, `output_type`. Every other keyword goes to TabPFN as
it is, collected in `tabpfn_params` so `sklearn.clone` keeps it.

`fit` only encodes and keeps the training rows: TabPFN learns in context, so the
model sees them together with the rows it predicts. `local` fits TabPFN in this
process (once per fitted estimator) and `remote` sends both sets to an
`autofit-serve` server per prediction, which keeps nothing between requests. A
pickled estimator holds the encoded training rows, not the model: a saved model
predicts again wherever the backend is set up.

Before anything reaches TabPFN the frame becomes a float matrix: a column that is
not numeric is coded by its sorted training values (one unseen at predict is
missing) and marked categorical, as are the `categorical_features`. Classes are
coded by their sorted labels. The same arrays go to the local model and to the
server, so both backends predict alike.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import threading
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator

from autofit import backend

logger = logging.getLogger(__name__)

# The predictions a request asks for: class probabilities, or a regression
# point estimate.
PROBA = "proba"
OUTPUT_TYPES = ("mean", "median")
# Keywords the client may not choose: the server or the backend sets them.
_RESERVED = ("model_path", "device")
# Payload format version, sent with every request.
PROTOCOL = 1


def encode_frame(
    X: pd.DataFrame, categories: dict[str, list[str]] | None = None
) -> tuple[np.ndarray, dict[str, list[str]]]:
    """`X` as a float matrix, and the codes of its non-numeric columns.

    With `categories` (from the training rows) the same codes are used and an
    unseen value becomes missing; without, they are learned from `X`.
    """
    learn = categories is None
    categories = {} if learn else categories
    out = np.empty((len(X), X.shape[1]), dtype=float)
    for j, column in enumerate(X.columns):
        values = X[column]
        if pd.api.types.is_bool_dtype(values) or (
            pd.api.types.is_numeric_dtype(values) and column not in categories
        ):
            out[:, j] = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
            continue
        text = values.astype("string")
        if learn:
            categories[column] = sorted(text.dropna().unique().tolist())
        codes = pd.Categorical(text, categories=categories[column]).codes
        out[:, j] = np.where(codes < 0, np.nan, codes)
    return out, categories


def _preprocess_configs(config: dict) -> dict:
    """The API's `PREPROCESS_TRANSFORMS` entries as the `tabpfn` package's configs.

    Fields the installed package does not know are left out, with a log line.
    """
    transforms = config.get("PREPROCESS_TRANSFORMS")
    if not transforms:
        return config
    from tabpfn.preprocessing.configs import PreprocessorConfig

    known = {f.name for f in dataclasses.fields(PreprocessorConfig)}
    converted = []
    for t in transforms:
        if isinstance(t, dict):
            dropped = sorted(set(t) - known)
            if dropped:
                logger.info(
                    "PREPROCESS_TRANSFORMS: %s not in tabpfn, left out", dropped
                )
            t = PreprocessorConfig(**{k: v for k, v in t.items() if k in known})
        converted.append(t)
    return {**config, "PREPROCESS_TRANSFORMS": converted}


def fit_tabpfn(
    *,
    classifier: bool,
    version: str,
    X: np.ndarray,
    y: np.ndarray,
    categorical: list[int],
    params: dict,
    weights: dict[str, np.ndarray],
    device: str = "auto",
) -> Any:
    """A `tabpfn` estimator of `version` fitted on `X` and `y`.

    The `local` backend calls it in this process, `autofit-serve` per request.
    """
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    params = {k: v for k, v in params.items() if k not in _RESERVED}
    if params.get("inference_config"):
        params["inference_config"] = _preprocess_configs(params["inference_config"])
    cls = TabPFNClassifier if classifier else TabPFNRegressor
    model = cls.create_default_for_version(
        ModelVersion(version),
        device=device,
        categorical_features_indices=categorical or None,
        **params,
    )
    model.fit(X, y.astype(int) if classifier else y, **weights)
    return model


def predict_tabpfn(model: Any, X: np.ndarray, kind: str) -> np.ndarray:
    """Class probabilities (`PROBA`) or the regression `mean` or `median`."""
    if kind == PROBA:
        return np.asarray(model.predict_proba(X), dtype=float)
    return np.asarray(model.predict(X, output_type=kind), dtype=float)


class _OpenTabPFN(BaseEstimator):
    """Keeps the encoded training rows; the backend fits and predicts on them."""

    _classifier: ClassVar[bool]

    def __init__(
        self,
        *,
        categorical_features: list[str] | None = None,
        sample_weight_column: str | None = None,
        label_reliability_column: str | None = None,
        tabpfn_params: dict | None = None,
    ):
        self.categorical_features = categorical_features
        self.sample_weight_column = sample_weight_column
        self.label_reliability_column = label_reliability_column
        self.tabpfn_params = tabpfn_params

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        label_reliability: ArrayLike | None = None,
    ) -> Self:
        X = _frame(X)
        self.feature_columns_ = list(X.columns)
        self.X_train_, self.categories_ = encode_frame(X)
        named = self._categorical_indices(self.feature_columns_)
        coded = [self.feature_columns_.index(c) for c in self.categories_]
        self.categorical_indices_ = sorted(set(named) | set(coded))
        y = np.asarray(y)
        if self._classifier:
            self.classes_, codes = np.unique(y, return_inverse=True)
            self.y_train_ = codes.astype(float)
        else:
            self.y_train_ = y.astype(float)
        self.weights_ = {
            name: np.asarray(w, dtype=float)
            for name, w in (
                ("sample_weight", sample_weight),
                ("label_reliability", label_reliability),
            )
            if w is not None
        }
        self.n_features_in_ = len(self.feature_columns_)
        self._model = None
        return self

    def _categorical_indices(self, columns: list[str]) -> list[int]:
        names = self.categorical_features or []
        missing = [n for n in names if n not in columns]
        if missing:
            logger.warning(
                "categorical_features %s not found in the frame passed to the "
                "model; ignoring them.",
                missing,
            )
        return [columns.index(n) for n in names if n in columns]

    def _encode_test(self, X: ArrayLike) -> np.ndarray:
        X = _frame(X)
        if list(X.columns) != self.feature_columns_:
            X = X.reindex(columns=self.feature_columns_)
        return encode_frame(X, self.categories_)[0]

    def _params(self) -> dict:
        return dict(self.tabpfn_params or {})

    def _run(self, X: np.ndarray, kind: str) -> np.ndarray:
        raise NotImplementedError

    def __getstate__(self) -> dict:
        # The fitted local model stays out of a pickle: it holds the weights on
        # this machine's device. It is fitted again on the kept rows when needed.
        state = dict(self.__dict__)
        state.pop("_model", None)
        state.pop("_lock", None)
        return state


class _ClassifierMixin:
    _classifier = True

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        X = self.drop_row_weights(X)
        return self._run(self._encode_test(X), PROBA)

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class _RegressorMixin:
    _classifier = False

    @classmethod
    def _get_param_names(cls) -> list[str]:
        return sorted(
            [
                "categorical_features",
                "label_reliability_column",
                "output_type",
                "sample_weight_column",
                "tabpfn_params",
            ]
        )

    def __init__(
        self,
        *,
        categorical_features: list[str] | None = None,
        sample_weight_column: str | None = None,
        label_reliability_column: str | None = None,
        tabpfn_params: dict | None = None,
        output_type: str | None = None,
    ):
        super().__init__(
            categorical_features=categorical_features,
            sample_weight_column=sample_weight_column,
            label_reliability_column=label_reliability_column,
            tabpfn_params=tabpfn_params,
        )
        self.output_type = output_type

    def predict(self, X: ArrayLike, output_type: str | None = None) -> np.ndarray:
        kind = output_type or self.output_type or "mean"
        if kind not in OUTPUT_TYPES:
            raise ValueError(f"output_type must be one of {OUTPUT_TYPES}, not {kind!r}")
        X = self.drop_row_weights(X)
        return self._run(self._encode_test(X), kind)


class _Local(_OpenTabPFN):
    """Fits TabPFN here, once per fit, on the first prediction."""

    def _run(self, X: np.ndarray, kind: str) -> np.ndarray:
        lock = self.__dict__.setdefault("_lock", threading.Lock())
        with lock:
            if getattr(self, "_model", None) is None:
                self._model = fit_tabpfn(
                    classifier=self._classifier,
                    version=backend.local_model(),
                    X=self.X_train_,
                    y=self.y_train_,
                    categorical=self.categorical_indices_,
                    params=self._params(),
                    weights=self.weights_,
                )
            return predict_tabpfn(self._model, X, kind)


class _Remote(_OpenTabPFN):
    """Sends the training rows and the rows to predict to `autofit-serve`."""

    def _run(self, X: np.ndarray, kind: str) -> np.ndarray:
        import httpx

        meta = {
            "protocol": PROTOCOL,
            "classifier": self._classifier,
            "kind": kind,
            "categorical": self.categorical_indices_,
            "params": self._params(),
        }
        body = pack(
            meta,
            X_train=self.X_train_,
            y_train=self.y_train_,
            X_test=X,
            **self.weights_,
        )
        headers = {"Content-Type": "application/octet-stream"}
        token = backend.remote_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        response = httpx.post(
            f"{backend.remote_url()}/v1/predict",
            content=body,
            headers=headers,
            # Only connecting is bounded: the upload of a large table through a
            # tunnel and the fit behind the server's queue can take long.
            timeout=httpx.Timeout(None, connect=10.0),
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"autofit-serve answered {response.status_code}: {response.text[:2000]}"
            )
        _, arrays = unpack(response.content)
        return arrays["out"]


def pack(meta: dict, **arrays: np.ndarray) -> bytes:
    """`meta` and float arrays as one `.npz` payload (no pickled objects)."""
    buffer = io.BytesIO()
    encoded = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(
        buffer, meta=encoded, **{k: np.asarray(v, float) for k, v in arrays.items()}
    )
    return buffer.getvalue()


def unpack(payload: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """The inverse of `pack`; refuses pickled objects."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    meta = json.loads(arrays.pop("meta").tobytes().decode()) if "meta" in arrays else {}
    return meta, arrays


def _frame(X: ArrayLike) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        frame = X
    else:
        frame = pd.DataFrame(np.asarray(X))
    frame = frame.copy()
    frame.columns = [str(c) for c in frame.columns]
    return frame
