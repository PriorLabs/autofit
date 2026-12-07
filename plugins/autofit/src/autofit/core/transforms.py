"""Reusable transformer base classes for Autofit pipelines."""

from __future__ import annotations

import warnings

import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin


class ExtraTablesTransformer(BaseEstimator, TransformerMixin):
    """Base class for Pipeline transformers that use extra lookup tables.

    Subclass this and override `build_features` to implement your
    feature engineering. Extra tables are stored as an init parameter so
    they survive `sklearn.clone()` during cross-validation and
    serialization for deployment.

    Column alignment is automatic: `fit()` records the output columns,
    and `transform()` reindexes to match — so train/test feature sets
    are always consistent even when the lookup data differs.

    At predict time, call `update_tables` to swap in test-time
    lookup data before running `pipeline.predict()`.

    Args:
        extra_tables: Lookup tables keyed by name.
        join_key: Column name shared between X and the extra tables, used for
            filtering. If None, it is `ID` when X and every extra table have
            that column, else the alphabetically first column they all share
            (with a warning).
    """

    def __init__(
        self,
        extra_tables: dict[str, pd.DataFrame] | None = None,
        join_key: str | None = None,
    ) -> None:
        """Store init args unchanged so `sklearn.clone` / `get_params` round-trip."""
        self.extra_tables = extra_tables
        self.join_key = join_key

    def _get_tables(self) -> dict[str, pd.DataFrame]:
        return self.extra_tables if self.extra_tables is not None else {}

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> ExtraTablesTransformer:
        """Build features on filtered extra tables and record output columns."""
        X = pd.DataFrame(X)
        filtered = self._filter_tables(X, self._get_tables())
        result = self.build_features(X, filtered)
        self.columns_ = list(result.columns)
        return self

    def transform(self, X: ArrayLike) -> pd.DataFrame:
        """Build features for `X` and realign columns to match `fit()`."""
        X = pd.DataFrame(X)
        filtered = self._filter_tables(X, self._get_tables())
        result = self.build_features(X, filtered)
        result_cols = set(result.columns)
        fit_cols = set(self.columns_)
        missing = fit_cols - result_cols
        extra = result_cols - fit_cols
        if missing or extra:
            warnings.warn(
                f"Column mismatch: {len(missing)} missing, {len(extra)} extra "
                f"vs. fit(). Realigning with fill_value=0.",
                UserWarning,
                stacklevel=2,
            )
        return result.reindex(columns=self.columns_, fill_value=0)

    def build_features(
        self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """Override this to implement feature engineering."""
        raise NotImplementedError("Subclass must implement build_features()")

    def update_tables(self, extra_tables: dict[str, pd.DataFrame]) -> None:
        """Swap in new lookup tables (e.g. for prediction on new data)."""
        self.extra_tables = extra_tables

    def _detect_join_key(
        self, X: pd.DataFrame, tables: dict[str, pd.DataFrame]
    ) -> str | None:
        if not tables:
            return None
        shared = set(X.columns)
        for tbl in tables.values():
            shared &= set(tbl.columns)
        if "ID" in shared:
            return "ID"
        if not shared:
            return None
        key = min(shared)
        warnings.warn(
            f"No explicit `join_key` provided and no 'ID' column found; "
            f"falling back to alphabetically-first shared column {key!r}. "
            f"Pass `join_key=...` to silence this warning.",
            UserWarning,
            stacklevel=3,
        )
        return key

    def _filter_tables(
        self,
        X: pd.DataFrame,
        tables: dict[str, pd.DataFrame],
    ) -> dict[str, pd.DataFrame]:
        """Filter extra tables to only rows whose join key appears in X."""
        if not tables:
            return tables
        key = self.join_key or self._detect_join_key(X, tables)
        if key is None or key not in X.columns:
            return tables
        valid_keys = set(X[key])
        filtered = {}
        for name, tbl in tables.items():
            if key in tbl.columns:
                filtered[name] = tbl[tbl[key].isin(valid_keys)]
            else:
                filtered[name] = tbl
        return filtered
