"""Preprocessing interface for ADAPTIVE-X.

Defines a scikit-learn-style fit/transform interface so preprocessing
logic can be swapped out later (e.g. per-dataset scalers, imputers,
encoders) without touching the experiment script. Only a standard
scaler is implemented for now; more can be added behind the same
interface later.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd
from sklearn.preprocessing import StandardScaler


class BasePreprocessor(ABC):
    """Interface every preprocessor must implement."""

    @abstractmethod
    def fit(self, X: pd.DataFrame) -> "BasePreprocessor":
        """Fit the preprocessor on training data. Returns self."""
        raise NotImplementedError

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the (already-fitted) transformation to X."""
        raise NotImplementedError

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


class StandardScalerPreprocessor(BasePreprocessor):
    """Standardizes features to zero mean / unit variance.

    Fit ONLY on the training split; the same fitted scaler is then
    reused to transform validation/test/source data, to avoid leakage.
    """

    def __init__(self):
        self._scaler = StandardScaler()
        self._columns: list[str] | None = None
        self._fitted = False

    def fit(self, X: pd.DataFrame) -> "StandardScalerPreprocessor":
        self._columns = list(X.columns)
        self._scaler.fit(X.values)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fit() before transform().")
        transformed = self._scaler.transform(X[self._columns].values)
        return pd.DataFrame(transformed, columns=self._columns, index=X.index)
