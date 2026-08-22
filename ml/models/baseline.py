"""Baseline model wrapper for ADAPTIVE-X.

A thin, uniform wrapper around a scikit-learn regressor so the
experiment script trains/evaluates models through one consistent
interface. TASK 1 only needs the "local-only" model (trained solely
on the target dataset's training split); the same wrapper will later
be reused for the naive-global-mixing and selective-transfer variants.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Ridge


class BaselineRegressor:
    """Wraps a scikit-learn regressor behind a fit/predict interface.

    Args:
        seed: Random seed, forwarded to the underlying estimator where
            applicable, for reproducibility.
        alpha: L2 regularization strength for the underlying Ridge model.
    """

    def __init__(self, seed: int = 42, alpha: float = 1.0):
        self.seed = seed
        self.alpha = alpha
        self._model = Ridge(alpha=alpha, random_state=seed)
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaselineRegressor":
        self._model.fit(X.values, y.values)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame):
        if not self._fitted:
            raise RuntimeError("Model must be fit() before predict().")
        return self._model.predict(X.values)
