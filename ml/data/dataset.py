"""Dataset loading interface for ADAPTIVE-X.

This module defines a small, uniform interface for loading a "dataset"
(target or source/related) into memory as a pandas DataFrame plus a
feature/target column split. Concrete loaders (CSV files today, other
formats later) implement `BaseDatasetLoader`.

Keeping this interface stable means the rest of the pipeline
(preprocessing, splitting, similarity, transfer, evaluation) never has
to know where the data actually came from.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    """A loaded dataset, ready for splitting/preprocessing.

    Attributes:
        name: Human-readable identifier (e.g. "target", "source_a").
        X: Feature matrix as a DataFrame (n_samples, n_features).
        y: Target vector as a Series (n_samples,).
        feature_names: Ordered list of feature column names.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    feature_names: List[str]

    def __len__(self) -> int:
        return len(self.X)


class BaseDatasetLoader(ABC):
    """Interface every dataset loader must implement."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def load(self) -> DatasetBundle:
        """Load the dataset and return a DatasetBundle."""
        raise NotImplementedError


class CSVDatasetLoader(BaseDatasetLoader):
    """Loads a dataset from a CSV file on disk.

    Args:
        name: Identifier for this dataset (e.g. "target", "source_a").
        path: Path to the CSV file.
        target_column: Name of the column to use as the prediction target.
        feature_columns: Optional explicit list of feature columns. If
            None, every column except `target_column` is used.
    """

    def __init__(
        self,
        name: str,
        path: str | Path,
        target_column: str,
        feature_columns: Optional[List[str]] = None,
    ):
        super().__init__(name)
        self.path = Path(path)
        self.target_column = target_column
        self.feature_columns = feature_columns

    def load(self) -> DatasetBundle:
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset '{self.name}' not found at {self.path}")

        df = pd.read_csv(self.path)

        if self.target_column not in df.columns:
            raise ValueError(
                f"target_column '{self.target_column}' not found in {self.path}"
            )

        feature_columns = self.feature_columns or [
            c for c in df.columns if c != self.target_column
        ]

        X = df[feature_columns].copy()
        y = df[self.target_column].copy()

        return DatasetBundle(
            name=self.name, X=X, y=y, feature_names=feature_columns
        )


class SyntheticDatasetLoader(BaseDatasetLoader):
    """Generates a synthetic regression dataset in-memory.

    Used for hackathon development/testing before real datasets are
    wired in. Lets us exercise the whole pipeline (loading, splitting,
    preprocessing, evaluation) end to end with zero external files.

    The relationship between features and target is controlled by a
    linear weight vector plus Gaussian noise, so callers can simulate
    "related" datasets (similar weight vectors) vs "unrelated" datasets
    (dissimilar/random weight vectors) later in TASK 2/3.

    Args:
        name: Identifier for this dataset.
        n_samples: Number of rows to generate.
        n_features: Number of feature columns to generate.
        weights: Optional fixed weight vector (n_features,). If None,
            a random vector is drawn using `seed`.
        noise_std: Standard deviation of additive Gaussian noise.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        name: str,
        n_samples: int = 200,
        n_features: int = 5,
        weights: Optional[np.ndarray] = None,
        noise_std: float = 1.0,
        seed: int = 42,
    ):
        super().__init__(name)
        self.n_samples = n_samples
        self.n_features = n_features
        self.weights = weights
        self.noise_std = noise_std
        self.seed = seed

    def load(self) -> DatasetBundle:
        rng = np.random.default_rng(self.seed)

        weights = self.weights
        if weights is None:
            weights = rng.normal(loc=0.0, scale=1.0, size=self.n_features)

        X_arr = rng.normal(loc=0.0, scale=1.0, size=(self.n_samples, self.n_features))
        noise = rng.normal(loc=0.0, scale=self.noise_std, size=self.n_samples)
        y_arr = X_arr @ weights + noise

        feature_names = [f"feature_{i}" for i in range(self.n_features)]
        X = pd.DataFrame(X_arr, columns=feature_names)
        y = pd.Series(y_arr, name="target")

        return DatasetBundle(
            name=self.name, X=X, y=y, feature_names=feature_names
        )
