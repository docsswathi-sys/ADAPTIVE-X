"""Train / validation / test splitting utilities.

Wraps scikit-learn's `train_test_split` twice to produce three disjoint
partitions, with a single fixed seed controlling both splits so results
are reproducible across runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class SplitBundle:
    """Holds the train/validation/test partitions of a dataset."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def sizes(self) -> dict:
        return {
            "train": len(self.X_train),
            "val": len(self.X_val),
            "test": len(self.X_test),
        }


def split_train_val_test(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> SplitBundle:
    """Splits X, y into train/validation/test sets.

    Args:
        X: Feature matrix.
        y: Target vector.
        val_size: Fraction of the FULL dataset to allocate to validation.
        test_size: Fraction of the FULL dataset to allocate to test.
        seed: Random seed, reused for both internal splits so the split
            is fully reproducible.

    Returns:
        SplitBundle with train/val/test partitions.
    """
    if val_size + test_size >= 1.0:
        raise ValueError("val_size + test_size must be < 1.0")

    # First carve out the test set.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    # Then carve validation out of what remains, keeping the requested
    # val_size proportional to the ORIGINAL dataset size.
    remaining_fraction = 1.0 - test_size
    relative_val_size = val_size / remaining_fraction

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, random_state=seed
    )

    return SplitBundle(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )
