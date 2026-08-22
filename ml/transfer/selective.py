"""Selective transfer utilities for ADAPTIVE-X.

This module converts source-target similarity scores into a
selective transfer dataset.

Only sufficiently related sources are transferred.
Higher similarity gives a source a larger contribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data.dataset import DatasetBundle


def select_sources(
    similarity_scores: dict[str, dict[str, float]],
    threshold: float = 0.80,
) -> dict[str, float]:
    """Select sources whose similarity exceeds the threshold.

    Args:
        similarity_scores:
            Output from rank_sources().

        threshold:
            Minimum similarity required for transfer.

    Returns:
        Dictionary mapping selected source names to their
        similarity-based transfer weights.
    """

    selected: dict[str, float] = {}

    for name, scores in similarity_scores.items():
        similarity = float(
            scores["similarity_score"]
        )

        if similarity >= threshold:
            selected[name] = similarity

    return selected


def build_transfer_dataset(
    target: DatasetBundle,
    sources: dict[str, DatasetBundle],
    selected_sources: dict[str, float],
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build a similarity-weighted transfer dataset.

    Target training data is always retained.

    For every selected source, a deterministic subset is sampled.
    The number of transferred samples is proportional to the
    source-target similarity score.

    Args:
        target:
            Target training dataset.

        sources:
            Dictionary containing all available source datasets.

        selected_sources:
            Sources selected by select_sources(), together with
            their similarity-based weights.

        seed:
            Random seed for deterministic sampling.

    Returns:
        Combined feature DataFrame and target Series.
    """

    rng = np.random.default_rng(seed)

    # Always retain the target training data.
    X_parts = [target.X.copy()]
    y_parts = [target.y.copy()]

    for name, weight in selected_sources.items():

        if name not in sources:
            raise KeyError(
                f"Selected source '{name}' was not found."
            )

        source = sources[name]

        # Keep weight safely within [0, 1].
        weight = float(
            np.clip(weight, 0.0, 1.0)
        )

        if weight <= 0.0:
            continue

        # Transfer a number of samples proportional to similarity.
        n_rows = max(
            1,
            round(len(source.X) * weight),
        )

        n_rows = min(
            n_rows,
            len(source.X),
        )

        selected_indices = rng.choice(
            len(source.X),
            size=n_rows,
            replace=False,
        )

        source_X = source.X.iloc[
            selected_indices
        ]

        source_y = source.y.iloc[
            selected_indices
        ]

        X_parts.append(
            source_X.reset_index(drop=True)
        )

        y_parts.append(
            source_y.reset_index(drop=True)
        )

    X_transfer = pd.concat(
        X_parts,
        ignore_index=True,
    )

    y_transfer = pd.concat(
        y_parts,
        ignore_index=True,
    )

    return X_transfer, y_transfer