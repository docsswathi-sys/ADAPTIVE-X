"""ADAPTIVE-X source similarity scoring."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ml.data.dataset import DatasetBundle


def feature_distribution_similarity(target, source):
    """Compare feature distributions. Returns 0 to 1."""

    target_mean = target.X.mean().to_numpy(dtype=float)
    source_mean = source.X.mean().to_numpy(dtype=float)

    target_std = target.X.std().replace(0, 1e-8).to_numpy(dtype=float)
    source_std = source.X.std().replace(0, 1e-8).to_numpy(dtype=float)

    mean_distance = np.mean(
        np.abs(target_mean - source_mean)
        / (target_std + 1e-8)
    )

    std_distance = np.mean(
        np.abs(target_std - source_std)
        / (target_std + 1e-8)
    )

    distance = 0.5 * mean_distance + 0.5 * std_distance

    return float(1.0 / (1.0 + distance))


def relationship_similarity(target, source):
    """Compare feature-to-target relationships."""

    target_scaler = StandardScaler()
    source_scaler = StandardScaler()

    X_target = target_scaler.fit_transform(target.X)
    X_source = source_scaler.fit_transform(source.X)

    target_model = Ridge(alpha=1.0)
    source_model = Ridge(alpha=1.0)

    target_model.fit(
        X_target,
        target.y.to_numpy(),
    )

    source_model.fit(
        X_source,
        source.y.to_numpy(),
    )

    target_coef = np.asarray(
        target_model.coef_,
        dtype=float,
    )

    source_coef = np.asarray(
        source_model.coef_,
        dtype=float,
    )

    target_norm = np.linalg.norm(target_coef)
    source_norm = np.linalg.norm(source_coef)

    if target_norm < 1e-12 or source_norm < 1e-12:
        return 0.0

    cosine = float(
        np.dot(target_coef, source_coef)
        / (target_norm * source_norm)
    )

    return float(
        np.clip(
            (cosine + 1.0) / 2.0,
            0.0,
            1.0,
        )
    )


def source_similarity(target, source):
    """Calculate combined source-target similarity."""

    if target.feature_names != source.feature_names:
        raise ValueError(
            "Target and source datasets must contain "
            "the same features in the same order."
        )

    feature_score = feature_distribution_similarity(
        target,
        source,
    )

    relationship_score = relationship_similarity(
        target,
        source,
    )

    final_score = (
        0.4 * feature_score
        + 0.6 * relationship_score
    )

    return {
        "feature_similarity": round(feature_score, 4),
        "relationship_similarity": round(
            relationship_score,
            4,
        ),
        "similarity_score": round(
            final_score,
            4,
        ),
    }


def rank_sources(target, sources):
    """Rank source datasets from most to least similar."""

    scores = {}

    for name, source in sources.items():
        scores[name] = source_similarity(
            target,
            source,
        )

    return dict(
        sorted(
            scores.items(),
            key=lambda item: item[1]["similarity_score"],
            reverse=True,
        )
    )