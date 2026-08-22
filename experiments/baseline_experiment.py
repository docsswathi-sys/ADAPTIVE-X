"""ADAPTIVE-X complete experiment.

A = Local-only learning
B = Naive global mixing
C = Selective transfer using source-target similarity

The goal is to demonstrate that more data is not always better:
irrelevant source data can hurt a model, while carefully selected
related knowledge can improve or preserve target performance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ml.data.dataset import SyntheticDatasetLoader
from ml.data.splitting import split_train_val_test
from ml.evaluation.logger import (
    log_config,
    log_metrics,
    log_section,
    save_run_report,
)
from ml.evaluation.metrics import regression_metrics
from ml.models.baseline import BaselineRegressor
from ml.preprocessing.preprocessor import StandardScalerPreprocessor
from ml.seed import set_global_seed


CONFIG = {
    "seed": 42,

    "target_dataset": {
        "n_samples": 60,
        "n_features": 5,
        "noise_std": 1.0,
    },

    "source_datasets": {
        "source_related": {
            "n_samples": 300,
            "n_features": 5,
            "noise_std": 1.0,
        },
        "source_unrelated": {
            "n_samples": 300,
            "n_features": 5,
            "noise_std": 1.0,
        },
    },

    "split": {
        "val_size": 0.15,
        "test_size": 0.15,
    },

    "model": {
        "alpha": 1.0,
    },

    "transfer": {
        "similarity_threshold": 0.80,
    },

    "output_dir": "experiments/runs",
}


def load_datasets(config: dict):
    """Create controlled target and source datasets."""

    seed = config["seed"]
    target_cfg = config["target_dataset"]

    # Target dataset.
    target_loader = SyntheticDatasetLoader(
        name="target",
        n_samples=target_cfg["n_samples"],
        n_features=target_cfg["n_features"],
        noise_std=target_cfg["noise_std"],
        seed=seed,
    )

    target = target_loader.load()

    # Recreate target relationship so the related source genuinely
    # represents a compatible knowledge source.
    rng = np.random.default_rng(seed)

    target_weights = rng.normal(
        size=target_cfg["n_features"]
    )

    sources = {}

    for name, cfg in config["source_datasets"].items():

        if name == "source_related":
            weights = target_weights
            source_seed = seed + 1
        else:
            weights = None
            source_seed = seed + 2

        loader = SyntheticDatasetLoader(
            name=name,
            n_samples=cfg["n_samples"],
            n_features=cfg["n_features"],
            weights=weights,
            noise_std=cfg["noise_std"],
            seed=source_seed,
        )

        sources[name] = loader.load()

    return target, sources


def get_target_split(config: dict, target):
    """Use one consistent target split for A, B and C."""

    return split_train_val_test(
        target.X,
        target.y,
        val_size=config["split"]["val_size"],
        test_size=config["split"]["test_size"],
        seed=config["seed"],
    )


def run_local_only(config: dict, target):
    """A: Learn only from the local target data."""

    log_section("Variant A: Local-only model")

    split = get_target_split(config, target)

    print(
        f"Target split sizes: {split.sizes()}"
    )

    preprocessor = StandardScalerPreprocessor()

    X_train = preprocessor.fit_transform(
        split.X_train
    )

    X_val = preprocessor.transform(
        split.X_val
    )

    X_test = preprocessor.transform(
        split.X_test
    )

    model = BaselineRegressor(
        seed=config["seed"],
        alpha=config["model"]["alpha"],
    )

    model.fit(
        X_train,
        split.y_train,
    )

    val_metrics = regression_metrics(
        split.y_val,
        model.predict(X_val),
    )

    test_metrics = regression_metrics(
        split.y_test,
        model.predict(X_test),
    )

    log_metrics(
        "Local-only (validation)",
        val_metrics,
    )

    log_metrics(
        "Local-only (test)",
        test_metrics,
    )

    return {
        "validation": val_metrics,
        "test": test_metrics,
    }


def run_naive_global_mixing(
    config: dict,
    target,
    sources,
):
    """B: Mix all source datasets blindly with target data."""

    log_section("Variant B: Naive global mixing")

    split = get_target_split(config, target)

    print(
        f"Target split sizes: {split.sizes()}"
    )

    X_parts = [split.X_train]
    y_parts = [split.y_train]

    for name, source in sources.items():

        print(
            f"Adding source dataset: {name}"
        )

        X_parts.append(source.X)
        y_parts.append(source.y)

    X_global = pd.concat(
        X_parts,
        ignore_index=True,
    )

    y_global = pd.concat(
        y_parts,
        ignore_index=True,
    )

    print(
        f"Global training samples: {len(X_global)}"
    )

    preprocessor = StandardScalerPreprocessor()

    X_train = preprocessor.fit_transform(
        X_global
    )

    X_test = preprocessor.transform(
        split.X_test
    )

    model = BaselineRegressor(
        seed=config["seed"],
        alpha=config["model"]["alpha"],
    )

    model.fit(
        X_train,
        y_global,
    )

    test_metrics = regression_metrics(
        split.y_test,
        model.predict(X_test),
    )

    log_metrics(
        "Naive global mixing (test)",
        test_metrics,
    )

    return {
        "test": test_metrics,
        "training_samples": len(X_global),
        "sources_used": list(sources.keys()),
    }


def run_selective_transfer(
    config: dict,
    target,
    sources,
):
    """C: Select only compatible sources before transfer."""

    log_section("Variant C: Selective transfer")

    from ml.similarity.scoring import rank_sources
    from ml.transfer.selective import (
        build_transfer_dataset,
        select_sources,
    )

    # ---------------------------------------------------------
    # 1. Same target split used by A and B.
    # ---------------------------------------------------------

    split = get_target_split(
        config,
        target,
    )

    print(
        f"Target split sizes: {split.sizes()}"
    )

    # ---------------------------------------------------------
    # 2. IMPORTANT:
    # Source selection sees ONLY target TRAINING data.
    # Validation/test remain untouched.
    # ---------------------------------------------------------

    target_train = target.__class__(
        name="target_train",
        X=split.X_train.reset_index(drop=True),
        y=split.y_train.reset_index(drop=True),
        feature_names=target.feature_names,
    )

    # ---------------------------------------------------------
    # 3. Score every source.
    # ---------------------------------------------------------

    similarity_scores = rank_sources(
        target_train,
        sources,
    )

    print(
        "\nSource similarity ranking:"
    )

    for name, scores in similarity_scores.items():

        print(
            f"{name}: "
            f"feature="
            f"{scores['feature_similarity']:.4f}, "
            f"relationship="
            f"{scores['relationship_similarity']:.4f}, "
            f"overall="
            f"{scores['similarity_score']:.4f}"
        )

    # ---------------------------------------------------------
    # 4. Select only sources above threshold.
    # ---------------------------------------------------------

    threshold = config["transfer"][
        "similarity_threshold"
    ]

    selected_sources = select_sources(
        similarity_scores,
        threshold=threshold,
    )

    print(
        f"\nSimilarity threshold: {threshold:.2f}"
    )

    if selected_sources:

        print(
            "Selected sources:"
        )

        for name, weight in selected_sources.items():

            print(
                f"  {name}: "
                f"transfer_weight={weight:.4f}"
            )

    else:

        print(
            "No source passed the threshold."
        )

    # ---------------------------------------------------------
    # 5. Build transfer dataset.
    # ---------------------------------------------------------

    if selected_sources:

        X_transfer, y_transfer = (
            build_transfer_dataset(
                target=target_train,
                sources=sources,
                selected_sources=selected_sources,
                seed=config["seed"],
            )
        )

    else:

        X_transfer = split.X_train.copy()
        y_transfer = split.y_train.copy()

    print(
        f"Selective training samples: "
        f"{len(X_transfer)}"
    )

    # ---------------------------------------------------------
    # 6. Preprocess.
    # ---------------------------------------------------------

    preprocessor = StandardScalerPreprocessor()

    X_train = preprocessor.fit_transform(
        X_transfer
    )

    X_val = preprocessor.transform(
        split.X_val
    )

    X_test = preprocessor.transform(
        split.X_test
    )

    # ---------------------------------------------------------
    # 7. Train.
    # ---------------------------------------------------------

    model = BaselineRegressor(
        seed=config["seed"],
        alpha=config["model"]["alpha"],
    )

    model.fit(
        X_train,
        y_transfer,
    )

    # ---------------------------------------------------------
    # 8. Evaluate on untouched target data.
    # ---------------------------------------------------------

    val_metrics = regression_metrics(
        split.y_val,
        model.predict(X_val),
    )

    test_metrics = regression_metrics(
        split.y_test,
        model.predict(X_test),
    )

    log_metrics(
        "Selective transfer (validation)",
        val_metrics,
    )

    log_metrics(
        "Selective transfer (test)",
        test_metrics,
    )

    return {
        "validation": val_metrics,
        "test": test_metrics,
        "similarity_scores": similarity_scores,
        "selected_sources": selected_sources,
        "similarity_threshold": threshold,
        "training_samples": len(X_transfer),
    }


def main():
    """Run the complete ADAPTIVE-X experiment."""

    set_global_seed(
        CONFIG["seed"]
    )

    log_config(
        CONFIG
    )

    target, sources = load_datasets(
        CONFIG
    )

    log_section(
        "Loaded datasets"
    )

    print(
        f"target: "
        f"{len(target)} samples, "
        f"{len(target.feature_names)} features"
    )

    for name, source in sources.items():

        print(
            f"{name}: "
            f"{len(source)} samples, "
            f"{len(source.feature_names)} features"
        )

    results = {}

    results["local_only"] = run_local_only(
        CONFIG,
        target,
    )

    results["naive_global_mixing"] = (
        run_naive_global_mixing(
            CONFIG,
            target,
            sources,
        )
    )

    results["selective_transfer"] = (
        run_selective_transfer(
            CONFIG,
            target,
            sources,
        )
    )

    save_run_report(
        CONFIG["output_dir"],
        CONFIG,
        results,
    )

    print(
        "\n=== ADAPTIVE-X EXPERIMENT COMPLETE ==="
    )


if __name__ == "__main__":
    main()