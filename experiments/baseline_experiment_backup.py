"""ADAPTIVE-X — TASK 1: experiment skeleton.

This script wires together the dataset loading, splitting,
preprocessing, model, and evaluation interfaces into a single
reproducible run. It is intentionally a SKELETON:

  - Variant A (local-only model)     -> implemented
  - Variant B (naive global mixing)  -> stubbed (TODO, next task)
  - Variant C (selective transfer)   -> stubbed (TODO, next task)

Nothing here invents or hardcodes the selective-transfer algorithm;
that is explicitly left for a later task once ml/similarity and
ml/transfer are implemented.

Run with:
    python experiments/baseline_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this script directly (`python experiments/baseline_experiment.py`)
# without installing the project as a package.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from ml.data.dataset import SyntheticDatasetLoader
from ml.data.splitting import split_train_val_test
from ml.evaluation.logger import log_config, log_metrics, log_section, save_run_report
from ml.evaluation.metrics import regression_metrics
from ml.models.baseline import BaselineRegressor
from ml.preprocessing.preprocessor import StandardScalerPreprocessor
from ml.seed import set_global_seed

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "target_dataset": {
        "n_samples": 60,  # deliberately small: target has a tiny local dataset
        "n_features": 5,
        "noise_std": 1.0,
    },
    "source_datasets": {
        # Related source: similar underlying weight vector to the target.
        "source_related": {"n_samples": 300, "n_features": 5, "noise_std": 1.0},
        # Unrelated source: independent random weight vector -> should NOT
        # help (and may hurt) prediction on the target. Useful later for
        # testing that selective transfer avoids harmful transfer.
        "source_unrelated": {"n_samples": 300, "n_features": 5, "noise_std": 1.0},
    },
    "split": {"val_size": 0.15, "test_size": 0.15},
    "model": {"alpha": 1.0},
    "output_dir": "experiments/runs",
}


def load_datasets(config: dict):
    """Loads the target dataset and all source/related datasets.

    Uses synthetic data for now so the pipeline runs with zero external
    files. Swap in `CSVDatasetLoader` once real datasets are available —
    nothing downstream needs to change.
    """
    seed = config["seed"]
    t_cfg = config["target_dataset"]

    target_loader = SyntheticDatasetLoader(
        name="target",
        n_samples=t_cfg["n_samples"],
        n_features=t_cfg["n_features"],
        noise_std=t_cfg["noise_std"],
        seed=seed,
    )
    target = target_loader.load()

    # Reuse the target's weight vector for the "related" source so it is
    # genuinely similar, and a fresh random vector for the "unrelated"
    # source so it genuinely is not. This is only for synthetic data
    # generation, not part of the (not-yet-implemented) transfer algorithm.
    import numpy as np

    rng = np.random.default_rng(seed)
    target_weights = rng.normal(size=t_cfg["n_features"])

    sources = {}
    for name, s_cfg in config["source_datasets"].items():
        is_related = "related" in name and "unrelated" not in name
        loader = SyntheticDatasetLoader(
            name=name,
            n_samples=s_cfg["n_samples"],
            n_features=s_cfg["n_features"],
            weights=target_weights if is_related else None,
            noise_std=s_cfg["noise_std"],
            seed=seed + (1 if name == "source_related" else 2),
        )
        sources[name] = loader.load()

    return target, sources


def run_local_only(config: dict, target_bundle) -> dict:
    """Variant A: train and evaluate using ONLY the target's local data."""
    log_section("Variant A: Local-only model")

    split = split_train_val_test(
        target_bundle.X,
        target_bundle.y,
        val_size=config["split"]["val_size"],
        test_size=config["split"]["test_size"],
        seed=config["seed"],
    )
    print(f"Target split sizes: {split.sizes()}")

    preprocessor = StandardScalerPreprocessor()
    X_train = preprocessor.fit_transform(split.X_train)
    X_val = preprocessor.transform(split.X_val)
    X_test = preprocessor.transform(split.X_test)

    model = BaselineRegressor(seed=config["seed"], alpha=config["model"]["alpha"])
    model.fit(X_train, split.y_train)

    val_metrics = regression_metrics(split.y_val, model.predict(X_val))
    test_metrics = regression_metrics(split.y_test, model.predict(X_test))

    log_metrics("Local-only (validation)", val_metrics)
    log_metrics("Local-only (test)", test_metrics)

    return {"validation": val_metrics, "test": test_metrics}


def run_naive_global_mixing(config: dict, target_bundle, sources: dict) -> dict:
    """Variant B: naive global mixing — TODO, not yet implemented.

    Planned approach: pool the target's training split with ALL source
    datasets (unweighted) and train a single model on the union. This
    serves as a "does blind transfer help or hurt" baseline to compare
    against selective transfer.
    """
    log_section("Variant B: Naive global mixing")
    print("TODO: not yet implemented. Will pool target + all sources naively.")
    return {"status": "not_implemented"}


def run_selective_transfer(config: dict, target_bundle, sources: dict) -> dict:
    """Variant C: selective transfer — TODO, not yet implemented.

    Planned approach: use ml.similarity to score how related each source
    dataset is to the target, then use ml.transfer to selectively weight
    or filter source data/knowledge before training, avoiding harmful
    transfer from unrelated sources. This is the core research
    hypothesis of ADAPTIVE-X and is deliberately left for a later task.
    """
    log_section("Variant C: Selective transfer")
    print("TODO: not yet implemented. Depends on ml/similarity and ml/transfer.")
    return {"status": "not_implemented"}


def main():
    set_global_seed(CONFIG["seed"])
    log_config(CONFIG)

    target_bundle, sources = load_datasets(CONFIG)

    log_section("Loaded datasets")
    print(f"target: {len(target_bundle)} samples, {len(target_bundle.feature_names)} features")
    for name, bundle in sources.items():
        print(f"{name}: {len(bundle)} samples, {len(bundle.feature_names)} features")

    results = {
        "local_only": run_local_only(CONFIG, target_bundle),
        "naive_global_mixing": run_naive_global_mixing(CONFIG, target_bundle, sources),
        "selective_transfer": run_selective_transfer(CONFIG, target_bundle, sources),
    }

    save_run_report(CONFIG["output_dir"], CONFIG, results)


if __name__ == "__main__":
    main()
