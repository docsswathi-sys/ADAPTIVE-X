# ADAPTIVE-X

## Hypothesis

A target entity with a very small local dataset can improve prediction
performance by **selectively** transferring knowledge from related
datasets, while **avoiding harmful transfer** from unrelated datasets.

## What this is

An ML experiment skeleton (no frontend, no backend/API) that will
eventually compare three ways of training a model for a data-scarce
target entity:

- **A. Local-only** — train using only the target's own small dataset.
- **B. Naive global mixing** — pool the target with every available
  source dataset, unweighted, and train on the union.
- **C. Selective transfer** — score how related each source dataset is
  to the target, then selectively transfer knowledge from the
  relevant ones only, avoiding sources that would hurt performance.

The core research question is whether **C beats both A and B**,
especially when some source datasets are unrelated or noisy.

## Current status (TASK 1)

Only the experiment **skeleton** is implemented:

- Dataset loading interface (synthetic + CSV loaders)
- Train/validation/test splitting
- Preprocessing interface (fit on train, applied everywhere else)
- Evaluation utilities (MAE, RMSE, R²)
- Fixed random seeds for reproducibility
- Structured logging of experiment configuration and results

**Variant A (local-only)** is fully implemented and runnable today.
**Variants B and C are stubs** — they print a `TODO` and return
`{"status": "not_implemented"}`. No transfer algorithm has been
invented or implemented yet; that is intentionally left for the next
task, once `ml/similarity` and `ml/transfer` are built out.

## Project structure

```
ml/
├── data/            # dataset loading interface + train/val/test splitting
├── preprocessing/   # fit/transform preprocessing interface
├── similarity/      # (placeholder) dataset similarity scoring — TASK 2+
├── transfer/        # (placeholder) selective transfer algorithm — TASK 2+
├── models/          # model wrapper(s) used by all experiment variants
└── evaluation/       # metrics + experiment logging/reporting
experiments/
└── baseline_experiment.py   # TASK 1 entry point
datasets/            # place real CSV datasets here (target + sources)
models/              # (placeholder) saved/trained model artifacts
notebooks/           # (placeholder) exploratory analysis
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the experiment

```bash
python experiments/baseline_experiment.py
```

This will:

1. Fix random seeds for reproducibility.
2. Generate a small synthetic "target" dataset and two synthetic
   "source" datasets (one built to be related to the target, one
   built to be unrelated) — pure synthetic data, no files required.
3. Split the target dataset into train/validation/test.
4. Fit a `StandardScaler` on the training split only, and apply it
   everywhere else (no leakage).
5. Train and evaluate the **local-only** model (Variant A).
6. Print `TODO` stubs for naive global mixing (Variant B) and
   selective transfer (Variant C).
7. Save a timestamped JSON report of the config + results to
   `experiments/runs/`.

Swapping in real data later is just a matter of using
`CSVDatasetLoader` (already implemented in `ml/data/dataset.py`)
instead of `SyntheticDatasetLoader` — nothing else in the pipeline
needs to change.

## What remains to implement

- `ml/similarity`: metrics to score how related a source dataset is
  to the target (e.g. feature-distribution distance, model-based
  transferability scores).
- `ml/transfer`: the actual selective-transfer algorithm that uses
  those similarity scores to decide how much (if any) knowledge from
  each source to blend into the target model.
- Variant B (`run_naive_global_mixing`) and Variant C
  (`run_selective_transfer`) in `experiments/baseline_experiment.py`,
  once the above modules exist.
- Swapping synthetic data for real target/source datasets under
  `datasets/`.
- A comparison/summary table or plot across A vs B vs C once all
  three variants are implemented.
