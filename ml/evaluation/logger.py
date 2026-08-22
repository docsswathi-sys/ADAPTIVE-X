"""Lightweight experiment logging for ADAPTIVE-X.

Hackathon-friendly: no external logging framework, just structured
console output plus an optional JSON dump of the run's configuration
and results so runs can be diffed/compared later.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def log_section(title: str) -> None:
    print(f"\n=== {title} ===")


def log_config(config: Dict[str, Any]) -> None:
    log_section("Experiment configuration")
    for key, value in config.items():
        print(f"{key}: {value}")


def log_metrics(label: str, metrics: Dict[str, float]) -> None:
    log_section(f"Results: {label}")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


def save_run_report(
    output_dir: str | Path,
    config: Dict[str, Any],
    results: Dict[str, Any],
) -> Path:
    """Saves the experiment config + results as a timestamped JSON file.

    Args:
        output_dir: Directory to write the report into (created if needed).
        config: Experiment configuration (seed, sizes, model params, ...).
        results: Metrics/results keyed by model variant name.

    Returns:
        Path to the written JSON report.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = output_dir / f"run_{timestamp}.json"

    report = {
        "timestamp_utc": timestamp,
        "config": config,
        "results": results,
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved run report to: {report_path}")
    return report_path
