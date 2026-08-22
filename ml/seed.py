"""Reproducibility helpers.

Call `set_global_seed` once at the start of an experiment script to
fix Python's, NumPy's, and (if installed) scikit-learn-adjacent random
state so results are reproducible across runs.
"""

from __future__ import annotations

import random

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Fixes random seeds for Python's `random` module and NumPy.

    scikit-learn estimators used in this project accept their own
    `random_state` argument (see ml.models.baseline), which should
    also be set to this same seed for full reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
