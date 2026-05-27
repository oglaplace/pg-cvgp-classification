#!/usr/bin/env python3
"""
cvgp_classification_determinism.py
==================================
Single helper to enforce reproducible runs.

Call set_global_determinism(seed) at the START of every experiment runner,
BEFORE any data load, model build, or training. This handles:
- Python's hash seed
- NumPy global RNG
- PyTorch CPU and CUDA RNGs
- cuDNN deterministic flag
- PyTorch deterministic algorithms

Note: torch.use_deterministic_algorithms may raise on operations without
deterministic implementations. We set warn_only=True so training continues
with warnings rather than crashing.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_determinism(seed: int = 0, warn_only: bool = True) -> None:
    """
    Enforce reproducible runs.

    Parameters
    ----------
    seed : int
        Master seed propagated to all RNGs.
    warn_only : bool
        If True (default), torch.use_deterministic_algorithms only warns on
        nondeterministic ops instead of erroring. Recommended for initial runs.
        Set False once you confirm no nondeterministic ops are used.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required for some CUDA ops

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
    except (TypeError, RuntimeError):
        # older torch may not support warn_only
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def seed_torch(seed: int) -> None:
    """
    Lightweight per-trainer reseeding. Call inside each training routine
    after set_global_determinism has been called once at startup.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
