#!/usr/bin/env python3
"""
cvgp_classification_val_split.py
================================
Canonical train/val split used by ALL training routines.

The split is stratified by class, deterministic given seed, and produces
an honest validation set that NEVER touches test_x. Early stopping and any
post-hoc calibration (temperature scaling, Platt, isotonic) MUST use the
val set returned here, not the test set.

Why this exists as its own module:
- Earlier code passed test_x to early stoppers, leaking test info into model
  selection and inflating reported metrics.
- Centralising the split here makes the val-split protocol explicit and
  audit-able. Any trainer that does not call train_val_split is non-conforming.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split as sk_split


def train_val_split(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    seed: int,
    val_fraction: float = 0.15,
    val_cap: int = 2000,
    min_val_per_class: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Stratified split of training data into (train_sub, val).

    Parameters
    ----------
    train_x, train_y : torch tensors of training data and labels
    seed : split seed (the runner-level seed; uses seed + a fixed offset)
    val_fraction : fraction of training data to reserve for validation
    val_cap : maximum val set size (caps val on huge datasets to save eval time)
    min_val_per_class : minimum samples of each class in val. Falls back to
                        non-stratified if any class has too few samples.

    Returns
    -------
    train_sub_x, train_sub_y, val_x, val_y : torch tensors
    """
    N = len(train_x)
    y_int = train_y.detach().cpu().numpy().astype(int)

    # Determine val size
    n_val_target = max(1, int(round(N * val_fraction)))
    if val_cap > 0:
        n_val_target = min(n_val_target, val_cap)

    # Check whether stratification is feasible
    class_counts = np.bincount(y_int, minlength=2)
    can_stratify = (class_counts >= min_val_per_class).all() and n_val_target >= 2 * min_val_per_class

    rs = int(seed) + 1000  # offset so val split RNG is distinct from training seed

    try:
        if can_stratify:
            tr_idx, val_idx = sk_split(
                np.arange(N),
                test_size=n_val_target,
                random_state=rs,
                stratify=y_int,
                shuffle=True,
            )
        else:
            tr_idx, val_idx = sk_split(
                np.arange(N),
                test_size=n_val_target,
                random_state=rs,
                shuffle=True,
            )
    except ValueError:
        # last-resort fallback
        rng = np.random.default_rng(rs)
        val_idx = rng.choice(N, size=min(n_val_target, N - 1), replace=False)
        tr_idx = np.setdiff1d(np.arange(N), val_idx)

    device = train_x.device
    tr_t = torch.tensor(tr_idx, device=device, dtype=torch.long)
    va_t = torch.tensor(val_idx, device=device, dtype=torch.long)

    return train_x[tr_t], train_y[tr_t], train_x[va_t], train_y[va_t]
