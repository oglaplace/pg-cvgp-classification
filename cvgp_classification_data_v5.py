#!/usr/bin/env python3
"""
cvgp_classification_data_v5.py
==============================
v6 data extension: CoverType (real high-N high-D) + dim_sweep (synthetic).

The dim_sweep generator now uses ls_gen=sqrt(D) for the data-generating GP.
Combined with the standard median heuristic (ℓ²=med/2 -> ℓ≈sqrt(D)), the
data ls and model init ls match. This was a critical fix in Stage 2.
Under the old non-standard heuristic, model init ls was ~sqrt(2) regardless
of D, creating a 7x mismatch at D=100 -- the source of the previous
"SVGP fails at high D" finding which was actually a kernel-collapse artifact.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.datasets import fetch_openml

warnings.filterwarnings("ignore")

from cvgp_classification_data import (
    ClassificationDatasetSpec,
    get_classification_registry,
    load_classification_dataset as _load_v4,
    init_inducing_kmeans,
    init_inducing_random,
    _split_preprocess,
    _to_tensors,
    _standardize,
    _load_adult_income,
)


DIM_SWEEP_VALUES = [2, 5, 10, 20, 30, 50, 100]

# Controlled N-sweep on adult_income. These are TOTAL row budgets fed to the
# adult loader (max_rows); effective train N is ~0.64 * rows after the 80/20
# test split and the 15% val carve. M is fixed at 100 in the sweep, so N/M
# ranges roughly 12 -> 230 across these points, straddling the buggy/correct
# init threshold (N/M=20) on purpose.
ADULT_SWEEP_ROWS = [1800, 3600, 9000, 18000, 36000]


def get_classification_registry_v5(smoke_test: bool = False) -> Dict[str, ClassificationDatasetSpec]:
    reg = get_classification_registry(smoke_test=smoke_test)
    reg["covertype"] = ClassificationDatasetSpec(
        name="covertype", pretty_name="CoverType (N=100K)",
        n_train_approx=80_000, input_dim=54,
        m_grid=[50, 100, 200] if not smoke_test else [50, 100],
        smoke_m_grid=[50], is_synthetic=False,
    )
    for D in DIM_SWEEP_VALUES:
        key = f"dim_sweep_D{D}"
        reg[key] = ClassificationDatasetSpec(
            name=key, pretty_name=f"Synth GP (D={D})",
            n_train_approx=4_000, input_dim=D,
            m_grid=[50, 100] if not smoke_test else [50],
            smoke_m_grid=[50], is_synthetic=True,
        )
    for R in ADULT_SWEEP_ROWS:
        key = f"adult_rows{R}"
        reg[key] = ClassificationDatasetSpec(
            name=key, pretty_name=f"Adult (rows={R})",
            n_train_approx=int(0.64 * R), input_dim=100,
            m_grid=[100], smoke_m_grid=[100], is_synthetic=False,
        )
    return reg


def list_datasets_v5(smoke_test: bool = False) -> List[str]:
    return list(get_classification_registry_v5(smoke_test).keys())


# ============================================================================
# CoverType
# ============================================================================

def _load_covertype(
    seed: int, max_rows: int = 100_000,
    device=torch.device("cpu"), dtype=torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        ds = fetch_openml(data_id=1596, as_frame=False, parser="auto")
    except Exception:
        ds = fetch_openml(name="covertype", version=3, as_frame=False, parser="auto")
    X = np.asarray(ds.data, dtype=np.float64)
    y_raw = np.asarray(ds.target)
    try:
        y = (y_raw.astype(float) == 1).astype(np.float64)
    except ValueError:
        y = np.array([1.0 if str(v).strip() == "1" else 0.0 for v in y_raw])
    rng = np.random.default_rng(seed)
    if max_rows is not None and len(X) > max_rows:
        idx = rng.choice(len(X), size=max_rows, replace=False)
        X, y = X[idx], y[idx]
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return _split_preprocess(X[mask], y[mask], seed, device, dtype)


# ============================================================================
# Dim sweep
# ============================================================================

def _load_dim_sweep(
    D: int, seed: int, N: int = 5_000,
    device=torch.device("cpu"), dtype=torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Synthetic binary classification from a GP prior with RBF(ls=sqrt(D)).

    With X ~ N(0, I_D), E[||x_i - x_j||^2] = 2D, so ls=sqrt(D) gives
    typical kernel value exp(-1) regardless of D. Under the standard
    median heuristic ℓ²=med/2 ≈ D, model init matches data ls.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    ls_gen = float(np.sqrt(D))
    n_ind = min(300, N)
    idx = rng.choice(N, size=n_ind, replace=False)
    X_ind = X[idx]

    def rbf(A, B, ls=1.0):
        sq = (
            (A ** 2).sum(1, keepdims=True)
            + (B ** 2).sum(1) - 2.0 * (A @ B.T)
        ).clip(min=0.0)
        return np.exp(-0.5 * sq / (ls ** 2))

    K_MM = rbf(X_ind, X_ind, ls=ls_gen) + 1e-5 * np.eye(n_ind)
    K_NM = rbf(X, X_ind, ls=ls_gen)
    L_M = np.linalg.cholesky(K_MM)
    f_M = L_M @ rng.standard_normal(n_ind)
    f_N = K_NM @ np.linalg.solve(K_MM, f_M)
    f_N += 0.2 * rng.standard_normal(N)
    p = 1.0 / (1.0 + np.exp(-f_N))
    y = (rng.uniform(size=N) < p).astype(np.float64)
    if y.mean() < 0.05 or y.mean() > 0.95:
        y = (f_N >= np.median(f_N)).astype(np.float64)
    return _split_preprocess(X, y, seed, device, dtype)


# ============================================================================
# Unified loader v5
# ============================================================================

def load_classification_dataset_v5(
    name: str, seed: int = 0,
    device=torch.device("cpu"), dtype=torch.float64,
    smoke_test: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, ClassificationDatasetSpec]:
    registry = get_classification_registry_v5(smoke_test=smoke_test)

    if name == "covertype":
        spec = registry[name]
        max_rows = 20_000 if smoke_test else 100_000
        tr_x, tr_y, te_x, te_y = _load_covertype(seed, max_rows=max_rows, device=device, dtype=dtype)
        spec = ClassificationDatasetSpec(
            name=spec.name, pretty_name=spec.pretty_name,
            n_train_approx=int(len(tr_x)), input_dim=int(tr_x.shape[1]),
            m_grid=spec.smoke_m_grid if smoke_test else spec.m_grid,
            smoke_m_grid=spec.smoke_m_grid, is_synthetic=spec.is_synthetic,
        )
        return tr_x, tr_y, te_x, te_y, spec

    if name.startswith("dim_sweep_D"):
        D = int(name.split("dim_sweep_D")[1])
        spec = registry[name]
        N = 1500 if smoke_test else 5000
        tr_x, tr_y, te_x, te_y = _load_dim_sweep(D=D, seed=seed, N=N, device=device, dtype=dtype)
        spec = ClassificationDatasetSpec(
            name=spec.name, pretty_name=spec.pretty_name,
            n_train_approx=int(len(tr_x)), input_dim=D,
            m_grid=spec.smoke_m_grid if smoke_test else spec.m_grid,
            smoke_m_grid=spec.smoke_m_grid, is_synthetic=spec.is_synthetic,
        )
        return tr_x, tr_y, te_x, te_y, spec

    if name.startswith("adult_rows"):
        R = int(name.split("adult_rows")[1])
        spec = registry[name]
        max_rows = min(R, 2000) if smoke_test else R
        # _load_adult_income handles its own one-hot + train-only preprocessing.
        tr_x, tr_y, te_x, te_y = _load_adult_income(
            seed, device, dtype, max_rows=max_rows,
        )
        spec = ClassificationDatasetSpec(
            name=spec.name, pretty_name=spec.pretty_name,
            n_train_approx=int(len(tr_x)), input_dim=int(tr_x.shape[1]),
            m_grid=spec.smoke_m_grid if smoke_test else spec.m_grid,
            smoke_m_grid=spec.smoke_m_grid, is_synthetic=spec.is_synthetic,
        )
        return tr_x, tr_y, te_x, te_y, spec

    return _load_v4(name, seed=seed, device=device, dtype=dtype, smoke_test=smoke_test)


# Backward-compatible alias
load_classification_dataset = load_classification_dataset_v5
