#!/usr/bin/env python3
"""
cvgp_classification_data.py
===========================
v6 data module. Clean rewrite with strict train/test isolation:
- Standardisation, imputation, constant-feature drop are computed on
  TRAIN ONLY and then applied to test.
- All splits stratified by class and reproducible given seed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import (
    fetch_openml, load_breast_cancer, make_moons,
)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


# ============================================================================
# Registry
# ============================================================================

@dataclass
class ClassificationDatasetSpec:
    name: str
    pretty_name: str
    n_train_approx: int
    input_dim: int
    m_grid: List[int]
    smoke_m_grid: List[int]
    is_synthetic: bool


def get_classification_registry(smoke_test: bool = False) -> Dict[str, ClassificationDatasetSpec]:
    return {
        "synthetic_moons": ClassificationDatasetSpec(
            "synthetic_moons", "Two Moons (synth)",
            n_train_approx=400, input_dim=2,
            m_grid=[20, 50, 100], smoke_m_grid=[20, 50],
            is_synthetic=True,
        ),
        "banana": ClassificationDatasetSpec(
            "banana", "Banana (synth)",
            n_train_approx=400, input_dim=2,
            m_grid=[20, 50, 100], smoke_m_grid=[20, 50],
            is_synthetic=True,
        ),
        "breast_cancer": ClassificationDatasetSpec(
            "breast_cancer", "Breast Cancer Wisconsin",
            n_train_approx=455, input_dim=30,
            m_grid=[50, 100, 200], smoke_m_grid=[50],
            is_synthetic=False,
        ),
        "heart_disease": ClassificationDatasetSpec(
            "heart_disease", "Heart Disease (Statlog)",
            n_train_approx=216, input_dim=13,
            m_grid=[50, 100], smoke_m_grid=[50],
            is_synthetic=False,
        ),
        "adult_income": ClassificationDatasetSpec(
            "adult_income", "Adult Income",
            n_train_approx=20000, input_dim=14,
            m_grid=[50, 100, 200], smoke_m_grid=[50],
            is_synthetic=False,
        ),
        "mnist_3v5": ClassificationDatasetSpec(
            "mnist_3v5", "MNIST 3 vs 5",
            n_train_approx=10000, input_dim=50,
            m_grid=[50, 100, 200], smoke_m_grid=[50],
            is_synthetic=False,
        ),
    }


def list_datasets(smoke_test: bool = False) -> List[str]:
    return list(get_classification_registry(smoke_test).keys())


# ============================================================================
# Preprocessing primitives (TRAIN-ONLY statistics)
# ============================================================================

def _drop_constant_features(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    std = X_tr.std(axis=0)
    keep = std > 1e-10
    return X_tr[:, keep], X_te[:, keep]


def _impute_median(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(np.isnan(X_tr), med, X_tr)
    X_te = np.where(np.isnan(X_te), med, X_te)
    return X_tr, X_te


def _standardize(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd < 1e-10, 1.0, sd)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def _to_tensors(
    X_tr, y_tr, X_te, y_te, device, dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(X_tr, dtype=dtype, device=device),
        torch.tensor(y_tr, dtype=dtype, device=device),
        torch.tensor(X_te, dtype=dtype, device=device),
        torch.tensor(y_te, dtype=dtype, device=device),
    )


def _split_preprocess(
    X: np.ndarray, y: np.ndarray, seed: int,
    device: torch.device, dtype: torch.dtype,
    test_size: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stratified split + clean preprocessing on train only."""
    y_int = y.astype(int)
    can_strat = (np.bincount(y_int, minlength=2) >= 2).all()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed,
        stratify=y_int if can_strat else None,
    )
    X_tr, X_te = _impute_median(X_tr, X_te)
    X_tr, X_te = _drop_constant_features(X_tr, X_te)
    X_tr, X_te = _standardize(X_tr, X_te)
    return _to_tensors(X_tr, y_tr.astype(np.float64), X_te, y_te.astype(np.float64), device, dtype)


# ============================================================================
# Inducing initialization
# ============================================================================

def init_inducing_kmeans(train_x: torch.Tensor, M: int, seed: int) -> torch.Tensor:
    N = train_x.shape[0]
    N_fit = min(N, 20000)
    rng = np.random.default_rng(seed)
    idx = rng.choice(N, size=N_fit, replace=False) if N_fit < N else np.arange(N)
    Xnp = train_x[idx].detach().cpu().numpy().astype(np.float64)
    km = MiniBatchKMeans(
        n_clusters=M, random_state=seed, n_init=10, batch_size=min(1024, N_fit),
    )
    km.fit(Xnp)
    return torch.tensor(km.cluster_centers_, dtype=train_x.dtype, device=train_x.device)


def init_inducing_random(train_x: torch.Tensor, M: int, seed: int) -> torch.Tensor:
    g = torch.Generator(); g.manual_seed(seed)
    idx = torch.randperm(train_x.shape[0], generator=g)[:M]
    return train_x[idx].clone()


# ============================================================================
# Individual loaders
# ============================================================================

def _load_synthetic_moons(seed, device, dtype, n_total=500, label_flip=0.05):
    X, y = make_moons(n_samples=n_total, noise=0.20, random_state=seed)
    rng = np.random.default_rng(seed + 1)
    # Apply label flip to TRAIN ONLY: split first, then flip in train
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y,
    )
    n_flip = max(1, int(label_flip * len(y_tr)))
    flip_idx = rng.choice(len(y_tr), n_flip, replace=False)
    y_tr[flip_idx] = 1 - y_tr[flip_idx]
    X_tr, X_te = _standardize(X_tr.astype(np.float64), X_te.astype(np.float64))
    return _to_tensors(X_tr, y_tr.astype(np.float64), X_te, y_te.astype(np.float64), device, dtype)


def _load_banana(seed, device, dtype, n_total=500):
    rng = np.random.default_rng(seed)
    n_pos = n_total // 2
    n_neg = n_total - n_pos
    Xp = rng.normal(loc=[1.5, 1.0], scale=0.6, size=(n_pos, 2))
    Xn = rng.normal(loc=[-1.5, -1.0], scale=0.6, size=(n_neg, 2))
    Xp += 0.4 * rng.normal(size=(n_pos, 2)) * np.array([1.0, 0.0])
    X = np.vstack([Xp, Xn]).astype(np.float64)
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(np.float64)
    perm = rng.permutation(n_total)
    return _split_preprocess(X[perm], y[perm], seed, device, dtype)


def _load_breast_cancer(seed, device, dtype):
    ds = load_breast_cancer()
    return _split_preprocess(
        ds.data.astype(np.float64), ds.target.astype(np.float64),
        seed, device, dtype,
    )


def _load_heart_disease(seed, device, dtype):
    ds = fetch_openml(data_id=53, as_frame=False, parser="auto")
    X = np.asarray(ds.data, dtype=np.float64)
    y_raw = np.asarray(ds.target)
    try:
        y = (y_raw.astype(float) > 1.5).astype(np.float64)
    except ValueError:
        y = np.array([1.0 if str(v).strip() in {"2", "present"} else 0.0 for v in y_raw])
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return _split_preprocess(X[mask], y[mask], seed, device, dtype)


def _load_adult_income(seed, device, dtype, max_rows=25000):
    ds = fetch_openml(data_id=1590, as_frame=True, parser="auto")
    X_df = ds.data.copy()
    y_raw = ds.target.astype(str)
    y = (y_raw.str.strip().str.startswith(">")).astype(np.float64).values

    # One-hot encode categoricals
    cat_cols = X_df.select_dtypes(include=["category", "object"]).columns
    if len(cat_cols):
        X_df = X_df.copy()
        for c in cat_cols:
            X_df[c] = X_df[c].astype("category")
        X_df = pd.get_dummies(X_df, columns=list(cat_cols), drop_first=True, dummy_na=True)
    X = X_df.astype(np.float64).values

    if max_rows is not None and len(X) > max_rows:
        idx = train_test_split(
            np.arange(len(X)), train_size=max_rows, random_state=seed, stratify=y,
        )[0]
        X, y = X[idx], y[idx]
    return _split_preprocess(X, y, seed, device, dtype)


def _load_mnist_3v5(seed, device, dtype, n_pca=50, max_rows=12000):
    ds = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = np.asarray(ds.data, dtype=np.float64) / 255.0
    y_raw = np.asarray(ds.target)
    mask = np.isin(y_raw.astype(str), ["3", "5"])
    X = X[mask]; y = (y_raw[mask].astype(int) == 5).astype(np.float64)

    rng = np.random.default_rng(seed)
    if max_rows is not None and len(X) > max_rows:
        idx = rng.choice(len(X), max_rows, replace=False)
        X, y = X[idx], y[idx]

    # Stratified split first
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y,
    )
    # PCA: fit on TRAIN ONLY
    pca = PCA(n_components=n_pca, random_state=seed)
    X_tr = pca.fit_transform(X_tr)
    X_te = pca.transform(X_te)
    X_tr, X_te = _standardize(X_tr, X_te)
    return _to_tensors(X_tr, y_tr, X_te, y_te, device, dtype)


# Need pandas for adult income one-hot
import pandas as pd  # noqa: E402  (placed after imports for clarity)


# ============================================================================
# Unified loader
# ============================================================================

def load_classification_dataset(
    name: str, seed: int = 0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float64,
    smoke_test: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, ClassificationDatasetSpec]:
    registry = get_classification_registry(smoke_test=smoke_test)
    if name not in registry:
        raise KeyError(f"Unknown dataset '{name}'. Available: {list(registry.keys())}")
    spec = registry[name]

    n_synthetic_total = 200 if smoke_test else 500
    if name == "synthetic_moons":
        tr_x, tr_y, te_x, te_y = _load_synthetic_moons(seed, device, dtype, n_total=n_synthetic_total)
    elif name == "banana":
        tr_x, tr_y, te_x, te_y = _load_banana(seed, device, dtype, n_total=n_synthetic_total)
    elif name == "breast_cancer":
        tr_x, tr_y, te_x, te_y = _load_breast_cancer(seed, device, dtype)
    elif name == "heart_disease":
        tr_x, tr_y, te_x, te_y = _load_heart_disease(seed, device, dtype)
    elif name == "adult_income":
        max_rows = 5000 if smoke_test else 25000
        tr_x, tr_y, te_x, te_y = _load_adult_income(seed, device, dtype, max_rows=max_rows)
    elif name == "mnist_3v5":
        max_rows = 3000 if smoke_test else 12000
        tr_x, tr_y, te_x, te_y = _load_mnist_3v5(seed, device, dtype, max_rows=max_rows)
    else:
        raise KeyError(name)

    # Refresh spec with actual sizes
    spec = ClassificationDatasetSpec(
        name=spec.name, pretty_name=spec.pretty_name,
        n_train_approx=int(len(tr_x)), input_dim=int(tr_x.shape[1]),
        m_grid=spec.smoke_m_grid if smoke_test else spec.m_grid,
        smoke_m_grid=spec.smoke_m_grid, is_synthetic=spec.is_synthetic,
    )
    return tr_x, tr_y, te_x, te_y, spec
