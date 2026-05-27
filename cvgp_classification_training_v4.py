#!/usr/bin/env python3
"""
cvgp_classification_training_v4.py
==================================
v6 training module. Full rewrite.

CRITICAL FIXES vs previous v4
-----------------------------
CB1: Early stopping uses VALIDATION set, never test set. The val set is
     produced by train_val_split (cvgp_classification_val_split). Test
     metrics are computed exactly once at the end, after the best
     val-checkpoint is restored. This is the only correct protocol;
     the previous code's test-set-AUROC early stopping leaked test
     information into model selection.

MP3: Weight decay is applied only to kernel hyperparameters (log_ls,
     log_os) via parameter groups. The variational distribution params,
     inducing locations, and coreset params (psi_M, log_bM) get
     weight_decay=0. This avoids silently regularising psi_M toward 0.5
     (uninformative) and log_bM toward log(2) (no compression).

MP4: SVGP variants accept variational_init_var. Trainer dispatch supports
     a "matched-init SVGP" variant where the variational mean is
     initialised from k-NN labels at the inducing points, mirroring
     CVGP's psi_M init.

CB2: Coreset trainers accept psi_M_init in {"labels", "zero", "random"}.
     Default "labels" matches old behaviour.

GENERAL HYGIENE
---------------
- Per-trainer reseeding via seed_torch (cvgp_classification_determinism)
  inside the trainer body, AFTER the global determinism setup at runner
  startup.
- Single canonical metrics module (cvgp_classification_metrics).
- Result dataclass extended with val_best_auroc, convergence_rate, learned T,
  ECE before/after TS, and ECE under both equal-width and equal-frequency
  binning.
- Training_v4 retains the same public interface: train_model(model_name,
  train_x, train_y, test_x, test_y, num_inducing, config, seed, dataset_name).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import gpytorch
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.mlls import VariationalELBO

from cvgp_classification_models import (
    SVGPClassifier,
    SVGPClassifierLogistic,
    LogisticLikelihood,
    LaplaceCVGPClassifier,
    PGCVGPClassifier,
    apply_median_heuristic_to_gpytorch_model,
    _init_psi_from_labels,
)
from cvgp_classification_metrics import (
    auroc as _auroc,
    all_metrics as _all_metrics,
)
from cvgp_classification_val_split import train_val_split
from cvgp_classification_determinism import seed_torch


# ============================================================================
# Config + result dataclasses
# ============================================================================

@dataclass
class ClassificationTrainConfigV4:
    """Training hyperparameters for all 4 base trainers."""
    # Optimization
    num_epochs: int = 500
    batch_size: int = 512
    learning_rate: float = 1e-2
    weight_decay: float = 1e-4
    grad_clip_norm: float = 2.0

    # Scheduling
    use_lr_schedule: bool = True
    lr_min: float = 1e-4
    warmup_epochs: int = 20

    # Early stopping (on VAL auroc)
    patience: int = 60
    min_delta: float = 1e-4
    val_every: int = 5  # eval val every N epochs

    # Validation split
    val_fraction: float = 0.15
    val_cap: int = 2000

    # CVGP inner-loop
    n_newton: int = 20
    n_cavi: int = 5
    detach_inner: bool = True
    inner_warmup_epochs: int = 50

    # Numerical
    n_gh: int = 20
    n_mc_pred: int = 500
    jitter: float = 1e-4

    # Inducing init
    use_kmeans_init: bool = True

    # Initialization
    psi_M_init: str = "labels"  # {"labels", "zero", "random"}
    svgp_variational_init_var: float = 1.0
    svgp_matched_init: bool = False  # if True, init q(u) mean from k-NN labels
    lengthscale_heuristic: str = "med_over_2"  # or "med_over_D" for ablation only

    # Beta_M (compression weight) control — added for the beta-init audit fix.
    # beta_init_mode: "correct" => beta_M_init == N/M exactly (numerically stable);
    #                 "buggy"   => reproduces the pre-fix init (~log(N/M) for N/M>=20).
    # freeze_beta:    True => freeze beta_M at its init value (Path A: fixed N/M).
    #                 False => learnable beta_M (Path B), the de-facto current behaviour.
    beta_init_mode: str = "correct"
    freeze_beta: bool = False

    # Resource telemetry
    track_gpu_memory: bool = False
    track_cpu_time: bool = True

    # Dtype
    dtype: str = "float64"

    # Smoke
    smoke_test: bool = False

    def effective_epochs(self) -> int:
        return 50 if self.smoke_test else self.num_epochs

    def effective_patience(self) -> int:
        return 15 if self.smoke_test else self.patience


@dataclass
class ClassificationResultV4:
    """Result row for one (dataset, model, M, seed) cell."""
    dataset: str
    model_name: str
    M: int
    seed: int

    # Standard metrics on TEST set (computed AFTER restoring best val checkpoint)
    accuracy: float = float("nan")
    auroc: float = float("nan")
    ece: float = float("nan")              # equal-width Guo (canonical)
    ece_equal_freq: float = float("nan")   # equal-frequency variant
    nll: float = float("nan")
    brier: float = float("nan")

    # Diagnostics
    val_best_auroc: float = float("nan")
    convergence_rate: float = float("nan")  # CVGP inner-loop convergence rate
    n_epochs_trained: int = 0
    training_time: float = 0.0
    epoch_time_mean: float = float("nan")
    n_params: int = 0
    n_nan_batches: int = 0

    # Curves
    elbo_curve: List[float] = field(default_factory=list)
    val_auroc_curve: List[float] = field(default_factory=list)
    epoch_times: List[float] = field(default_factory=list)

    # Outputs (keep small or None for large datasets)
    test_probs: Optional[np.ndarray] = None
    test_labels: Optional[np.ndarray] = None

    success: bool = False
    error_message: str = ""

    # Tags / config record
    suite_tag: str = ""
    n_train_effective: int = 0
    psi_M_init_used: str = "labels"
    svgp_matched_init_used: bool = False
    lengthscale_heuristic_used: str = "med_over_2"

    # Beta_M telemetry (CVGP only; NaN/defaults for SVGP)
    beta_M_mean_final: float = float("nan")
    beta_M_min_final: float = float("nan")
    beta_M_max_final: float = float("nan")
    beta_M_target_nm: float = float("nan")   # the intended N/M for reference
    beta_init_mode_used: str = "n/a"
    freeze_beta_used: bool = False


# ============================================================================
# Shared helpers
# ============================================================================

def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _warmup_factor(epoch: int, warmup_epochs: int) -> float:
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return 1.0
    return 0.1 + 0.9 * epoch / warmup_epochs


def _make_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, seed: int):
    """Deterministic shuffling DataLoader."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        TensorDataset(x, y),
        batch_size=min(batch_size, len(x)),
        shuffle=True,
        generator=g,
        drop_last=False,
        num_workers=0,
    )


class _ValEarlyStopper:
    """
    Early stop on VALIDATION metric. Snapshots best state_dict;
    restore() reloads it after training.
    """
    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_metric = -float("inf")
        self.counter = 0
        self.best_state: Optional[dict] = None

    def step(self, metric: float, model: nn.Module) -> bool:
        if not math.isfinite(metric):
            self.counter += 1
            return self.counter >= self.patience
        if metric > self.best_metric + self.min_delta:
            self.best_metric = metric
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def _build_optimizer(
    model: nn.Module,
    config: ClassificationTrainConfigV4,
    extra_params: Optional[List[nn.Parameter]] = None,
) -> torch.optim.Optimizer:
    """
    Build an Adam optimizer with parameter groups, applying weight_decay
    only to kernel hyperparameters (MP3 fix).

    For SVGP: kernel = covar_module + mean_module (decay), variational +
    inducing = no decay.
    For CVGP: kernel = log_ls + log_os (decay), inducing X_M and coreset
    psi_M, log_bM = no decay.
    External params (e.g. likelihood) get weight_decay=0 by default.
    """
    pg = model.parameter_groups()
    groups = [
        {"params": pg.get("kernel", []), "weight_decay": config.weight_decay},
        {"params": pg.get("variational", []), "weight_decay": 0.0},
        {"params": pg.get("inducing", []), "weight_decay": 0.0},
        {"params": pg.get("coreset", []), "weight_decay": 0.0},
    ]
    if extra_params:
        groups.append({"params": extra_params, "weight_decay": 0.0})
    return torch.optim.Adam(groups, lr=config.learning_rate)


def _eval_proba(predict_fn: Callable, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return predict_fn(x).detach().cpu().numpy()


def _apply_svgp_matched_init(
    model: nn.Module, z: torch.Tensor, tr_x: torch.Tensor, tr_y: torch.Tensor,
) -> bool:
    """
    Initialize the SVGP variational mean from k-NN labels at the inducing
    points. Mirrors CVGP's psi_M='labels' init.

    GPyTorch's VariationalStrategy lazily (re-)initialises the variational
    distribution on first forward pass if the `variational_params_initialized`
    flag is False, which would silently overwrite our copy. We therefore set
    the flag to 1 after copying.

    Returns True on success, False if the API has changed and the path is missing.
    """
    try:
        with torch.no_grad():
            psi_init = _init_psi_from_labels(z, tr_x, tr_y).to(tr_x.dtype)
            vs = model.variational_strategy
            vs._variational_distribution.variational_mean.copy_(psi_init)
            # Mark variational params as already initialized so the
            # forward pass does not reset them.
            if hasattr(vs, "variational_params_initialized"):
                vs.variational_params_initialized.fill_(1)
        return True
    except (AttributeError, RuntimeError):
        return False


# ============================================================================
# SVGP-probit trainer
# ============================================================================

def train_svgp_probit(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    num_inducing: int,
    config: ClassificationTrainConfigV4,
    seed: int,
    dataset_name: str = "unknown",
) -> ClassificationResultV4:
    seed_torch(seed)
    t_start = time.time()
    D = train_x.shape[1]
    M = int(num_inducing)

    # CB1: stratified val split. test_x is NEVER touched until final eval.
    tr_x, tr_y, val_x, val_y = train_val_split(
        train_x, train_y, seed=seed,
        val_fraction=config.val_fraction, val_cap=config.val_cap,
    )
    N = len(tr_x)

    # Inducing init
    z = _init_inducing(tr_x, M, seed, use_kmeans=config.use_kmeans_init)

    # Build model
    model = SVGPClassifier(
        z, input_dim=D, jitter=config.jitter,
        variational_init_var=config.svgp_variational_init_var,
    ).to(device=tr_x.device, dtype=tr_x.dtype)

    # MP4: matched-init -> seed q(u) variational mean from k-NN-derived logits
    if config.svgp_matched_init:
        _apply_svgp_matched_init(model, z, tr_x, tr_y)

    apply_median_heuristic_to_gpytorch_model(model, tr_x, method=config.lengthscale_heuristic)

    likelihood = BernoulliLikelihood().to(device=tr_x.device, dtype=tr_x.dtype)
    mll = VariationalELBO(likelihood, model, num_data=N)

    opt = _build_optimizer(model, config, extra_params=list(likelihood.parameters()))
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, config.effective_epochs() - config.warmup_epochs),
            eta_min=config.lr_min,
        ) if config.use_lr_schedule else None
    )

    loader = _make_loader(tr_x, tr_y, config.batch_size, seed)
    stopper = _ValEarlyStopper(config.effective_patience(), config.min_delta)

    elbo_curve, val_auroc_curve, epoch_times = [], [], []
    n_nan = 0

    def _predict_val(m, x):
        return m.predict_proba(x, likelihood)

    try:
        for ep in range(config.effective_epochs()):
            ep_t0 = time.time()
            model.train()
            likelihood.train()

            if ep < config.warmup_epochs:
                for pg in opt.param_groups:
                    pg["lr"] = config.learning_rate * _warmup_factor(ep, config.warmup_epochs)

            ep_loss = 0.0
            n_batches = 0
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                with gpytorch.settings.cholesky_jitter(config.jitter):
                    out = model(bx)
                    loss = -mll(out, by)
                if not torch.isfinite(loss):
                    n_nan += 1
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(likelihood.parameters()),
                    config.grad_clip_norm,
                )
                opt.step()
                ep_loss += float(loss.item())
                n_batches += 1

            if sched is not None and ep >= config.warmup_epochs:
                sched.step()

            elbo_curve.append(-ep_loss / max(n_batches, 1))
            epoch_times.append(time.time() - ep_t0)

            if (ep > 0) and (ep % config.val_every == 0 or ep == config.effective_epochs() - 1):
                model.eval()
                likelihood.eval()
                val_probs = _eval_proba(lambda x: _predict_val(model, x), val_x)
                val_auc = _auroc(val_probs, val_y.detach().cpu().numpy())
                val_auroc_curve.append(val_auc)
                if stopper.step(val_auc, model):
                    break

    except Exception as e:
        return ClassificationResultV4(
            dataset=dataset_name, model_name="SVGP-probit", M=M, seed=seed,
            success=False, error_message=f"{type(e).__name__}: {e}",
            n_epochs_trained=len(elbo_curve), training_time=time.time() - t_start,
            psi_M_init_used="n/a",
            svgp_matched_init_used=config.svgp_matched_init,
            lengthscale_heuristic_used=config.lengthscale_heuristic,
        )

    # Restore best val checkpoint, eval on test ONCE
    stopper.restore(model)
    model.eval()
    likelihood.eval()
    test_probs = _eval_proba(lambda x: _predict_val(model, x), test_x)
    test_labs = test_y.detach().cpu().numpy()
    acc, auc, ece_w, ece_f, nll, brier = _all_metrics(test_probs, test_labs)

    return ClassificationResultV4(
        dataset=dataset_name, model_name="SVGP-probit", M=M, seed=seed,
        accuracy=acc, auroc=auc, ece=ece_w, ece_equal_freq=ece_f, nll=nll, brier=brier,
        val_best_auroc=stopper.best_metric, convergence_rate=float("nan"),
        n_epochs_trained=len(elbo_curve),
        training_time=time.time() - t_start,
        epoch_time_mean=float(np.mean(epoch_times)) if epoch_times else float("nan"),
        n_params=_count_params(model), n_nan_batches=n_nan,
        elbo_curve=elbo_curve, val_auroc_curve=val_auroc_curve,
        epoch_times=epoch_times, test_probs=test_probs, test_labels=test_labs,
        success=True, suite_tag="", n_train_effective=N,
        psi_M_init_used="n/a",
        svgp_matched_init_used=config.svgp_matched_init,
        lengthscale_heuristic_used=config.lengthscale_heuristic,
    )


# ============================================================================
# SVGP-logit trainer
# ============================================================================

def train_svgp_logit(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    num_inducing: int,
    config: ClassificationTrainConfigV4,
    seed: int,
    dataset_name: str = "unknown",
) -> ClassificationResultV4:
    seed_torch(seed)
    t_start = time.time()
    D = train_x.shape[1]
    M = int(num_inducing)

    tr_x, tr_y, val_x, val_y = train_val_split(
        train_x, train_y, seed=seed,
        val_fraction=config.val_fraction, val_cap=config.val_cap,
    )
    N = len(tr_x)

    z = _init_inducing(tr_x, M, seed, use_kmeans=config.use_kmeans_init)

    model = SVGPClassifierLogistic(
        z, input_dim=D, jitter=config.jitter,
        variational_init_var=config.svgp_variational_init_var,
    ).to(device=tr_x.device, dtype=tr_x.dtype)

    if config.svgp_matched_init:
        _apply_svgp_matched_init(model, z, tr_x, tr_y)

    apply_median_heuristic_to_gpytorch_model(model, tr_x, method=config.lengthscale_heuristic)

    likelihood = LogisticLikelihood(n_gh=config.n_gh).to(device=tr_x.device, dtype=tr_x.dtype)
    mll = VariationalELBO(likelihood, model, num_data=N)

    opt = _build_optimizer(model, config, extra_params=list(likelihood.parameters()))
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, config.effective_epochs() - config.warmup_epochs),
            eta_min=config.lr_min,
        ) if config.use_lr_schedule else None
    )

    loader = _make_loader(tr_x, tr_y, config.batch_size, seed)
    stopper = _ValEarlyStopper(config.effective_patience(), config.min_delta)

    elbo_curve, val_auroc_curve, epoch_times = [], [], []
    n_nan = 0

    def _predict_val(m, x):
        return m.predict_proba(x, likelihood=likelihood)

    try:
        for ep in range(config.effective_epochs()):
            ep_t0 = time.time()
            model.train(); likelihood.train()
            if ep < config.warmup_epochs:
                for pg in opt.param_groups:
                    pg["lr"] = config.learning_rate * _warmup_factor(ep, config.warmup_epochs)

            ep_loss = 0.0; n_batches = 0
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                with gpytorch.settings.cholesky_jitter(config.jitter):
                    out = model(bx)
                    loss = -mll(out, by)
                if not torch.isfinite(loss):
                    n_nan += 1
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(likelihood.parameters()),
                    config.grad_clip_norm,
                )
                opt.step()
                ep_loss += float(loss.item()); n_batches += 1

            if sched is not None and ep >= config.warmup_epochs:
                sched.step()
            elbo_curve.append(-ep_loss / max(n_batches, 1))
            epoch_times.append(time.time() - ep_t0)

            if (ep > 0) and (ep % config.val_every == 0 or ep == config.effective_epochs() - 1):
                model.eval(); likelihood.eval()
                val_probs = _eval_proba(lambda x: _predict_val(model, x), val_x)
                val_auc = _auroc(val_probs, val_y.detach().cpu().numpy())
                val_auroc_curve.append(val_auc)
                if stopper.step(val_auc, model):
                    break

    except Exception as e:
        return ClassificationResultV4(
            dataset=dataset_name, model_name="SVGP-logit", M=M, seed=seed,
            success=False, error_message=f"{type(e).__name__}: {e}",
            n_epochs_trained=len(elbo_curve), training_time=time.time() - t_start,
            psi_M_init_used="n/a",
            svgp_matched_init_used=config.svgp_matched_init,
            lengthscale_heuristic_used=config.lengthscale_heuristic,
        )

    stopper.restore(model)
    model.eval(); likelihood.eval()
    test_probs = _eval_proba(lambda x: _predict_val(model, x), test_x)
    test_labs = test_y.detach().cpu().numpy()
    acc, auc, ece_w, ece_f, nll, brier = _all_metrics(test_probs, test_labs)

    return ClassificationResultV4(
        dataset=dataset_name, model_name="SVGP-logit", M=M, seed=seed,
        accuracy=acc, auroc=auc, ece=ece_w, ece_equal_freq=ece_f, nll=nll, brier=brier,
        val_best_auroc=stopper.best_metric, convergence_rate=float("nan"),
        n_epochs_trained=len(elbo_curve), training_time=time.time() - t_start,
        epoch_time_mean=float(np.mean(epoch_times)) if epoch_times else float("nan"),
        n_params=_count_params(model), n_nan_batches=n_nan,
        elbo_curve=elbo_curve, val_auroc_curve=val_auroc_curve,
        epoch_times=epoch_times, test_probs=test_probs, test_labels=test_labs,
        success=True, suite_tag="", n_train_effective=N,
        psi_M_init_used="n/a",
        svgp_matched_init_used=config.svgp_matched_init,
        lengthscale_heuristic_used=config.lengthscale_heuristic,
    )


# ============================================================================
# Coreset trainer (shared between Laplace-CVGP and PG-CVGP)
# ============================================================================

def _train_coreset_generic(
    ModelClass,
    model_name: str,
    train_x, train_y, test_x, test_y,
    num_inducing: int,
    config: ClassificationTrainConfigV4,
    seed: int, dataset_name: str,
    extra_kwargs: Optional[dict] = None,
) -> ClassificationResultV4:
    seed_torch(seed)
    t_start = time.time()
    D = train_x.shape[1]
    M = int(num_inducing)
    extra_kwargs = extra_kwargs or {}

    tr_x, tr_y, val_x, val_y = train_val_split(
        train_x, train_y, seed=seed,
        val_fraction=config.val_fraction, val_cap=config.val_cap,
    )
    N = len(tr_x)

    z = _init_inducing(tr_x, M, seed, use_kmeans=config.use_kmeans_init)

    # Build coreset model with all flags
    model = ModelClass(
        inducing_points=z, input_dim=D, N_train=N,
        train_x=tr_x, train_y=tr_y, jitter=config.jitter,
        n_gh=config.n_gh, detach_inner=config.detach_inner,
        psi_M_init=config.psi_M_init, seed=seed,
        beta_init_mode=config.beta_init_mode, freeze_beta=config.freeze_beta,
        **extra_kwargs,
    ).to(device=tr_x.device, dtype=tr_x.dtype)

    opt = _build_optimizer(model, config)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, config.effective_epochs() - config.warmup_epochs),
            eta_min=config.lr_min,
        ) if config.use_lr_schedule else None
    )

    loader = _make_loader(tr_x, tr_y, config.batch_size, seed)
    stopper = _ValEarlyStopper(config.effective_patience(), config.min_delta)

    elbo_curve, val_auroc_curve, epoch_times = [], [], []
    n_nan = 0

    def _predict_val(m, x):
        return m.predict_proba(x, n_mc=config.n_mc_pred)

    try:
        for ep in range(config.effective_epochs()):
            ep_t0 = time.time()
            model.train()

            # detach_inner warmup: force True for first inner_warmup_epochs
            if ep < config.inner_warmup_epochs:
                model.detach_inner = True
            else:
                model.detach_inner = config.detach_inner

            if ep < config.warmup_epochs:
                for pg in opt.param_groups:
                    pg["lr"] = config.learning_rate * _warmup_factor(ep, config.warmup_epochs)

            ep_loss = 0.0; n_batches = 0
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                with gpytorch.settings.cholesky_jitter(config.jitter):
                    obj = model.elbo(bx, by, N_total=N)
                if not torch.isfinite(obj):
                    n_nan += 1
                    continue
                (-obj).backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                opt.step()
                ep_loss += -float(obj.item())
                n_batches += 1

            if sched is not None and ep >= config.warmup_epochs:
                sched.step()
            elbo_curve.append(-ep_loss / max(n_batches, 1))
            epoch_times.append(time.time() - ep_t0)

            if (ep > 0) and (ep % config.val_every == 0 or ep == config.effective_epochs() - 1):
                model.eval()
                val_probs = _eval_proba(lambda x: _predict_val(model, x), val_x)
                val_auc = _auroc(val_probs, val_y.detach().cpu().numpy())
                val_auroc_curve.append(val_auc)
                if stopper.step(val_auc, model):
                    break

    except Exception as e:
        return ClassificationResultV4(
            dataset=dataset_name, model_name=model_name, M=M, seed=seed,
            success=False, error_message=f"{type(e).__name__}: {e}",
            n_epochs_trained=len(elbo_curve), training_time=time.time() - t_start,
            psi_M_init_used=config.psi_M_init,
            svgp_matched_init_used=False,
            lengthscale_heuristic_used=config.lengthscale_heuristic,
        )

    stopper.restore(model)
    model.eval()
    test_probs = _eval_proba(lambda x: _predict_val(model, x), test_x)
    test_labs = test_y.detach().cpu().numpy()
    acc, auc, ece_w, ece_f, nll, brier = _all_metrics(test_probs, test_labs)

    conv_rate = model.convergence_rate() if hasattr(model, "convergence_rate") else float("nan")

    # Beta_M telemetry: read the (possibly learned) beta_M off the restored model.
    if hasattr(model, "beta_M_stats"):
        b_mean, b_min, b_max = model.beta_M_stats()
    else:
        b_mean = b_min = b_max = float("nan")

    return ClassificationResultV4(
        dataset=dataset_name, model_name=model_name, M=M, seed=seed,
        accuracy=acc, auroc=auc, ece=ece_w, ece_equal_freq=ece_f, nll=nll, brier=brier,
        val_best_auroc=stopper.best_metric, convergence_rate=conv_rate,
        n_epochs_trained=len(elbo_curve), training_time=time.time() - t_start,
        epoch_time_mean=float(np.mean(epoch_times)) if epoch_times else float("nan"),
        n_params=_count_params(model), n_nan_batches=n_nan,
        elbo_curve=elbo_curve, val_auroc_curve=val_auroc_curve,
        epoch_times=epoch_times, test_probs=test_probs, test_labels=test_labs,
        success=True, suite_tag="", n_train_effective=N,
        psi_M_init_used=config.psi_M_init,
        svgp_matched_init_used=False,
        lengthscale_heuristic_used=config.lengthscale_heuristic,
        beta_M_mean_final=b_mean, beta_M_min_final=b_min, beta_M_max_final=b_max,
        beta_M_target_nm=float(N) / float(M),
        beta_init_mode_used=config.beta_init_mode,
        freeze_beta_used=config.freeze_beta,
    )


def train_laplace_cvgp(
    train_x, train_y, test_x, test_y, num_inducing, config, seed,
    dataset_name="unknown",
):
    return _train_coreset_generic(
        LaplaceCVGPClassifier, "Laplace-CVGP",
        train_x, train_y, test_x, test_y,
        num_inducing, config, seed, dataset_name,
        extra_kwargs={"n_newton": config.n_newton},
    )


def train_pg_cvgp(
    train_x, train_y, test_x, test_y, num_inducing, config, seed,
    dataset_name="unknown",
):
    return _train_coreset_generic(
        PGCVGPClassifier, "PG-CVGP",
        train_x, train_y, test_x, test_y,
        num_inducing, config, seed, dataset_name,
        extra_kwargs={"n_cavi": config.n_cavi},
    )


# ============================================================================
# Inducing initialisation
# ============================================================================

def _init_inducing(
    train_x: torch.Tensor, M: int, seed: int, use_kmeans: bool,
) -> torch.Tensor:
    """k-means or random subsample of training points as inducing locations.

    Bug 3 fix: cap M at N_avail so KMeans n_clusters <= n_samples. This is
    needed for small datasets (e.g. heart_disease N_train ~ 184 with M=200).
    The cap is logged so suite-level analysis can see it happened.
    """
    N = int(train_x.shape[0])
    M_eff = min(int(M), N)
    if M_eff < int(M):
        print(f"     [warn] capped M from {M} to {M_eff} (N_train={N})")
    if use_kmeans:
        from sklearn.cluster import MiniBatchKMeans
        N_fit = min(N, 20000)
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, size=N_fit, replace=False) if N_fit < N else np.arange(N)
        Xnp = train_x[idx].detach().cpu().numpy().astype(np.float64)
        km = MiniBatchKMeans(
            n_clusters=M_eff, random_state=seed, n_init=10, batch_size=min(1024, N_fit),
        )
        km.fit(Xnp)
        z = torch.tensor(km.cluster_centers_, dtype=train_x.dtype, device=train_x.device)
        return z
    # random subsample
    g = torch.Generator()
    g.manual_seed(seed)
    idx = torch.randperm(N, generator=g)[:M_eff]
    return train_x[idx].clone()


# ============================================================================
# Public dispatcher
# ============================================================================

_TRAIN_FNS_V4 = {
    "SVGP-probit": train_svgp_probit,
    "SVGP-logit": train_svgp_logit,
    "Laplace-CVGP": train_laplace_cvgp,
    "PG-CVGP": train_pg_cvgp,
}


def train_model(
    model_name: str,
    train_x: torch.Tensor, train_y: torch.Tensor,
    test_x: torch.Tensor, test_y: torch.Tensor,
    num_inducing: int,
    config: ClassificationTrainConfigV4,
    seed: int,
    dataset_name: str = "unknown",
) -> ClassificationResultV4:
    """
    v4 dispatcher. Recognises:
      "SVGP-probit", "SVGP-logit", "Laplace-CVGP", "PG-CVGP"
    """
    if model_name not in _TRAIN_FNS_V4:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(_TRAIN_FNS_V4)}"
        )
    return _TRAIN_FNS_V4[model_name](
        train_x, train_y, test_x, test_y,
        num_inducing, config, seed, dataset_name,
    )
