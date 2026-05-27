#!/usr/bin/env python3
"""
cvgp_classification_training_v5.py
==================================
v6 training extensions for the pivoted paper.

CHANGES vs previous v5
----------------------
- ExactGP routine REMOVED (CB6: previous implementation used
  ExactMarginalLogLikelihood with BernoulliLikelihood, which is not a
  valid objective and silently produced incorrect numbers).

- train_svgp_probit_with_temperature_scaling fully rewritten to use the
  rewritten GPTemperatureScaler that operates on the latent (mu, var)
  marginal rather than on probabilities. The old implementation
  reconstructed log(p/(1-p)) from probit-marginal probabilities, which
  is mathematically meaningless and made the "TS doesn't close the gap"
  claim unreliable.

- Beta-One ablation routines accept psi_M_init so the proper 2x2
  ablation {labels, zero} x {N/M, 1} can be run. Default psi_M_init
  for these routines is "zero" so the standard Beta-One setting
  isolates BOTH the compression prior and the supervised init off.
  Set config.psi_M_init = "labels" if you want compression-only-off.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch

from cvgp_classification_models import apply_median_heuristic_to_gpytorch_model
from cvgp_classification_models_v5 import (
    GPTemperatureScaler,
    LaplaceCVGPClassifier_BetaOne,
    PGCVGPClassifier_BetaOne,
)
from cvgp_classification_metrics import all_metrics as _all_metrics
from cvgp_classification_val_split import train_val_split

# Re-export from v4 for backward-compatible imports
from cvgp_classification_training_v4 import (   # noqa: F401
    ClassificationTrainConfigV4,
    ClassificationResultV4,
    train_svgp_probit, train_svgp_logit,
    train_laplace_cvgp, train_pg_cvgp,
    _train_coreset_generic, _build_optimizer, _make_loader, _ValEarlyStopper,
    _warmup_factor, _eval_proba, _init_inducing, _count_params,
    _apply_svgp_matched_init,
)
from cvgp_classification_metrics import auroc as _auroc
from cvgp_classification_determinism import seed_torch


# ============================================================================
# Result dataclass extension for v5
# ============================================================================

from dataclasses import dataclass, field, asdict


@dataclass
class ClassificationResultV5(ClassificationResultV4):
    """Adds TS-specific fields and beta_M flag."""
    temperature_value: float = float("nan")
    nll_before_ts: float = float("nan")
    ece_before_ts: float = float("nan")
    beta_M_mode: str = "N_over_M"   # "N_over_M" | "uniform" (Beta-One)


def _result_v4_to_v5(r: ClassificationResultV4, **extra) -> ClassificationResultV5:
    """Promote a v4 result to v5 with extra v5-only fields."""
    d = asdict(r)
    return ClassificationResultV5(**d, **extra)


# ============================================================================
# SVGP-probit + temperature scaling
# ============================================================================

def train_svgp_probit_with_temperature_scaling(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    num_inducing: int,
    config: ClassificationTrainConfigV4,
    seed: int,
    dataset_name: str = "unknown",
) -> ClassificationResultV5:
    """
    Train SVGP-probit, then fit a temperature on the validation marginal
    (mu, var) and apply to the test marginal. Reports both before-TS and
    after-TS metrics.

    This is the FIXED TS pipeline:
      1. Train SVGP-probit on tr_sub via val_x early stopping (CB1).
      2. Restore best val checkpoint.
      3. Compute (mu_val, var_val) on val_x.
      4. Fit GPTemperatureScaler(link="probit") on (mu_val, var_val, val_y).
      5. Compute (mu_test, var_test) on test_x; apply T to get calibrated probs.
      6. Report acc/auroc/ece/nll/brier AFTER TS as the primary metrics.
         The "before-TS" metrics are stored in nll_before_ts and ece_before_ts.

    The previous implementation was broken: it reconstructed fake "logits"
    from probit-marginal probabilities via log(p/(1-p)) and applied T to
    those. This is wrong because the probit link is Phi, not sigmoid; the
    correction operates on the wrong scale and discards variance info.
    The fix in GPTemperatureScaler (link="probit") applies T directly to
    mu and re-applies the probit link.
    """
    seed_torch(seed)
    t_start = time.time()

    # -- Stage 1: train SVGP-probit (this is just the v4 trainer in disguise) --
    # We need to keep the model around for marginal extraction, so we
    # don't reuse train_svgp_probit (which discards the model). Inline it.
    import gpytorch
    from gpytorch.likelihoods import BernoulliLikelihood
    from gpytorch.mlls import VariationalELBO
    from cvgp_classification_models import (
        SVGPClassifier, _init_psi_from_labels,
    )

    D = train_x.shape[1]
    M = int(num_inducing)

    tr_x, tr_y, val_x, val_y = train_val_split(
        train_x, train_y, seed=seed,
        val_fraction=config.val_fraction, val_cap=config.val_cap,
    )
    N = len(tr_x)

    z = _init_inducing(tr_x, M, seed, use_kmeans=config.use_kmeans_init)
    model = SVGPClassifier(
        z, input_dim=D, jitter=config.jitter,
        variational_init_var=config.svgp_variational_init_var,
    ).to(device=tr_x.device, dtype=tr_x.dtype)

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

    try:
        for ep in range(config.effective_epochs()):
            ep_t0 = time.time()
            model.train(); likelihood.train()
            if ep < config.warmup_epochs:
                for pg in opt.param_groups:
                    pg["lr"] = config.learning_rate * _warmup_factor(ep, config.warmup_epochs)
            ep_loss = 0.0; nb = 0
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                with gpytorch.settings.cholesky_jitter(config.jitter):
                    out = model(bx)
                    loss = -mll(out, by)
                if not torch.isfinite(loss):
                    n_nan += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(likelihood.parameters()),
                    config.grad_clip_norm,
                )
                opt.step()
                ep_loss += float(loss.item()); nb += 1
            if sched is not None and ep >= config.warmup_epochs:
                sched.step()
            elbo_curve.append(-ep_loss / max(nb, 1))
            epoch_times.append(time.time() - ep_t0)
            if (ep > 0) and (ep % config.val_every == 0 or ep == config.effective_epochs() - 1):
                model.eval(); likelihood.eval()
                val_probs = _eval_proba(lambda x: model.predict_proba(x, likelihood), val_x)
                val_auc = _auroc(val_probs, val_y.detach().cpu().numpy())
                val_auroc_curve.append(val_auc)
                if stopper.step(val_auc, model):
                    break
    except Exception as e:
        return ClassificationResultV5(
            dataset=dataset_name, model_name="SVGP-probit+TS", M=M, seed=seed,
            success=False, error_message=f"{type(e).__name__}: {e}",
            n_epochs_trained=len(elbo_curve), training_time=time.time() - t_start,
            psi_M_init_used="n/a",
            svgp_matched_init_used=config.svgp_matched_init,
            lengthscale_heuristic_used=config.lengthscale_heuristic,
        )

    stopper.restore(model)
    model.eval(); likelihood.eval()

    # Step 2: BEFORE-TS metrics on test (no scaling)
    test_probs_before = _eval_proba(lambda x: model.predict_proba(x, likelihood), test_x)
    test_labs = test_y.detach().cpu().numpy()
    acc0, auc0, ece_w0, ece_f0, nll0, brier0 = _all_metrics(test_probs_before, test_labs)

    # Step 3: extract (mu, var) on val set -> fit T -> apply to test
    with torch.no_grad():
        mu_val, var_val = model.predict_marginal(val_x)
        mu_test, var_test = model.predict_marginal(test_x)

    ts = GPTemperatureScaler(link="probit", n_gh=config.n_gh).to(
        device=tr_x.device, dtype=tr_x.dtype,
    )
    ts.fit(
        mu_val.to(dtype=tr_x.dtype),
        var_val.to(dtype=tr_x.dtype),
        val_y.to(dtype=tr_x.dtype).detach(),
    )
    T_val = float(ts.T.item())

    with torch.no_grad():
        test_probs_after = ts(
            mu_test.to(device=tr_x.device, dtype=tr_x.dtype),
            var_test.to(device=tr_x.device, dtype=tr_x.dtype),
        ).detach().cpu().numpy()

    acc, auc, ece_w, ece_f, nll, brier = _all_metrics(test_probs_after, test_labs)

    return ClassificationResultV5(
        dataset=dataset_name, model_name="SVGP-probit+TS", M=M, seed=seed,
        accuracy=acc, auroc=auc, ece=ece_w, ece_equal_freq=ece_f, nll=nll, brier=brier,
        val_best_auroc=stopper.best_metric, convergence_rate=float("nan"),
        n_epochs_trained=len(elbo_curve), training_time=time.time() - t_start,
        epoch_time_mean=float(np.mean(epoch_times)) if epoch_times else float("nan"),
        n_params=_count_params(model), n_nan_batches=n_nan,
        elbo_curve=elbo_curve, val_auroc_curve=val_auroc_curve,
        epoch_times=epoch_times, test_probs=test_probs_after, test_labels=test_labs,
        success=True, suite_tag="", n_train_effective=N,
        psi_M_init_used="n/a",
        svgp_matched_init_used=config.svgp_matched_init,
        lengthscale_heuristic_used=config.lengthscale_heuristic,
        temperature_value=T_val,
        nll_before_ts=nll0, ece_before_ts=ece_w0,
        beta_M_mode="N_over_M",
    )


# ============================================================================
# Beta-One coreset trainers
# ============================================================================

def train_laplace_cvgp_beta1(
    train_x, train_y, test_x, test_y, num_inducing, config, seed,
    dataset_name="unknown",
) -> ClassificationResultV5:
    """
    Laplace-CVGP with beta_M frozen at 1. Default psi_M_init for this
    routine is taken from config.psi_M_init (use "zero" for fully off,
    "labels" for compression-only-off).
    """
    r = _train_coreset_generic(
        LaplaceCVGPClassifier_BetaOne, "Laplace-CVGP-Beta1",
        train_x, train_y, test_x, test_y,
        num_inducing, config, seed, dataset_name,
        extra_kwargs={"n_newton": config.n_newton},
    )
    return _result_v4_to_v5(
        r, temperature_value=float("nan"),
        nll_before_ts=float("nan"), ece_before_ts=float("nan"),
        beta_M_mode="uniform",
    )


def train_pg_cvgp_beta1(
    train_x, train_y, test_x, test_y, num_inducing, config, seed,
    dataset_name="unknown",
) -> ClassificationResultV5:
    """PG-CVGP with beta_M frozen at 1. See train_laplace_cvgp_beta1."""
    r = _train_coreset_generic(
        PGCVGPClassifier_BetaOne, "PG-CVGP-Beta1",
        train_x, train_y, test_x, test_y,
        num_inducing, config, seed, dataset_name,
        extra_kwargs={"n_cavi": config.n_cavi},
    )
    return _result_v4_to_v5(
        r, temperature_value=float("nan"),
        nll_before_ts=float("nan"), ece_before_ts=float("nan"),
        beta_M_mode="uniform",
    )


# ============================================================================
# Dispatcher
# ============================================================================

_TRAIN_FNS_V5 = {
    # v4 base models
    "SVGP-probit": train_svgp_probit,
    "SVGP-logit": train_svgp_logit,
    "Laplace-CVGP": train_laplace_cvgp,
    "PG-CVGP": train_pg_cvgp,
    # v5 additions
    "SVGP-probit+TS": train_svgp_probit_with_temperature_scaling,
    "Laplace-CVGP-Beta1": train_laplace_cvgp_beta1,
    "PG-CVGP-Beta1": train_pg_cvgp_beta1,
}


def train_model(
    model_name: str,
    train_x: torch.Tensor, train_y: torch.Tensor,
    test_x: torch.Tensor, test_y: torch.Tensor,
    num_inducing: int,
    config: ClassificationTrainConfigV4,
    seed: int,
    dataset_name: str = "unknown",
):
    """
    v5 dispatcher. Recognises everything in v4 plus:
      "SVGP-probit+TS", "Laplace-CVGP-Beta1", "PG-CVGP-Beta1"
    Returns ClassificationResultV5 (which is a superset of V4 fields).
    """
    if model_name not in _TRAIN_FNS_V5:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(_TRAIN_FNS_V5)}"
        )
    r = _TRAIN_FNS_V5[model_name](
        train_x, train_y, test_x, test_y,
        num_inducing, config, seed, dataset_name,
    )
    # Promote v4 results to v5 to keep return type consistent
    if isinstance(r, ClassificationResultV5):
        return r
    return _result_v4_to_v5(
        r, temperature_value=float("nan"),
        nll_before_ts=float("nan"), ece_before_ts=float("nan"),
        beta_M_mode="N_over_M",
    )
