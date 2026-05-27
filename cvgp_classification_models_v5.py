#!/usr/bin/env python3
"""
cvgp_classification_models_v5.py
================================
v6 model extensions for the pivoted paper.

CHANGES vs previous v5
----------------------
- ExactGPClassifier REMOVED. The previous implementation used
  ExactMarginalLogLikelihood with BernoulliLikelihood, which is not a valid
  exact-GP-classifier objective (ExactMLL requires a Gaussian likelihood).
  The "gold-standard reference" claim was therefore unsound. If you need
  an exact GP classifier, use Laplace-CVGP at M=N (which IS the standard
  Laplace-approximation exact GP classifier) or implement a proper Laplace
  exact GP separately.

- TemperatureScaler REWRITTEN to operate on the latent function marginal
  (mu, var) rather than on probabilities. The previous version reconstructed
  fake "logits" via log(p/(1-p)) from probit-marginal probabilities, which
  is mathematically meaningless for probit GPs. The new version applies
  T directly to mu and re-applies the link function. See the class
  docstring for the math.

- Beta-One ablations now also accept psi_M_init, so you can run the proper
  2x2 ablation: {labels, zero} psi_M  x  {N/M, 1} beta_M.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Re-export base components from the rewritten models module
from cvgp_classification_models import (   # noqa: F401
    SVGPClassifier,
    SVGPClassifierLogistic,
    LogisticLikelihood,
    LaplaceCVGPClassifier,
    PGCVGPClassifier,
    _rbf_kernel,
    _adaptive_cholesky,
    _chol_solve,
    _gaussian_kl_from_chol,
    _expected_log_bernoulli,
    _expected_sigmoid_gaussian,
    _marginal_stats,
    _median_heuristic_log_ls,
    _softplus_inv,
    apply_median_heuristic_to_gpytorch_model,
    _init_psi_from_labels,
    _init_psi_M,
    _init_log_bM,
)


# ===========================================================================
# Temperature scaling for GPs (FIXED: operates on latent marginal)
# ===========================================================================

class GPTemperatureScaler(nn.Module):
    """
    Post-hoc temperature scaling for Gaussian Process classifiers.

    Unlike Guo-style temperature scaling for neural networks, where logits
    are well-defined as the pre-softmax linear output, GP classifiers
    produce probabilities via a link function applied to a Gaussian latent
    marginal q(f*) = N(mu*, var*). The "logit" in that context is mu* itself
    (for the logistic link) or mu*/sqrt(1+var*) (for the probit link).

    The previous implementation reconstructed log(p/(1-p)) from the
    marginal probability and applied T to that quantity. This is wrong:
    it inverts the link function as if it were sigmoid even when the
    underlying GP uses probit, and it discards the variance information.

    This implementation:
        For LOGISTIC link: p_T(x) = E_{f~N(mu/T, var/T^2)}[sigmoid(f)]
        For PROBIT link:   p_T(x) = Phi( (mu/T) / sqrt(1 + var/T^2) )

    Both reduce to standard temperature scaling in the limit var -> 0.

    The temperature is fit by minimising NLL on a held-out validation
    set whose (mu, var) and labels you supply via fit().
    """

    def __init__(self, link: str = "probit", n_gh: int = 20) -> None:
        super().__init__()
        if link not in {"probit", "logit"}:
            raise ValueError(f"link must be 'probit' or 'logit', got {link!r}")
        self.link = link
        self.n_gh = n_gh
        # Parameterise log T so T > 0 automatically
        self.log_T = nn.Parameter(torch.zeros(1))

    @property
    def T(self) -> torch.Tensor:
        return self.log_T.exp().clamp(min=0.05, max=20.0)

    def forward(self, mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        """
        Apply temperature scaling to (mu, var) and return calibrated probs.
        T is applied to BOTH the mean and the variance (mu/T, var/T^2),
        which is equivalent to rescaling the latent function f -> f/T.
        """
        T = self.T
        mu_t = mu / T
        var_t = var / (T ** 2)
        if self.link == "logit":
            return _expected_sigmoid_gaussian(mu_t, var_t.clamp(min=1e-8), self.n_gh)
        else:  # probit
            denom = (1.0 + var_t.clamp(min=1e-8)).sqrt()
            link_arg = mu_t / denom
            normal = torch.distributions.Normal(
                torch.zeros((), dtype=mu.dtype, device=mu.device),
                torch.ones((), dtype=mu.dtype, device=mu.device),
            )
            return normal.cdf(link_arg).clamp(1e-7, 1.0 - 1e-7)

    def fit(
        self,
        val_mu: torch.Tensor,
        val_var: torch.Tensor,
        val_labels: torch.Tensor,
        max_iter: int = 200,
        lr: float = 0.01,
    ) -> "GPTemperatureScaler":
        """
        Fit T by minimising binary NLL on validation data.

        val_mu, val_var: (N_val,) latent marginal at val points (no_grad).
        val_labels:      (N_val,) {0., 1.}.
        """
        # Detach inputs — the only learnable param is log_T
        val_mu = val_mu.detach()
        val_var = val_var.detach()
        val_labels = val_labels.detach().to(val_mu.dtype)

        opt = torch.optim.LBFGS([self.log_T], lr=lr, max_iter=max_iter)

        def closure():
            opt.zero_grad()
            p = self.forward(val_mu, val_var).clamp(1e-7, 1.0 - 1e-7)
            nll = F.binary_cross_entropy(p, val_labels)
            nll.backward()
            return nll

        try:
            opt.step(closure)
        except Exception:
            # If LBFGS fails (rare numerical issues), fall back to T=1
            with torch.no_grad():
                self.log_T.fill_(0.0)
        return self


# ===========================================================================
# Beta-One ablations (CB2 fix: now also accept psi_M_init)
# ===========================================================================

class PGCVGPClassifier_BetaOne(PGCVGPClassifier):
    """
    PG-CVGP with beta_M frozen to 1 (no compression prior).

    Use psi_M_init="zero" together with this to fully isolate the
    compression-prior effect from the supervised-init effect.

    The 2x2 ablation matrix the paper requires:
        psi="labels", beta=N/M -> standard PG-CVGP
        psi="labels", beta=1   -> compression off only
        psi="zero",   beta=N/M -> supervised init off only
        psi="zero",   beta=1   -> both off (uniform pseudo-coreset)
    """
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        with torch.no_grad():
            raw_one = math.log(math.expm1(1.0))
            self.log_bM.data.fill_(raw_one)
        self.log_bM.requires_grad_(False)

    @property
    def beta_M(self) -> torch.Tensor:
        return torch.ones(
            self.M,
            dtype=self.X_M.dtype,
            device=self.X_M.device,
        )

    def parameter_groups(self):
        # Drop log_bM from optimisation since it's frozen
        return {
            "kernel": [self.log_ls, self.log_os],
            "inducing": [self.X_M],
            "coreset": [self.psi_M],
        }


class LaplaceCVGPClassifier_BetaOne(LaplaceCVGPClassifier):
    """Laplace-CVGP counterpart of PGCVGPClassifier_BetaOne."""
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        with torch.no_grad():
            raw_one = math.log(math.expm1(1.0))
            self.log_bM.data.fill_(raw_one)
        self.log_bM.requires_grad_(False)

    @property
    def beta_M(self) -> torch.Tensor:
        return torch.ones(
            self.M,
            dtype=self.X_M.dtype,
            device=self.X_M.device,
        )

    def parameter_groups(self):
        return {
            "kernel": [self.log_ls, self.log_os],
            "inducing": [self.X_M],
            "coreset": [self.psi_M],
        }
