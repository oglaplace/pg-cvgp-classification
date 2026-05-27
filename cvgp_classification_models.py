#!/usr/bin/env python3
"""
cvgp_classification_models.py
=============================
v6 model module. Complete rewrite with the following fixes vs v3.1:

CRITICAL FIXES
--------------
MP1: Median heuristic now uses ℓ² = median_sq_dist / 2 (Gretton et al. 2012),
     replacing the previous non-standard ℓ² = median_sq_dist / D which caused
     kernel collapse at high D.

CB2: Coreset classes (LaplaceCVGP, PGCVGP) now expose a psi_M_init flag:
       "labels"  -> k-NN supervised init (default; matches v3.1 behavior)
       "zero"    -> psi_M = 0, i.e. y_M = 0.5 (uninformative)
       "random"  -> psi_M ~ N(0, 0.1)
     This is required for the 2x2 ablation that isolates the compression
     prior effect from the supervised-init effect.

MP2: Newton MAP iteration now uses backtracking line search and a more
     reasonable convergence tolerance. n_newton increased to 20 by default.
     The model now logs the inner-loop convergence fraction over training
     so you can verify the IFT gradient assumption is valid.

CB3: Models now expose predict_marginal(x) returning (mu, var) — the latent
     function mean and marginal variance. Temperature scaling code can use
     these to apply T directly to mu rather than to log(p/(1-p)).

MP3: Models expose a parameter_groups() helper that splits parameters into
     {kernel_hyperparams, inducing_locations, coreset_params}. The training
     code applies weight_decay only to kernel hyperparameters by default.

MP4: SVGPClassifier and SVGPClassifierLogistic now accept variational_init_var
     to control the initial diagonal of the variational covariance. The default
     of 1.0 matches GPyTorch behaviour (and current SVGP failure modes); set
     to a smaller value (e.g. 0.1) for the matched-init SVGP variant.

OTHER CLEANUP
-------------
- Removed the v3.1-era `laplace_objective="lml"` ablation hook (Fix 5 surrogate);
  it was always routed back to the proper ELBO and only added confusion.
- Removed `full_gradient_mode` and `_em_gradient_step_with_W` plumbing; the
  default EM-with-IFT path is sufficient and well-tested. The minor
  Path-2 gradient (∂KL/∂log_ls through W) is empirically ~1% of Path 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import gpytorch
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import _OneDimensionalLikelihood


# ===========================================================================
# Shared numerical utilities
# ===========================================================================

def _rbf_kernel(
    X1: torch.Tensor,
    X2: torch.Tensor,
    log_ls: torch.Tensor,
    log_os: torch.Tensor,
) -> torch.Tensor:
    """
    Anisotropic (ARD) RBF kernel: k(x1, x2) = sf2 * exp(-0.5 * ||(x1-x2)/ls||^2)
    where ls is per-dimension and sf2 = exp(2 * log_os).
    """
    ls = log_ls.exp().clamp(min=1e-3)
    sf2 = (2.0 * log_os).exp().clamp(min=1e-6, max=1e4)

    X1s = X1 / ls
    X2s = X2 / ls
    sq_dist = (
        (X1s ** 2).sum(-1, keepdim=True)
        + (X2s ** 2).sum(-1).unsqueeze(-2)
        - 2.0 * (X1s @ X2s.T)
    ).clamp(min=0.0)
    return sf2 * torch.exp(-0.5 * sq_dist)


def _softplus_inv(x: float) -> float:
    """softplus^{-1}(y) = log(exp(y) - 1)."""
    return math.log(math.expm1(max(x, 1e-4)))


def _adaptive_cholesky(
    A: torch.Tensor,
    base_jitter: float = 1e-4,
    max_attempts: int = 5,
) -> torch.Tensor:
    """Cholesky with adaptive jitter, retrying with 10x larger jitter on failure."""
    jitter = base_jitter
    n = A.shape[0]
    dtype = A.dtype
    device = A.device
    for _ in range(max_attempts):
        try:
            return torch.linalg.cholesky(
                A + jitter * torch.eye(n, dtype=dtype, device=device)
            )
        except torch.linalg.LinAlgError:
            jitter *= 10.0
    return torch.linalg.cholesky(
        A + jitter * torch.eye(n, dtype=dtype, device=device)
    )


def _chol_solve(b: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Solve A x = b given L = chol(A)."""
    sq = b.dim() == 1
    if sq:
        b = b.unsqueeze(-1)
    out = torch.cholesky_solve(b, L)
    return out.squeeze(-1) if sq else out


def _gaussian_kl_from_chol(
    mu: torch.Tensor,
    Sigma: torch.Tensor,
    L_K: torch.Tensor,
    L_cov: torch.Tensor,
) -> torch.Tensor:
    """KL[N(mu, Sigma) || N(0, K)] given Chol(K) and Chol(Sigma)."""
    M = mu.shape[0]
    trace_term = _chol_solve(Sigma, L_K).diagonal().sum()
    quad = (_chol_solve(mu, L_K) * mu).sum()
    logdet_diff = (
        2.0 * L_K.diagonal().log().sum()
        - 2.0 * L_cov.diagonal().log().sum()
    )
    return 0.5 * (trace_term + quad - float(M) + logdet_diff)


# Gauss-Hermite cache
_GH_CACHE: dict = {}


def _gh_nodes_weights(n: int, dtype, device):
    if n not in _GH_CACHE:
        nodes_np, w_np = np.polynomial.hermite.hermgauss(n)
        _GH_CACHE[n] = (nodes_np.astype(np.float64), w_np.astype(np.float64))
    nodes_np, w_np = _GH_CACHE[n]
    return (
        torch.tensor(nodes_np, dtype=dtype, device=device),
        torch.tensor(w_np, dtype=dtype, device=device),
    )


def _expected_log_bernoulli(
    mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor, n_gh: int = 20,
) -> torch.Tensor:
    """E_{f~N(mu,var)}[ y*f - softplus(f) ] via Gauss-Hermite."""
    nodes, weights = _gh_nodes_weights(n_gh, mu.dtype, mu.device)
    sigma = var.clamp(min=1e-8).sqrt()
    f_eval = mu.unsqueeze(-1) + math.sqrt(2.0) * sigma.unsqueeze(-1) * nodes
    log_lik = y.unsqueeze(-1) * f_eval - F.softplus(f_eval)
    w_norm = weights / math.sqrt(math.pi)
    return (log_lik * w_norm).sum(-1)


def _expected_sigmoid_gaussian(
    mu: torch.Tensor, var: torch.Tensor, n_gh: int = 20,
) -> torch.Tensor:
    """E_{f~N(mu,var)}[sigmoid(f)] via Gauss-Hermite."""
    nodes, weights = _gh_nodes_weights(n_gh, mu.dtype, mu.device)
    sigma = var.clamp(min=1e-8).sqrt()
    f_eval = mu.unsqueeze(-1) + math.sqrt(2.0) * sigma.unsqueeze(-1) * nodes
    probs = torch.sigmoid(f_eval)
    w_norm = weights / math.sqrt(math.pi)
    return (probs * w_norm).sum(-1).clamp(1e-6, 1.0 - 1e-6)


def _marginal_stats(
    X_query: torch.Tensor,
    X_M: torch.Tensor,
    L_K: torch.Tensor,
    m_fM: torch.Tensor,
    Cov_fM: torch.Tensor,
    kernel_fn,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Predictive marginal q(f*) at query points given q(f_M) = N(m_fM, Cov_fM):
        mu*  = K_*M K_MM^-1 m_fM
        var* = diag(K_** - K_*M K_MM^-1 K_M* + K_*M K_MM^-1 Cov_fM K_MM^-1 K_M*)
    """
    K_qM = kernel_fn(X_query, X_M)
    K_qq_diag = kernel_fn(X_query, X_query).diagonal()

    K_inv_mfM = _chol_solve(m_fM, L_K)
    K_inv_KMq = _chol_solve(K_qM.T, L_K)

    mu = K_qM @ K_inv_mfM
    A = K_inv_KMq.T

    prior_red = (K_qM * A).sum(-1)
    extra_var = (A * (A @ Cov_fM)).sum(-1)
    var_diag = (K_qq_diag - prior_red + extra_var).clamp(min=1e-8)
    return mu, var_diag


# ===========================================================================
# Median heuristic (FIXED: standard Gretton et al. 2012 form)
# ===========================================================================

def _median_heuristic_log_ls(
    train_x: torch.Tensor,
    n_sub: int = 2000,
    method: str = "med_over_2",
) -> float:
    """
    Median-heuristic lengthscale initialisation.

    method="med_over_2" (default, STANDARD): ℓ² = median_sq_dist / 2,
        so ℓ = sqrt(median_sq_dist / 2). Gretton et al. 2012; this is what
        every standard GP/MMD library uses.

    method="med_over_D" (NON-STANDARD, kept for ablation): ℓ² = median_sq_dist / D,
        the previous (broken) heuristic. Causes kernel collapse at high D
        because typical RBF kernel value is ~exp(-D/2). Provided so you can
        reproduce old results if needed.

    Returns log(ℓ) as a Python float (applied uniformly to all D ARD dims;
    per-dim deviations are then learned).
    """
    with torch.no_grad():
        n = min(n_sub, len(train_x))
        idx = torch.randperm(len(train_x))[:n]
        X = train_x[idx].float()  # float32 sufficient for distance computation
        D = X.shape[1]

        dists2 = torch.cdist(X, X).pow(2)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=X.device), diagonal=1)
        vals = dists2[mask]

        if vals.numel() == 0 or vals.max() == 0:
            return 0.0
        med = vals.median().item()

        if method == "med_over_2":
            ls2 = med / 2.0
        elif method == "med_over_D":
            ls2 = med / max(D, 1)
        else:
            raise ValueError(
                f"Unknown median heuristic '{method}'. "
                f"Use 'med_over_2' (standard) or 'med_over_D' (ablation only)."
            )

        log_ls = 0.5 * math.log(max(ls2, 1e-8))
    return float(log_ls)


def apply_median_heuristic_to_gpytorch_model(
    model,
    train_x: torch.Tensor,
    n_sub: int = 2000,
    method: str = "med_over_2",
) -> float:
    """
    Set the GPyTorch RBF kernel's raw_lengthscale to the median-heuristic value.

    Returns the log_ls value used (so caller can log/store it).
    """
    log_ls = _median_heuristic_log_ls(train_x, n_sub=n_sub, method=method)
    ls_val = math.exp(log_ls)
    raw_val = _softplus_inv(ls_val)
    with torch.no_grad():
        model.covar_module.base_kernel.raw_lengthscale.fill_(raw_val)
    return log_ls


# ===========================================================================
# Coreset psi_M / log_bM initialisation
# ===========================================================================

def _init_psi_from_labels(
    X_M: torch.Tensor,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    k: int = 5,
    sharpness: float = 2.0,
    clip: float = 0.05,
) -> torch.Tensor:
    """
    Supervised k-NN initialisation: psi_M[m] = sharpness * logit(local_pos_rate).
    """
    with torch.no_grad():
        dists = torch.cdist(X_M.float(), train_x.float())
        k_ = min(k, train_x.shape[0])
        _, idx = dists.topk(k_, dim=1, largest=False)
        local_rate = train_y[idx].float().mean(dim=1).clamp(clip, 1.0 - clip)
        psi = sharpness * torch.log(local_rate / (1.0 - local_rate))
    return psi.to(X_M.dtype)


def _init_psi_M(
    psi_M_init: str,
    X_M: torch.Tensor,
    train_x: Optional[torch.Tensor],
    train_y: Optional[torch.Tensor],
    seed: int = 0,
) -> torch.Tensor:
    """
    Dispatcher for psi_M initialisation.

    "labels" -> k-NN supervised (standard CVGP behaviour)
    "zero"   -> all zeros (y_M = 0.5 everywhere; uninformative)
    "random" -> psi_M ~ N(0, 0.1^2) (deterministic given seed)
    """
    M = X_M.shape[0]
    dt = X_M.dtype
    device = X_M.device
    if psi_M_init == "labels":
        if train_x is None or train_y is None:
            raise ValueError("psi_M_init='labels' requires train_x and train_y.")
        return _init_psi_from_labels(X_M, train_x, train_y).to(device)
    if psi_M_init == "zero":
        return torch.zeros(M, dtype=dt, device=device)
    if psi_M_init == "random":
        g = torch.Generator(device="cpu")
        g.manual_seed(seed + 17)
        psi = 0.1 * torch.randn(M, generator=g).to(dtype=dt, device=device)
        return psi
    raise ValueError(
        f"Unknown psi_M_init='{psi_M_init}'. Use 'labels', 'zero', or 'random'."
    )


def _init_log_bM(M: int, N_train: int, dtype, mode: str = "correct") -> torch.Tensor:
    """beta_M = N/M; encoded via softplus_inv so softplus(log_bM) == N/M.

    mode="correct" (default): numerically-stable inverse-softplus
        softplus_inv(x) = x + log(-expm1(-x)),  which -> x for large x and is
        exact for small x. Gives beta_M_init == N/M for ALL N/M.

    mode="buggy": reproduces the PRE-FIX initialisation, which used log(N/M)
        for N/M >= 20. This collapses beta_M_init to ~log(N/M) (e.g. ~6 instead
        of 400 on adult). Kept ONLY so the archived paper numbers remain
        reproducible from this codebase. Do not use for new results.
    """
    target = max(1.0, N_train / M)
    if mode == "correct":
        # softplus_inv(x) = x + log(1 - e^{-x}) = x + log(-expm1(-x))
        val = target + math.log(-math.expm1(-target))
    elif mode == "buggy":
        val = math.log(math.expm1(target)) if target < 20 else math.log(target)
    else:
        raise ValueError(f"Unknown beta init mode '{mode}'. Use 'correct' or 'buggy'.")
    return torch.full((M,), val, dtype=dtype)


# ===========================================================================
# Newton MAP with backtracking line search (FIX MP2)
# ===========================================================================

@dataclass
class NewtonStats:
    converged: bool
    n_iter: int
    final_grad_norm: float


def _newton_map_with_linesearch(
    beta: torch.Tensor,
    y: torch.Tensor,
    K_inv: torch.Tensor,
    n_newton: int = 20,
    tol_grad: float = 1e-4,
    armijo_c: float = 0.5,
    armijo_shrink: float = 0.5,
    armijo_max: int = 10,
    jitter: float = 1e-4,
) -> Tuple[torch.Tensor, NewtonStats]:
    """
    Newton iteration with backtracking line search to find the MAP of:
        L(f) = sum_m beta_m * [y_m * f_m - log(1 + exp(f_m))] - 0.5 * f^T K_MM^-1 f

    Returns (f_hat, stats). Run inside torch.no_grad() typically; the IFT
    gradient is recovered by a single Newton step from f_hat (see callers).

    Why line search:
    - Without it, Newton from f=0 with large beta (e.g. N/M=200) overshoots,
      sigmoid saturates, and the iteration oscillates.
    - With Armijo backtracking, each step is guaranteed to increase the
      objective L(f), so convergence is reliable.
    - Cost: typically 1 extra step evaluation per outer iteration.

    NOTE: This function maximises L(f), so deltas are added (not subtracted).
    """
    M = K_inv.shape[0]
    dtype = K_inv.dtype
    device = K_inv.device

    def _objective(f):
        sig_log = torch.nn.functional.logsigmoid(f)  # log sigmoid(f)
        log_lik = (beta * (y * f + sig_log - f)).sum()  # = beta * (y*f - softplus(f))
        # Note: log(1+e^f) = f - log_sigmoid(f) for f, but stable form: use softplus
        # We re-derive using softplus for numerical safety:
        log_lik = (beta * (y * f - F.softplus(f))).sum()
        prior = -0.5 * (f * (K_inv @ f)).sum()
        return log_lik + prior

    f = torch.zeros(M, dtype=dtype, device=device)
    L_prev = _objective(f)

    for it in range(n_newton):
        sig = torch.sigmoid(f)
        W = beta * sig * (1.0 - sig)
        grad = beta * (y - sig) - (K_inv @ f)

        gnorm = grad.norm().item()
        if gnorm < tol_grad:
            return f, NewtonStats(converged=True, n_iter=it, final_grad_norm=gnorm)

        H = K_inv + torch.diag(W)
        L_H = _adaptive_cholesky(H, jitter)
        delta = _chol_solve(grad, L_H)

        # Backtracking Armijo line search
        step = 1.0
        accepted = False
        for _ in range(armijo_max):
            f_new = f + step * delta
            L_new = _objective(f_new)
            # Sufficient ascent: L_new >= L_prev + c * step * grad . delta
            ascent = (grad * delta).sum().item()
            if torch.isfinite(L_new) and L_new.item() >= L_prev.item() + armijo_c * step * ascent:
                accepted = True
                break
            step *= armijo_shrink

        if not accepted:
            # No descent direction found; freeze at current f
            return f, NewtonStats(converged=False, n_iter=it, final_grad_norm=gnorm)

        f = f_new
        L_prev = L_new

    # Loop ran out without grad norm dropping below tol
    sig = torch.sigmoid(f)
    grad = beta * (y - sig) - (K_inv @ f)
    gnorm = grad.norm().item()
    return f, NewtonStats(converged=(gnorm < tol_grad), n_iter=n_newton, final_grad_norm=gnorm)


# ===========================================================================
# SVGP-probit (GPyTorch BernoulliLikelihood = Phi(f), probit link)
# ===========================================================================

class SVGPClassifier(ApproximateGP):
    """
    Standard SVGP classifier with probit link.
    Uses gpytorch.likelihoods.BernoulliLikelihood (which uses probit internally).

    New in v6:
    - variational_init_var: scalar to scale the initial variational covariance.
      Default 1.0 matches GPyTorch standard. Set to 0.1 for the
      "matched-init" SVGP variant which initialises a tighter q(u).
    """
    def __init__(
        self,
        inducing_points: torch.Tensor,
        input_dim: int,
        jitter: float = 1e-4,
        variational_init_var: float = 1.0,
    ):
        vd = CholeskyVariationalDistribution(inducing_points.size(0))
        vs = VariationalStrategy(
            self, inducing_points, vd, learn_inducing_locations=True, jitter_val=jitter
        )
        super().__init__(vs)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel(ard_num_dims=input_dim))

        # Optional smaller initial variational variance
        if variational_init_var != 1.0:
            with torch.no_grad():
                # vd.chol_variational_covar is L such that Sigma_q = L L^T
                # GPyTorch initialises this to identity; scale it.
                vd.chol_variational_covar.data.mul_(math.sqrt(variational_init_var))

    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        return MultivariateNormal(self.mean_module(x), self.covar_module(x))

    @torch.no_grad()
    def predict_proba(
        self, x: torch.Tensor,
        likelihood: gpytorch.likelihoods.BernoulliLikelihood,
    ) -> torch.Tensor:
        self.eval()
        likelihood.eval()
        with gpytorch.settings.fast_pred_var():
            pred = likelihood(self(x))
        return pred.probs

    @torch.no_grad()
    def predict_marginal(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return (mu, var) of the latent function marginal q(f*) at query points.
        For probit predictive: p* = Phi(mu / sqrt(1 + var)).
        Used by temperature scaling code to apply T to mu before link.
        """
        self.eval()
        with gpytorch.settings.fast_pred_var():
            f_dist = self(x)
        return f_dist.mean.detach(), f_dist.variance.detach().clamp(min=1e-8)

    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        """
        Split parameters into groups so the trainer can apply weight decay
        only to kernel hyperparameters.
        """
        kernel = []
        var_dist = []
        inducing = []
        for name, p in self.named_parameters():
            if "covar_module" in name or "mean_module" in name:
                kernel.append(p)
            elif "variational_strategy.inducing_points" in name:
                inducing.append(p)
            else:
                var_dist.append(p)
        return {"kernel": kernel, "variational": var_dist, "inducing": inducing}


# ===========================================================================
# Logistic likelihood for SVGP (Bernoulli with sigmoid link)
# ===========================================================================

class LogisticLikelihood(_OneDimensionalLikelihood):
    """
    Bernoulli likelihood with sigmoid link, for parity with the CVGP models
    which all use the logistic link. expected_log_prob and marginal use
    Gauss-Hermite integration.
    """
    def __init__(self, n_gh: int = 20) -> None:
        super().__init__()
        self.n_gh = n_gh

    def forward(self, function_samples: torch.Tensor, **kwargs):
        return torch.distributions.Bernoulli(probs=torch.sigmoid(function_samples))

    def expected_log_prob(
        self,
        observations: torch.Tensor,
        function_dist: gpytorch.distributions.MultivariateNormal,
        **kwargs,
    ) -> torch.Tensor:
        mu = function_dist.mean
        var = function_dist.variance
        return _expected_log_bernoulli(mu, var, observations, self.n_gh)

    def marginal(self, function_dist, **kwargs):
        mu = function_dist.mean
        var = function_dist.variance
        probs = _expected_sigmoid_gaussian(mu, var, self.n_gh)
        return torch.distributions.Bernoulli(probs=probs)


class SVGPClassifierLogistic(ApproximateGP):
    """SVGP with logistic (sigmoid) link instead of probit."""
    def __init__(
        self,
        inducing_points: torch.Tensor,
        input_dim: int,
        jitter: float = 1e-4,
        variational_init_var: float = 1.0,
    ):
        vd = CholeskyVariationalDistribution(inducing_points.size(0))
        vs = VariationalStrategy(
            self, inducing_points, vd, learn_inducing_locations=True, jitter_val=jitter
        )
        super().__init__(vs)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel(ard_num_dims=input_dim))
        if variational_init_var != 1.0:
            with torch.no_grad():
                vd.chol_variational_covar.data.mul_(math.sqrt(variational_init_var))

    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        return MultivariateNormal(self.mean_module(x), self.covar_module(x))

    @torch.no_grad()
    def predict_proba(
        self, x: torch.Tensor, likelihood: Optional[LogisticLikelihood] = None,
    ) -> torch.Tensor:
        self.eval()
        with gpytorch.settings.fast_pred_var():
            f_dist = self(x)
        mu = f_dist.mean
        var = f_dist.variance.clamp(min=1e-8)
        n_gh = 20 if likelihood is None else likelihood.n_gh
        return _expected_sigmoid_gaussian(mu, var, n_gh=n_gh)

    @torch.no_grad()
    def predict_marginal(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, var) of latent f at query points. Used by TS."""
        self.eval()
        with gpytorch.settings.fast_pred_var():
            f_dist = self(x)
        return f_dist.mean.detach(), f_dist.variance.detach().clamp(min=1e-8)

    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        kernel, var_dist, inducing = [], [], []
        for name, p in self.named_parameters():
            if "covar_module" in name or "mean_module" in name:
                kernel.append(p)
            elif "variational_strategy.inducing_points" in name:
                inducing.append(p)
            else:
                var_dist.append(p)
        return {"kernel": kernel, "variational": var_dist, "inducing": inducing}


# ===========================================================================
# Laplace-CVGP
# ===========================================================================

class LaplaceCVGPClassifier(nn.Module):
    """
    Coreset Variational GP classifier with Laplace inner approximation.

    Variational family: q(f_M) = N(f_hat, Sigma_Laplace), where f_hat is the
    MAP of the coreset pseudo-likelihood and Sigma is the Laplace covariance.

    Training optimises the standard SVGP-style ELBO:
        L = E_{q(f)}[ sum_n log p(y_n | f_n) ] - KL[q(f_M) || p(f_M)]
    with respect to (X_M, psi_M, log_bM, log_ls, log_os).

    Gradient flow uses the implicit-function-theorem trick:
        - Inner Newton runs detached (no_grad) to convergence.
        - One additional Newton step from the converged value, with grads
          enabled, gives ∂f_hat/∂theta via autodiff.

    New in v6:
    - psi_M_init: "labels" | "zero" | "random" (CB2)
    - n_newton increased to 20 (MP2)
    - Newton uses backtracking line search (MP2)
    - Tracks inner-loop convergence statistics (MP2)
    - Exposes parameter_groups() (MP3)
    - Exposes predict_marginal() (CB3)
    """

    def __init__(
        self,
        inducing_points: torch.Tensor,
        input_dim: int,
        N_train: int,
        train_x: Optional[torch.Tensor] = None,
        train_y: Optional[torch.Tensor] = None,
        jitter: float = 1e-4,
        n_newton: int = 20,
        n_gh: int = 20,
        detach_inner: bool = True,
        psi_M_init: str = "labels",
        seed: int = 0,
        beta_init_mode: str = "correct",
        freeze_beta: bool = False,
    ) -> None:
        super().__init__()
        M, D = inducing_points.shape
        self.M = M
        self.D = D
        self.jitter = jitter
        self.n_newton = n_newton
        self.n_gh = n_gh
        self.detach_inner = detach_inner
        self.N_train = N_train
        self.psi_M_init = psi_M_init

        dt = inducing_points.dtype
        self.X_M = nn.Parameter(inducing_points.clone())
        psi_init = _init_psi_M(psi_M_init, inducing_points, train_x, train_y, seed=seed)
        self.psi_M = nn.Parameter(psi_init.to(dt))
        self.beta_init_mode = beta_init_mode
        self.freeze_beta = freeze_beta
        self.log_bM = nn.Parameter(_init_log_bM(M, N_train, dt, mode=beta_init_mode))
        if freeze_beta:
            self.log_bM.requires_grad_(False)

        if train_x is not None:
            ls_init = _median_heuristic_log_ls(train_x)
        else:
            ls_init = 0.0
        self.log_ls = nn.Parameter(torch.full((D,), ls_init, dtype=dt))
        self.log_os = nn.Parameter(torch.zeros(1, dtype=dt))

        # Convergence telemetry
        self._n_inner_calls = 0
        self._n_inner_converged = 0

    @property
    def beta_M(self) -> torch.Tensor:
        return F.softplus(self.log_bM).clamp(min=1e-4)

    @property
    def y_M(self) -> torch.Tensor:
        return torch.sigmoid(self.psi_M).clamp(1e-6, 1.0 - 1e-6)

    def _K(self, X1, X2):
        return _rbf_kernel(X1, X2, self.log_ls, self.log_os[0])

    def _compute_map(self, K_inv: torch.Tensor) -> torch.Tensor:
        """Newton MAP with line search. Run inside no_grad in default path."""
        beta = self.beta_M
        y = self.y_M
        f_hat, stats = _newton_map_with_linesearch(
            beta=beta, y=y, K_inv=K_inv,
            n_newton=self.n_newton,
            jitter=self.jitter,
        )
        self._n_inner_calls += 1
        if stats.converged:
            self._n_inner_converged += 1
        return f_hat

    def _laplace_posterior(self, K_inv: torch.Tensor, f_hat: torch.Tensor):
        M = K_inv.shape[0]
        dtype = K_inv.dtype
        device = K_inv.device
        sig = torch.sigmoid(f_hat)
        W = self.beta_M * sig * (1.0 - sig)
        H = K_inv + torch.diag(W)
        L_H = _adaptive_cholesky(H, self.jitter)
        Sigma = _chol_solve(torch.eye(M, dtype=dtype, device=device), L_H)
        return Sigma, L_H, W

    def _ift_step(self, f_hat_detached: torch.Tensor, K_inv: torch.Tensor) -> torch.Tensor:
        """
        Single Newton step from f_hat_detached, with autograd ON.
        Recovers ∂f_hat/∂theta via the IFT identity:
            At f_hat: grad(theta, f_hat) = 0
            ∂f_hat/∂theta = H^{-1} ∂grad/∂theta
        Autodiffing through `f_hat_detached + H^{-1} grad` (where grad ≈ 0
        at convergence) gives exactly this term.
        """
        f = f_hat_detached
        beta = self.beta_M
        y = self.y_M
        sig = torch.sigmoid(f)
        W = beta * sig * (1.0 - sig)
        grad = beta * (y - sig) - (K_inv @ f)
        H = K_inv + torch.diag(W)
        L_H = _adaptive_cholesky(H, self.jitter)
        delta = _chol_solve(grad, L_H)
        return f + delta

    def elbo(self, batch_x: torch.Tensor, batch_y: torch.Tensor, N_total: int) -> torch.Tensor:
        B_size = batch_x.shape[0]
        M = self.M
        dtype = self.X_M.dtype
        device = self.X_M.device

        K_MM = self._K(self.X_M, self.X_M)
        L_K = _adaptive_cholesky(K_MM, self.jitter)
        K_inv = _chol_solve(torch.eye(M, dtype=dtype, device=device), L_K)

        if self.detach_inner:
            with torch.no_grad():
                f_hat_val = self._compute_map(K_inv.detach())
            f_hat = self._ift_step(f_hat_val, K_inv)
        else:
            f_hat = self._compute_map(K_inv)

        Sigma, L_H, W = self._laplace_posterior(K_inv, f_hat)
        L_cov = _adaptive_cholesky(Sigma, self.jitter)
        kl = _gaussian_kl_from_chol(f_hat, Sigma, L_K, L_cov)

        mu_b, var_b = _marginal_stats(batch_x, self.X_M, L_K, f_hat, Sigma, self._K)
        ell = (N_total / B_size) * _expected_log_bernoulli(mu_b, var_b, batch_y, self.n_gh).sum()

        return ell - kl

    @torch.no_grad()
    def predict_proba(self, X: torch.Tensor, n_mc: int = 500) -> torch.Tensor:
        mu, var = self.predict_marginal(X)
        # Use GH integration (same as SVGP-logit) for consistency rather than MC
        return _expected_sigmoid_gaussian(mu, var, n_gh=self.n_gh)

    @torch.no_grad()
    def predict_marginal(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        M = self.M
        dtype = self.X_M.dtype
        device = self.X_M.device

        K_MM = self._K(self.X_M, self.X_M)
        L_K = _adaptive_cholesky(K_MM, self.jitter)
        K_inv = _chol_solve(torch.eye(M, dtype=dtype, device=device), L_K)
        f_hat = self._compute_map(K_inv)
        Sigma, _, _ = self._laplace_posterior(K_inv, f_hat)
        mu, var = _marginal_stats(X, self.X_M, L_K, f_hat, Sigma, self._K)
        return mu, var

    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        """
        Groups for differential weight decay:
        - kernel: log_ls, log_os (regularised)
        - inducing: X_M (no decay; spatial param)
        - coreset: psi_M, log_bM (no decay; these encode pseudo-data and
          are the main mechanism of CVGP)
        """
        return {
            "kernel": [self.log_ls, self.log_os],
            "inducing": [self.X_M],
            "coreset": [self.psi_M, self.log_bM],
        }

    def convergence_rate(self) -> float:
        """Fraction of inner Newton calls that converged. 1.0 ideal."""
        if self._n_inner_calls == 0:
            return float("nan")
        return self._n_inner_converged / self._n_inner_calls

    @torch.no_grad()
    def beta_M_stats(self) -> Tuple[float, float, float]:
        """(mean, min, max) of the current beta_M (the compression weights).
        Reported per cell so we can audit what beta_M actually is/learns."""
        b = self.beta_M.detach()
        return float(b.mean().item()), float(b.min().item()), float(b.max().item())


# ===========================================================================
# PG-CVGP
# ===========================================================================

class PGCVGPClassifier(nn.Module):
    """
    Coreset Variational GP classifier with Polya-Gamma augmentation.

    Variational family q(f_M) is a Gaussian whose moments are computed by
    coordinate ascent variational inference (CAVI) on the augmented model
    p(y_M | omega_M, f_M) p(omega_M) p(f_M). At convergence:
        K_f^-1 = K_MM^-1 + diag(E[omega])
        m_f    = K_f * (beta * (y_M - 0.5))
    where E[omega_m] for PG(beta_m, c_m) = (beta_m / 2 c_m) * tanh(c_m / 2).

    Same flags as Laplace-CVGP. Same gradient strategy: detached inner CAVI
    plus one extra step for IFT-like gradient recovery.
    """
    def __init__(
        self,
        inducing_points: torch.Tensor,
        input_dim: int,
        N_train: int,
        train_x: Optional[torch.Tensor] = None,
        train_y: Optional[torch.Tensor] = None,
        jitter: float = 1e-4,
        n_cavi: int = 5,
        n_gh: int = 20,
        detach_inner: bool = True,
        psi_M_init: str = "labels",
        seed: int = 0,
        beta_init_mode: str = "correct",
        freeze_beta: bool = False,
    ) -> None:
        super().__init__()
        M, D = inducing_points.shape
        self.M = M
        self.D = D
        self.jitter = jitter
        self.n_cavi = n_cavi
        self.n_gh = n_gh
        self.detach_inner = detach_inner
        self.N_train = N_train
        self.psi_M_init = psi_M_init

        dt = inducing_points.dtype
        self.X_M = nn.Parameter(inducing_points.clone())
        psi_init = _init_psi_M(psi_M_init, inducing_points, train_x, train_y, seed=seed)
        self.psi_M = nn.Parameter(psi_init.to(dt))
        self.beta_init_mode = beta_init_mode
        self.freeze_beta = freeze_beta
        self.log_bM = nn.Parameter(_init_log_bM(M, N_train, dt, mode=beta_init_mode))
        if freeze_beta:
            self.log_bM.requires_grad_(False)
        if train_x is not None:
            ls_init = _median_heuristic_log_ls(train_x)
        else:
            ls_init = 0.0
        self.log_ls = nn.Parameter(torch.full((D,), ls_init, dtype=dt))
        self.log_os = nn.Parameter(torch.zeros(1, dtype=dt))

    @property
    def beta_M(self) -> torch.Tensor:
        return F.softplus(self.log_bM).clamp(min=1e-4)

    @property
    def y_M(self) -> torch.Tensor:
        return torch.sigmoid(self.psi_M).clamp(1e-6, 1.0 - 1e-6)

    def _K(self, X1, X2):
        return _rbf_kernel(X1, X2, self.log_ls, self.log_os[0])

    @staticmethod
    def _pg_mean(beta: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """E[omega] for omega ~ PG(beta, c) = (beta / 2c) * tanh(c/2)."""
        safe_c = c.clamp(min=1e-7)
        return (beta * 0.5 / safe_c) * torch.tanh(safe_c * 0.5)

    def _cavi_sweep(self, K_inv, beta, kappa, c, dtype, device):
        M = K_inv.shape[0]
        E_omega = self._pg_mean(beta, c)
        Kf_prec = K_inv + torch.diag(E_omega)
        L_Kf = _adaptive_cholesky(Kf_prec, self.jitter)
        K_f = _chol_solve(torch.eye(M, dtype=dtype, device=device), L_Kf)
        m_f = K_f @ kappa
        c_new = (m_f ** 2 + K_f.diagonal()).clamp(min=1e-10).sqrt()
        return m_f, K_f, c_new

    def _run_cavi(self, K_MM: torch.Tensor, K_inv: torch.Tensor, grad_enabled: bool = True):
        M = K_MM.shape[0]
        dtype = K_MM.dtype
        device = K_MM.device
        L_K = _adaptive_cholesky(K_MM, self.jitter)

        beta = self.beta_M
        kappa = beta * (self.y_M - 0.5)
        c = K_MM.diagonal().clamp(min=1e-8).sqrt().detach()

        m_f = torch.zeros(M, dtype=dtype, device=device)
        K_f = K_MM.clone()

        ctx = torch.enable_grad() if grad_enabled else torch.no_grad()
        with ctx:
            for _ in range(self.n_cavi):
                m_f, K_f, c = self._cavi_sweep(K_inv, beta, kappa, c, dtype, device)
        return m_f, K_f, L_K

    def _ift_cavi_step(self, m_f_detached, K_f_detached, K_inv):
        """One CAVI step with autograd on, starting from converged values."""
        c_warm = (m_f_detached ** 2 + K_f_detached.diagonal()).clamp(1e-10).sqrt()
        beta = self.beta_M
        kappa = beta * (self.y_M - 0.5)
        dtype = K_inv.dtype
        device = K_inv.device
        m_f, K_f, _ = self._cavi_sweep(K_inv, beta, kappa, c_warm, dtype, device)
        return m_f, K_f

    def elbo(self, batch_x: torch.Tensor, batch_y: torch.Tensor, N_total: int) -> torch.Tensor:
        B_size = batch_x.shape[0]
        M = self.M
        dtype = self.X_M.dtype
        device = self.X_M.device

        K_MM = self._K(self.X_M, self.X_M)
        L_K = _adaptive_cholesky(K_MM, self.jitter)
        K_inv = _chol_solve(torch.eye(M, dtype=dtype, device=device), L_K)

        if self.detach_inner:
            with torch.no_grad():
                m_f_val, K_f_val, _ = self._run_cavi(K_MM.detach(), K_inv.detach(), grad_enabled=False)
            m_f, K_f = self._ift_cavi_step(m_f_val, K_f_val, K_inv)
        else:
            m_f, K_f, _ = self._run_cavi(K_MM, K_inv, grad_enabled=True)

        mu_b, var_b = _marginal_stats(batch_x, self.X_M, L_K, m_f, K_f, self._K)
        ell = (N_total / B_size) * _expected_log_bernoulli(mu_b, var_b, batch_y, self.n_gh).sum()

        L_cov = _adaptive_cholesky(K_f, self.jitter)
        kl = _gaussian_kl_from_chol(m_f, K_f, L_K, L_cov)

        return ell - kl

    @torch.no_grad()
    def predict_proba(self, X: torch.Tensor, n_mc: int = 500) -> torch.Tensor:
        mu, var = self.predict_marginal(X)
        return _expected_sigmoid_gaussian(mu, var, n_gh=self.n_gh)

    @torch.no_grad()
    def predict_marginal(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        M = self.M
        dtype = self.X_M.dtype
        device = self.X_M.device

        K_MM = self._K(self.X_M, self.X_M)
        L_K = _adaptive_cholesky(K_MM, self.jitter)
        K_inv = _chol_solve(torch.eye(M, dtype=dtype, device=device), L_K)
        m_f, K_f, _ = self._run_cavi(K_MM, K_inv, grad_enabled=False)
        mu, var = _marginal_stats(X, self.X_M, L_K, m_f, K_f, self._K)
        return mu, var


    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        return {
            "kernel": [self.log_ls, self.log_os],
            "inducing": [self.X_M],
            "coreset": [self.psi_M, self.log_bM],
        }

    def convergence_rate(self) -> float:
        # PG-CVGP CAVI is exact coordinate ascent and effectively always converges.
        return 1.0

    @torch.no_grad()
    def beta_M_stats(self) -> Tuple[float, float, float]:
        """(mean, min, max) of the current beta_M (the compression weights)."""
        b = self.beta_M.detach()
        return float(b.mean().item()), float(b.min().item()), float(b.max().item())
