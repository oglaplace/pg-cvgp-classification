#!/usr/bin/env python3
"""
cvgp_classification_config_v5.py
================================
v6 v5 config extension. Adds five new suites:

dim_sweep         Dimensionality study D in {2,5,10,20,30,50,100}.
                  After Stage 2 fix, the data-gen ls and model-init ls
                  match. So the "SVGP fails at high D" finding is now
                  a real test, not an artifact.

calib_baselines   SVGP+TS comparison on small datasets.
                  ExactGP REMOVED (CB6).

large_scale       CoverType N=100K. Tests whether story scales.

beta_M_ablation   Beta=N/M vs Beta=1 with psi_M_init="zero" (default).
                  Together with full_2x2_ablation, isolates the
                  compression-prior effect from supervised init.

full_2x2_ablation 2x2 grid: psi_M_init in {labels, zero}
                            x beta in {N/M, 1}.
                  This is THE clean ablation that disentangles the
                  three effects (kernel-robust likelihood, supervised
                  init, compression weight).
"""

from __future__ import annotations

from typing import Any, Dict, List
import copy

from cvgp_classification_config_v4 import (   # noqa: F401
    TrainConfigV4,
    SuiteConfigV4,
    ExperimentCell,
    ALL_DATASETS, SMOKE_DATASETS, BASELINE_MODELS,
    default_train_config,
    build_main_suite, build_fairness_suite,
    build_psi_init_ablation_suite,
    build_matched_init_ablation_suite,
    build_lengthscale_ablation_suite,
    expand_suite_to_cells,
    apply_cli_overrides,
    dump_resolved_config_json, pretty_print_config,
)
from cvgp_classification_data_v5 import DIM_SWEEP_VALUES, ADULT_SWEEP_ROWS


def build_dim_sweep_suite(smoke_test: bool = False) -> SuiteConfigV4:
    Ds = [2, 10, 50] if smoke_test else DIM_SWEEP_VALUES
    return SuiteConfigV4(
        suite="dim_sweep",
        datasets=[f"dim_sweep_D{D}" for D in Ds],
        models=BASELINE_MODELS,
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[100],
        run_label="dim_sweep",
    )


def build_calib_baselines_suite(smoke_test: bool = False) -> SuiteConfigV4:
    return SuiteConfigV4(
        suite="calib_baselines",
        datasets=["breast_cancer", "heart_disease"],
        models=[
            "SVGP-probit", "SVGP-logit",
            "Laplace-CVGP", "PG-CVGP",
            "SVGP-probit+TS",
        ],
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        run_label="calib_baselines",
    )


def build_large_scale_suite(smoke_test: bool = False) -> SuiteConfigV4:
    return SuiteConfigV4(
        suite="large_scale",
        datasets=["covertype"],
        models=BASELINE_MODELS,
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        run_label="large_scale",
    )


def build_beta_M_ablation_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """
    Beta_M ablation: Beta=N/M (full model) vs Beta=1 (uniform).
    Default psi_M_init="zero" so this isolates the compression-prior effect.

    Pair with full_2x2_ablation for the complete disentanglement.
    """
    variants = []
    variant_to_model = {}
    per_variant: Dict[str, Dict[str, Any]] = {}
    for base in ["Laplace-CVGP", "PG-CVGP"]:
        # Full model with N/M
        v = base
        variants.append(v)
        variant_to_model[v] = base
        per_variant[v] = {"psi_M_init": "zero"}  # zero psi for fair comparison
        # Beta-One variant
        v = f"{base}-Beta1"
        variants.append(v)
        variant_to_model[v] = f"{base}-Beta1"   # routes to Beta1 dispatcher entry
        per_variant[v] = {"psi_M_init": "zero"}

    return SuiteConfigV4(
        suite="beta_M_ablation",
        datasets=["breast_cancer", "heart_disease", "adult_income"]
            if not smoke_test else SMOKE_DATASETS,
        models=variants,
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        per_variant_overrides=per_variant,
        variant_to_model=variant_to_model,
        run_label="beta_M_ablation",
    )


def build_full_2x2_ablation_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """
    Full 2x2 disentanglement matrix:
      psi_M_init in {labels, zero}  x  beta_M in {N/M, 1}

    For each (Laplace-CVGP, PG-CVGP) base model produces 4 variants:
      base-psi=labels-beta=NM   (current standard CVGP)
      base-psi=labels-beta=1    (compression off only)
      base-psi=zero-beta=NM     (supervised init off only)
      base-psi=zero-beta=1      (both off)

    Datasets focused on the disentanglement targets.
    """
    variants = []
    variant_to_model = {}
    per_variant: Dict[str, Dict[str, Any]] = {}
    for base in ["Laplace-CVGP", "PG-CVGP"]:
        for psi in ["labels", "zero"]:
            for beta_mode in ["NM", "1"]:
                v = f"{base}-psi={psi}-beta={beta_mode}"
                variants.append(v)
                if beta_mode == "1":
                    variant_to_model[v] = f"{base}-Beta1"
                else:
                    variant_to_model[v] = base
                per_variant[v] = {"psi_M_init": psi}
    return SuiteConfigV4(
        suite="full_2x2_ablation",
        datasets=["breast_cancer", "heart_disease", "adult_income"]
            if not smoke_test else SMOKE_DATASETS,
        models=variants,
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        per_variant_overrides=per_variant,
        variant_to_model=variant_to_model,
        run_label="full_2x2_ablation",
    )


def build_cvgp_main_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """CVGP-only re-run of the six-dataset main suite (Table 1 / 6 numbers).

    SVGP is unaffected by the beta_M bug so its archived numbers stand; we only
    re-run the coreset models. Run twice from the shell:
      Path A (fixed N/M):  --beta-init-mode correct --freeze-beta
      Path B (learnable):  --beta-init-mode correct
    """
    return SuiteConfigV4(
        suite="cvgp_main",
        datasets=ALL_DATASETS if not smoke_test else SMOKE_DATASETS,
        models=["Laplace-CVGP", "PG-CVGP"],
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        run_label="cvgp_main",
    )


def build_cvgp_large_scale_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """CVGP-only re-run of CoverType (Table 3 / Section 6.5)."""
    return SuiteConfigV4(
        suite="cvgp_large_scale",
        datasets=["covertype"],
        models=["Laplace-CVGP", "PG-CVGP"],
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        run_label="cvgp_large_scale",
    )


def build_adult_nsweep_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """
    Controlled N-sweep on adult_income: hold dataset/D/M fixed, vary only N,
    and run the full 2x2 (psi x beta) at each N. Converts the paper's
    "two data points" mechanism claim into a dose-response curve: Delta_beta
    should grow with N while Delta_psi shrinks. M fixed at 100 so N/M tracks N.
    Beta path (fixed/learnable) is set from the CLI, like full_2x2_ablation.
    """
    rows = (ADULT_SWEEP_ROWS[:2] if smoke_test else ADULT_SWEEP_ROWS)
    variants: List[str] = []
    variant_to_model: Dict[str, str] = {}
    per_variant: Dict[str, Dict[str, Any]] = {}
    for base in ["Laplace-CVGP", "PG-CVGP"]:
        for psi in ["labels", "zero"]:
            for beta_mode in ["NM", "1"]:
                v = f"{base}-psi={psi}-beta={beta_mode}"
                variants.append(v)
                variant_to_model[v] = f"{base}-Beta1" if beta_mode == "1" else base
                per_variant[v] = {"psi_M_init": psi}
    return SuiteConfigV4(
        suite="adult_nsweep",
        datasets=[f"adult_rows{r}" for r in rows],
        models=variants,
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[100],
        per_variant_overrides=per_variant,
        variant_to_model=variant_to_model,
        run_label="adult_nsweep",
    )


def build_suite_config_v5(suite: str, smoke_test: bool = False) -> SuiteConfigV4:
    builders = {
        # v4 suites
        "main": build_main_suite,
        "fairness": build_fairness_suite,
        "psi_init_ablation": build_psi_init_ablation_suite,
        "matched_init_ablation": build_matched_init_ablation_suite,
        "lengthscale_ablation": build_lengthscale_ablation_suite,
        # v5 suites
        "dim_sweep": build_dim_sweep_suite,
        "calib_baselines": build_calib_baselines_suite,
        "large_scale": build_large_scale_suite,
        "beta_M_ablation": build_beta_M_ablation_suite,
        "full_2x2_ablation": build_full_2x2_ablation_suite,
        # beta-fix reruns
        "cvgp_main": build_cvgp_main_suite,
        "cvgp_large_scale": build_cvgp_large_scale_suite,
        "adult_nsweep": build_adult_nsweep_suite,
    }
    if suite not in builders:
        raise ValueError(f"Unknown suite '{suite}'. Available: {sorted(builders.keys())}")
    return builders[suite](smoke_test=smoke_test)
