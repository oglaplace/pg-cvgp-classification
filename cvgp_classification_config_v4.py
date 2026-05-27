#!/usr/bin/env python3
"""
cvgp_classification_config_v4.py
================================
v6 config module. ExperimentCell is the canonical unit of experimental work:
each cell knows its dataset, model variant, M, seed, and config overrides.

A SuiteConfigV4 expands to a list of ExperimentCells via expand_suite_to_cells().
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Literal, Optional
import copy
import json

from cvgp_classification_training_v4 import ClassificationTrainConfigV4


# Re-export for convenience
TrainConfigV4 = ClassificationTrainConfigV4


SuiteName = Literal[
    "main", "fairness", "ablation", "scalingN", "scalingM",
    "psi_init_ablation", "matched_init_ablation", "lengthscale_ablation",
]


# ============================================================================
# ExperimentCell
# ============================================================================

@dataclass
class ExperimentCell:
    """
    One unit of work: train this model variant on this dataset with these
    config overrides, then record results.

    model_variant is a unique string ID (e.g. 'SVGP-probit-matched',
    'Laplace-CVGP-psi=zero'). It maps to:
      - model_name: one of the dispatcher-recognised names
      - config_overrides: dict of TrainConfigV4 fields to override

    The model_variant string is what appears in the CSV's 'model' column.
    """
    dataset: str
    model_variant: str
    model_name: str            # dispatcher key
    M: int
    seed: int
    config_overrides: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Suite config (declarative; expanded via builder helpers)
# ============================================================================

@dataclass
class SuiteConfigV4:
    suite: str
    datasets: List[str]
    models: List[str]                    # model_name strings
    seeds: List[int]
    m_grid: List[int]

    # Optional per-suite overrides (applied to all cells unless overridden later)
    config_overrides: Dict[str, Any] = field(default_factory=dict)

    # Per-model overrides keyed by model_variant
    per_variant_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Mapping from model_variant -> model_name for cases where a single model
    # appears with multiple distinct configs (e.g. matched-init ablation)
    variant_to_model: Dict[str, str] = field(default_factory=dict)

    n_grid: Optional[List[int]] = None
    fixed_M: Optional[int] = None

    generate_plots: bool = True
    save_curves: bool = True
    run_label: str = ""


# ============================================================================
# Defaults
# ============================================================================

ALL_DATASETS = [
    "synthetic_moons", "banana", "breast_cancer",
    "heart_disease", "adult_income", "mnist_3v5",
]
SMOKE_DATASETS = ["banana", "breast_cancer"]

BASELINE_MODELS = ["SVGP-probit", "SVGP-logit", "Laplace-CVGP", "PG-CVGP"]


def default_train_config(smoke_test: bool = False) -> TrainConfigV4:
    cfg = TrainConfigV4(smoke_test=smoke_test)
    if smoke_test:
        cfg.batch_size = 256
        cfg.num_epochs = 50
        cfg.patience = 15
        cfg.warmup_epochs = 5
        cfg.val_every = 5
        cfg.n_mc_pred = 200
    return cfg


# ============================================================================
# Suite builders
# ============================================================================

def build_main_suite(smoke_test: bool = False) -> SuiteConfigV4:
    return SuiteConfigV4(
        suite="main",
        datasets=ALL_DATASETS if not smoke_test else SMOKE_DATASETS,
        models=BASELINE_MODELS,
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        run_label="main",
    )


def build_fairness_suite(smoke_test: bool = False) -> SuiteConfigV4:
    return SuiteConfigV4(
        suite="fairness",
        datasets=ALL_DATASETS if not smoke_test else SMOKE_DATASETS,
        models=["SVGP-probit", "SVGP-logit"],
        seeds=[0, 1] if smoke_test else [0, 1, 2, 3, 4],
        m_grid=[50] if smoke_test else [50, 100, 200],
        run_label="fairness",
    )


def build_psi_init_ablation_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """
    Disentangle the supervised-init effect from compression-prior effect.
    For each coreset model, run with psi_M_init in {labels, zero, random}.

    Variants:
      Laplace-CVGP-psi=labels, Laplace-CVGP-psi=zero, Laplace-CVGP-psi=random
      PG-CVGP-psi=labels,      PG-CVGP-psi=zero,      PG-CVGP-psi=random
    """
    variants = []
    variant_to_model = {}
    per_variant = {}
    for base in ["Laplace-CVGP", "PG-CVGP"]:
        for psi in ["labels", "zero", "random"]:
            v = f"{base}-psi={psi}"
            variants.append(v)
            variant_to_model[v] = base
            per_variant[v] = {"psi_M_init": psi}
    return SuiteConfigV4(
        suite="psi_init_ablation",
        datasets=["breast_cancer", "heart_disease", "adult_income", "mnist_3v5"]
            if not smoke_test else SMOKE_DATASETS,
        models=variants,
        seeds=[0, 1] if smoke_test else [0, 1, 2],
        m_grid=[50] if smoke_test else [50, 100, 200],
        per_variant_overrides=per_variant,
        variant_to_model=variant_to_model,
        run_label="psi_init_ablation",
    )


def build_matched_init_ablation_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """
    SVGP fairness study: compare default-init vs matched-init (k-NN-derived
    variational mean). Tests whether SVGP closes the gap when given the
    same supervised initialisation that CVGP uses.

    Variants:
      SVGP-probit-default, SVGP-probit-matched
      SVGP-logit-default,  SVGP-logit-matched
    """
    variants = []
    variant_to_model = {}
    per_variant = {}
    for base in ["SVGP-probit", "SVGP-logit"]:
        for matched in [False, True]:
            v = f"{base}-{'matched' if matched else 'default'}"
            variants.append(v)
            variant_to_model[v] = base
            per_variant[v] = {"svgp_matched_init": matched}
    return SuiteConfigV4(
        suite="matched_init_ablation",
        datasets=ALL_DATASETS if not smoke_test else SMOKE_DATASETS,
        models=variants,
        seeds=[0, 1] if smoke_test else [0, 1, 2],
        m_grid=[50] if smoke_test else [50, 100],
        per_variant_overrides=per_variant,
        variant_to_model=variant_to_model,
        run_label="matched_init_ablation",
    )


def build_lengthscale_ablation_suite(smoke_test: bool = False) -> SuiteConfigV4:
    """
    Compare standard median heuristic (med/2) vs old non-standard (med/D).
    All four base models, focused on datasets where the heuristic mattered most.
    """
    variants = []
    variant_to_model = {}
    per_variant = {}
    for base in BASELINE_MODELS:
        for heur in ["med_over_2", "med_over_D"]:
            tag = "std" if heur == "med_over_2" else "old"
            v = f"{base}-ls={tag}"
            variants.append(v)
            variant_to_model[v] = base
            per_variant[v] = {"lengthscale_heuristic": heur}
    return SuiteConfigV4(
        suite="lengthscale_ablation",
        datasets=["banana", "adult_income", "mnist_3v5"]
            if not smoke_test else SMOKE_DATASETS,
        models=variants,
        seeds=[0, 1] if smoke_test else [0, 1, 2],
        m_grid=[100] if smoke_test else [50, 100],
        per_variant_overrides=per_variant,
        variant_to_model=variant_to_model,
        run_label="lengthscale_ablation",
    )


def build_suite_config(suite: str, smoke_test: bool = False) -> SuiteConfigV4:
    builders = {
        "main": build_main_suite,
        "fairness": build_fairness_suite,
        "psi_init_ablation": build_psi_init_ablation_suite,
        "matched_init_ablation": build_matched_init_ablation_suite,
        "lengthscale_ablation": build_lengthscale_ablation_suite,
    }
    if suite not in builders:
        raise ValueError(f"Unknown suite '{suite}'. Available: {sorted(builders.keys())}")
    return builders[suite](smoke_test=smoke_test)


# ============================================================================
# Suite -> ExperimentCell expansion
# ============================================================================

def expand_suite_to_cells(suite_cfg: SuiteConfigV4) -> List[ExperimentCell]:
    """
    Cartesian product: datasets x models x M_grid x seeds.
    For each model_variant, look up model_name and per-variant overrides.
    """
    cells: List[ExperimentCell] = []
    for ds in suite_cfg.datasets:
        for variant in suite_cfg.models:
            model_name = suite_cfg.variant_to_model.get(variant, variant)
            base_overrides = dict(suite_cfg.config_overrides)
            base_overrides.update(suite_cfg.per_variant_overrides.get(variant, {}))
            for M in suite_cfg.m_grid:
                for seed in suite_cfg.seeds:
                    cells.append(ExperimentCell(
                        dataset=ds, model_variant=variant, model_name=model_name,
                        M=int(M), seed=int(seed),
                        config_overrides=copy.deepcopy(base_overrides),
                    ))
    return cells


# ============================================================================
# CLI overrides
# ============================================================================

def apply_cli_overrides(
    suite_cfg: SuiteConfigV4, train_cfg: TrainConfigV4,
    *,
    datasets=None, models=None, seeds=None, m_grid=None,
    epochs=None, batch_size=None, lr=None, wd=None,
    patience=None, n_gh=None, n_mc_pred=None, jitter=None,
    psi_M_init=None, lengthscale_heuristic=None,
    freeze_beta=None, beta_init_mode=None,
    no_plots=False, run_label=None,
):
    s = copy.deepcopy(suite_cfg); t = copy.deepcopy(train_cfg)
    if datasets: s.datasets = datasets
    if models: s.models = models
    if seeds: s.seeds = seeds
    if m_grid: s.m_grid = m_grid
    if epochs is not None: t.num_epochs = epochs
    if batch_size is not None: t.batch_size = batch_size
    if lr is not None: t.learning_rate = lr
    if wd is not None: t.weight_decay = wd
    if patience is not None: t.patience = patience
    if n_gh is not None: t.n_gh = n_gh
    if n_mc_pred is not None: t.n_mc_pred = n_mc_pred
    if jitter is not None: t.jitter = jitter
    if psi_M_init is not None: t.psi_M_init = psi_M_init
    if lengthscale_heuristic is not None: t.lengthscale_heuristic = lengthscale_heuristic
    if freeze_beta is not None: t.freeze_beta = freeze_beta
    if beta_init_mode is not None: t.beta_init_mode = beta_init_mode
    s.generate_plots = not no_plots
    if run_label is not None: s.run_label = run_label
    return s, t


def dump_resolved_config_json(out_path, suite_cfg, train_cfg, extra=None):
    payload = {"suite": asdict(suite_cfg), "train": asdict(train_cfg)}
    if extra: payload["extra"] = extra
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)


def pretty_print_config(suite_cfg, train_cfg):
    print("=" * 88)
    print(f"Suite: {suite_cfg.suite}  |  run_label={suite_cfg.run_label}")
    print(f"  datasets: {suite_cfg.datasets}")
    print(f"  models  : {suite_cfg.models}")
    print(f"  seeds   : {suite_cfg.seeds}  |  M-grid: {suite_cfg.m_grid}")
    if suite_cfg.config_overrides:
        print(f"  config overrides: {suite_cfg.config_overrides}")
    if suite_cfg.per_variant_overrides:
        print(f"  per-variant overrides:")
        for v, ov in suite_cfg.per_variant_overrides.items():
            print(f"    {v}: {ov}")
    print(f"  Train: epochs={train_cfg.effective_epochs()}, "
          f"batch={train_cfg.batch_size}, lr={train_cfg.learning_rate}, "
          f"patience={train_cfg.effective_patience()}")
    print(f"  Defaults: psi_M_init={train_cfg.psi_M_init}, "
          f"ls_heuristic={train_cfg.lengthscale_heuristic}, "
          f"svgp_matched={train_cfg.svgp_matched_init}")
    print("=" * 88)
