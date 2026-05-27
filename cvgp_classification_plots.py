#!/usr/bin/env python3
"""
cvgp_classification_plots.py
============================
Per-suite plotting dispatcher. All plots are saved as PNG with dpi=120
to keep file size <500KB each (so they fit in email attachments).

Public API:
    make_plots(suite_name, results_df, out_dir) -> List[Path]

Returns the list of generated plot files.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 120,
    "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})


# ============================================================================
# Helpers
# ============================================================================

def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _agg(df: pd.DataFrame, by, metric: str) -> pd.DataFrame:
    """Aggregate by mean / std / count over given grouping columns."""
    return df.groupby(by, dropna=False)[metric].agg(["mean", "std", "count"]).reset_index()


def _color_for_model(name: str) -> str:
    """Stable color per model variant (rough heuristic)."""
    name_l = name.lower()
    if "svgp-probit" in name_l: return "#1f77b4"
    if "svgp-logit" in name_l:  return "#ff7f0e"
    if "laplace-cvgp" in name_l: return "#2ca02c"
    if "pg-cvgp" in name_l: return "#d62728"
    if "ts" in name_l: return "#9467bd"
    return "#7f7f7f"


# ============================================================================
# Suite-specific plots
# ============================================================================

def _plot_main(df: pd.DataFrame, out: Path) -> List[Path]:
    """Per-dataset bar plots of ECE, AUROC, NLL across models."""
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    metrics = [("ece", "ECE", False), ("auroc", "AUROC", True), ("nll", "NLL", False)]
    for metric, label, higher_better in metrics:
        datasets = sorted(df["dataset"].unique())
        models = sorted(df["model"].unique())
        n = len(datasets)
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        for i, ds in enumerate(datasets):
            ax = axes[i // ncols][i % ncols]
            sub = df[df["dataset"] == ds]
            agg = _agg(sub, ["model"], metric).set_index("model").reindex(models)
            colors = [_color_for_model(m) for m in models]
            x = np.arange(len(models))
            ax.bar(x, agg["mean"].values, yerr=agg["std"].values, color=colors, capsize=3)
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=30, ha="right")
            ax.set_ylabel(label)
            ax.set_title(ds)
        # blank unused subplots
        for j in range(n, nrows * ncols):
            axes[j // ncols][j % ncols].axis("off")
        fig.suptitle(f"main: {label} per dataset (mean ± std over seeds × M)")
        paths.append(_save(fig, out / f"main_{metric}_per_dataset.png"))
    return paths


def _plot_dim_sweep(df: pd.DataFrame, out: Path) -> List[Path]:
    """Line plots of ECE/AUROC/NLL vs D for each model."""
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    df = df.copy()
    df["D"] = df["dataset"].apply(
        lambda s: int(s.split("dim_sweep_D")[-1]) if "dim_sweep_D" in s else -1
    )
    df = df[df["D"] > 0]
    if df.empty: return paths

    for metric, label in [("ece", "ECE"), ("auroc", "AUROC"), ("nll", "NLL")]:
        agg = _agg(df, ["model", "D"], metric)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m in sorted(agg["model"].unique()):
            sub = agg[agg["model"] == m].sort_values("D")
            ax.errorbar(
                sub["D"], sub["mean"], yerr=sub["std"], marker="o",
                label=m, color=_color_for_model(m), capsize=3,
            )
        ax.set_xlabel("D (input dimensionality)")
        ax.set_ylabel(label)
        ax.set_title(f"dim_sweep: {label} vs D")
        ax.set_xscale("log")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
        paths.append(_save(fig, out / f"dim_sweep_{metric}_vs_D.png"))
    return paths


def _plot_calib_baselines(df: pd.DataFrame, out: Path) -> List[Path]:
    """Bar chart of ECE before/after TS plus standard ECE comparison."""
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    # Standard ECE comparison
    paths += _plot_main(df, out)
    # TS-specific: ECE before vs after for SVGP-probit+TS
    ts = df[df["model"].str.contains("\\+TS", regex=True)].copy()
    if not ts.empty and "ece_before_ts" in ts.columns:
        agg_before = _agg(ts, ["dataset"], "ece_before_ts").set_index("dataset")
        agg_after = _agg(ts, ["dataset"], "ece").set_index("dataset")
        datasets = sorted(set(agg_before.index) & set(agg_after.index))
        x = np.arange(len(datasets))
        fig, ax = plt.subplots(figsize=(7, 4))
        w = 0.35
        ax.bar(x - w/2, agg_before.loc[datasets, "mean"].values, w,
               yerr=agg_before.loc[datasets, "std"].values, label="before TS", color="#cc6677", capsize=3)
        ax.bar(x + w/2, agg_after.loc[datasets, "mean"].values, w,
               yerr=agg_after.loc[datasets, "std"].values, label="after TS", color="#117733", capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=15, ha="right")
        ax.set_ylabel("ECE"); ax.set_title("calib_baselines: SVGP-probit ECE before/after TS")
        ax.legend()
        paths.append(_save(fig, out / "calib_ECE_before_after_TS.png"))
    return paths


def _plot_psi_init_ablation(df: pd.DataFrame, out: Path) -> List[Path]:
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    # extract base model and psi mode from variant
    df["base"] = df["model"].str.split("-psi=").str[0]
    df["psi_mode"] = df["model"].str.split("-psi=").str[1]
    for metric, label in [("ece", "ECE"), ("auroc", "AUROC"), ("nll", "NLL")]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, base in zip(axes, ["Laplace-CVGP", "PG-CVGP"]):
            sub = df[df["base"] == base]
            if sub.empty:
                ax.axis("off"); continue
            agg = _agg(sub, ["dataset", "psi_mode"], metric)
            datasets = sorted(agg["dataset"].unique())
            psi_modes = ["labels", "zero", "random"]
            x = np.arange(len(datasets))
            w = 0.27
            for i, p in enumerate(psi_modes):
                a = agg[agg["psi_mode"] == p].set_index("dataset").reindex(datasets)
                ax.bar(x + (i - 1) * w, a["mean"].values, w, yerr=a["std"].values,
                       label=f"psi={p}", capsize=2)
            ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=20, ha="right")
            ax.set_title(base); ax.set_ylabel(label); ax.legend(fontsize=8)
        fig.suptitle(f"psi_init_ablation: {label}")
        paths.append(_save(fig, out / f"psi_init_{metric}.png"))
    return paths


def _plot_matched_init_ablation(df: pd.DataFrame, out: Path) -> List[Path]:
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    df["base"] = df["model"].str.split("-(default|matched)", regex=True).str[0]
    df["mode"] = df["model"].str.extract(r"-(default|matched)$")[0]
    df = df.dropna(subset=["mode"])
    for metric, label in [("ece", "ECE"), ("auroc", "AUROC")]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, base in zip(axes, ["SVGP-probit", "SVGP-logit"]):
            sub = df[df["base"] == base]
            if sub.empty: ax.axis("off"); continue
            agg = _agg(sub, ["dataset", "mode"], metric)
            datasets = sorted(agg["dataset"].unique())
            x = np.arange(len(datasets))
            w = 0.4
            for i, m in enumerate(["default", "matched"]):
                a = agg[agg["mode"] == m].set_index("dataset").reindex(datasets)
                ax.bar(x + (i - 0.5) * w, a["mean"].values, w,
                       yerr=a["std"].values, label=m, capsize=3)
            ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=20, ha="right")
            ax.set_title(base); ax.set_ylabel(label); ax.legend()
        fig.suptitle(f"matched_init_ablation: {label}")
        paths.append(_save(fig, out / f"matched_init_{metric}.png"))
    return paths


def _plot_beta_M_ablation(df: pd.DataFrame, out: Path) -> List[Path]:
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    df["base"] = df["model"].str.replace("-Beta1", "", regex=False)
    df["beta_mode"] = df["model"].str.endswith("-Beta1").map({True: "1", False: "N/M"})
    for metric, label in [("ece", "ECE"), ("auroc", "AUROC")]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, base in zip(axes, ["Laplace-CVGP", "PG-CVGP"]):
            sub = df[df["base"] == base]
            if sub.empty: ax.axis("off"); continue
            agg = _agg(sub, ["dataset", "beta_mode"], metric)
            datasets = sorted(agg["dataset"].unique())
            x = np.arange(len(datasets))
            w = 0.4
            for i, b in enumerate(["N/M", "1"]):
                a = agg[agg["beta_mode"] == b].set_index("dataset").reindex(datasets)
                ax.bar(x + (i - 0.5) * w, a["mean"].values, w,
                       yerr=a["std"].values, label=f"β={b}", capsize=3)
            ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=20, ha="right")
            ax.set_title(base); ax.set_ylabel(label); ax.legend()
        fig.suptitle(f"beta_M_ablation: {label}")
        paths.append(_save(fig, out / f"beta_M_{metric}.png"))
    return paths


def _plot_full_2x2_ablation(df: pd.DataFrame, out: Path) -> List[Path]:
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    # parse variant: "{base}-psi={psi}-beta={NM|1}"
    parts = df["model"].str.extract(r"^(.*)-psi=(\w+)-beta=(\w+)$")
    df = df.assign(base=parts[0], psi=parts[1], beta=parts[2])
    df = df.dropna(subset=["base", "psi", "beta"])
    for metric, label in [("ece", "ECE"), ("nll", "NLL")]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, base in zip(axes, ["Laplace-CVGP", "PG-CVGP"]):
            sub = df[df["base"] == base]
            if sub.empty: ax.axis("off"); continue
            agg = _agg(sub, ["dataset", "psi", "beta"], metric)
            datasets = sorted(agg["dataset"].unique())
            cells = [("labels", "NM"), ("labels", "1"), ("zero", "NM"), ("zero", "1")]
            x = np.arange(len(datasets))
            w = 0.20
            for i, (p, b) in enumerate(cells):
                a = agg[(agg["psi"] == p) & (agg["beta"] == b)]\
                    .set_index("dataset").reindex(datasets)
                ax.bar(x + (i - 1.5) * w, a["mean"].values, w,
                       yerr=a["std"].values,
                       label=f"psi={p}, β={b}", capsize=2)
            ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=20, ha="right")
            ax.set_title(base); ax.set_ylabel(label); ax.legend(fontsize=8)
        fig.suptitle(f"full_2x2_ablation: {label}  (disentangling psi-init from beta-prior)")
        paths.append(_save(fig, out / f"full_2x2_{metric}.png"))
    return paths


def _plot_lengthscale_ablation(df: pd.DataFrame, out: Path) -> List[Path]:
    paths = []
    df = df[df["success"] == True].copy()
    if df.empty: return paths
    df["base"] = df["model"].str.replace(r"-ls=(std|old)$", "", regex=True)
    df["ls_mode"] = df["model"].str.extract(r"-ls=(std|old)$")[0]
    df = df.dropna(subset=["ls_mode"])
    for metric, label in [("ece", "ECE"), ("auroc", "AUROC")]:
        bases = sorted(df["base"].unique())
        fig, axes = plt.subplots(1, len(bases), figsize=(4 * len(bases), 4), sharey=True)
        if len(bases) == 1: axes = [axes]
        for ax, base in zip(axes, bases):
            sub = df[df["base"] == base]
            agg = _agg(sub, ["dataset", "ls_mode"], metric)
            datasets = sorted(agg["dataset"].unique())
            x = np.arange(len(datasets))
            w = 0.4
            for i, m in enumerate(["std", "old"]):
                a = agg[agg["ls_mode"] == m].set_index("dataset").reindex(datasets)
                ax.bar(x + (i - 0.5) * w, a["mean"].values, w,
                       yerr=a["std"].values,
                       label=f"ls={m}", capsize=2)
            ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=20, ha="right")
            ax.set_title(base); ax.set_ylabel(label); ax.legend(fontsize=8)
        fig.suptitle(f"lengthscale_ablation: {label}")
        paths.append(_save(fig, out / f"lengthscale_{metric}.png"))
    return paths


def _plot_large_scale(df: pd.DataFrame, out: Path) -> List[Path]:
    return _plot_main(df, out)  # same plots, different title implicitly


# ============================================================================
# Dispatcher
# ============================================================================

PLOT_FUNCS = {
    "main": _plot_main,
    "fairness": _plot_main,
    "dim_sweep": _plot_dim_sweep,
    "calib_baselines": _plot_calib_baselines,
    "psi_init_ablation": _plot_psi_init_ablation,
    "matched_init_ablation": _plot_matched_init_ablation,
    "beta_M_ablation": _plot_beta_M_ablation,
    "full_2x2_ablation": _plot_full_2x2_ablation,
    "lengthscale_ablation": _plot_lengthscale_ablation,
    "large_scale": _plot_large_scale,
}


def make_plots(
    suite_name: str, results_df: pd.DataFrame, out_dir,
    fallback_to_main: bool = True,
) -> List[Path]:
    """Generate all plots for a suite. Returns list of generated paths."""
    out = Path(out_dir)
    fn = PLOT_FUNCS.get(suite_name)
    if fn is None and fallback_to_main:
        fn = _plot_main
    elif fn is None:
        return []
    try:
        return fn(results_df, out)
    except Exception as e:
        # Don't crash the whole run on plotting issues
        with open(out / "plot_error.log", "w") as f:
            import traceback
            traceback.print_exc(file=f)
            f.write(f"\nException: {e}\n")
        return []
