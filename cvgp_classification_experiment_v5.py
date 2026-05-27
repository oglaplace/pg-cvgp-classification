#!/usr/bin/env python3
"""
cvgp_classification_experiment_v5.py
====================================
Single experiment runner that handles all v4 + v5 suites.

CLI usage:
    python cvgp_classification_experiment_v5.py \
        --suite main \
        --output-dir results/main_2026-05-07 \
        --device auto \
        [--smoke-test] \
        [--seeds 0 1 2] \
        [--datasets banana breast_cancer] \
        [--m-grid 50 100] \
        [--no-plots] \
        [--no-email]

Outputs (under output-dir):
    results.csv                   <- main per-cell metrics
    config.json                   <- resolved config record
    plots/<suite>_*.png           <- suite-specific plots
    curves/<cell_tag>.json        <- ELBO + val_auroc curves per cell
    logs/run.log                  <- timestamped progress log
    email_archive/*.txt           <- local copy of every notification sent

The runner is designed to be run by run_v6_suites.sh, one suite at a time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

from cvgp_classification_determinism import set_global_determinism
from cvgp_classification_config_v5 import (
    TrainConfigV4, SuiteConfigV4, ExperimentCell,
    build_suite_config_v5, expand_suite_to_cells,
    default_train_config, apply_cli_overrides,
    pretty_print_config, dump_resolved_config_json,
)
from cvgp_classification_data_v5 import load_classification_dataset_v5
from cvgp_classification_training_v5 import (
    ClassificationResultV5,
    train_model as train_model_v5,
)
from cvgp_classification_plots import make_plots
from cvgp_classification_notify import (
    EmailConfig, load_email_config, test_smtp_connection,
    notify_suite_success, notify_suite_failure,
)


# ============================================================================
# Result -> CSV row
# ============================================================================

# Curves and tensor outputs are stored separately; CSV stays scalar-only.
_CSV_COLS_KEEP = [
    "dataset", "model_variant", "M", "seed",
    "accuracy", "auroc", "ece", "ece_equal_freq", "nll", "brier",
    "val_best_auroc", "convergence_rate",
    "n_epochs_trained", "training_time", "epoch_time_mean",
    "n_params", "n_nan_batches",
    "success", "error_message", "suite_tag", "n_train_effective",
    "psi_M_init_used", "svgp_matched_init_used", "lengthscale_heuristic_used",
    "temperature_value", "nll_before_ts", "ece_before_ts", "beta_M_mode",
    "beta_M_mean_final", "beta_M_min_final", "beta_M_max_final",
    "beta_M_target_nm", "beta_init_mode_used", "freeze_beta_used",
]


def _result_to_row(r: ClassificationResultV5, cell: ExperimentCell, suite_tag: str) -> dict:
    d = asdict(r)
    # Strip non-scalar fields
    for k in ["elbo_curve", "val_auroc_curve", "epoch_times",
              "test_probs", "test_labels"]:
        d.pop(k, None)
    # Use the variant as the visible model name in CSV
    d["model_variant"] = cell.model_variant
    d.pop("model_name", None)
    d["suite_tag"] = suite_tag
    # Reorder/filter to expected schema
    return {k: d.get(k, None) for k in _CSV_COLS_KEEP}


def _save_curves(result: ClassificationResultV5, cell: ExperimentCell, out_dir: Path) -> None:
    tag = f"{cell.dataset}__{cell.model_variant}__M{cell.M}__seed{cell.seed}"
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
    payload = {
        "tag": tag,
        "elbo_curve": list(result.elbo_curve),
        "val_auroc_curve": list(result.val_auroc_curve),
        "epoch_times": list(result.epoch_times),
        "n_epochs_trained": result.n_epochs_trained,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{safe}.json", "w") as f:
        json.dump(payload, f)


# ============================================================================
# Single-cell runner
# ============================================================================

def _resolve_config(base: TrainConfigV4, overrides: dict) -> TrainConfigV4:
    import copy as _copy
    cfg = _copy.deepcopy(base)
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"Unknown TrainConfig field '{k}'")
        setattr(cfg, k, v)
    return cfg


def run_cell(
    cell: ExperimentCell,
    base_train_cfg: TrainConfigV4,
    device: torch.device,
    dtype: torch.dtype,
    smoke_test: bool,
    suite_tag: str,
    save_curves_dir: Path = None,
) -> dict:
    set_global_determinism(seed=cell.seed)
    cfg = _resolve_config(base_train_cfg, cell.config_overrides)
    cfg.smoke_test = smoke_test

    try:
        tr_x, tr_y, te_x, te_y, _ = load_classification_dataset_v5(
            cell.dataset, seed=cell.seed,
            device=device, dtype=dtype, smoke_test=smoke_test,
        )
        result = train_model_v5(
            model_name=cell.model_name,
            train_x=tr_x, train_y=tr_y, test_x=te_x, test_y=te_y,
            num_inducing=cell.M, config=cfg, seed=cell.seed,
            dataset_name=cell.dataset,
        )
        if save_curves_dir is not None and result.success:
            _save_curves(result, cell, save_curves_dir)
        return _result_to_row(result, cell, suite_tag)
    except Exception as e:
        # Build a failed-row stub so the CSV row exists
        return {
            "dataset": cell.dataset, "model_variant": cell.model_variant,
            "M": cell.M, "seed": cell.seed,
            "accuracy": float("nan"), "auroc": float("nan"),
            "ece": float("nan"), "ece_equal_freq": float("nan"),
            "nll": float("nan"), "brier": float("nan"),
            "val_best_auroc": float("nan"), "convergence_rate": float("nan"),
            "n_epochs_trained": 0, "training_time": 0.0, "epoch_time_mean": float("nan"),
            "n_params": 0, "n_nan_batches": 0,
            "success": False, "error_message": f"{type(e).__name__}: {e}\n{traceback.format_exc()[:1000]}",
            "suite_tag": suite_tag, "n_train_effective": 0,
            "psi_M_init_used": cell.config_overrides.get("psi_M_init", "labels"),
            "svgp_matched_init_used": cell.config_overrides.get("svgp_matched_init", False),
            "lengthscale_heuristic_used": cell.config_overrides.get("lengthscale_heuristic", "med_over_2"),
            "temperature_value": float("nan"),
            "nll_before_ts": float("nan"), "ece_before_ts": float("nan"),
            "beta_M_mode": "N_over_M",
        }


# ============================================================================
# Suite runner
# ============================================================================

def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def _setup_logger(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "logs" / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "a", buffering=1)
    def log(msg):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
    return log, log_path


def run_suite(
    suite_name: str, output_dir: Path, *,
    smoke_test: bool = False, device_str: str = "auto",
    cli_overrides: dict = None, generate_plots: bool = True,
    send_email: bool = True,
) -> int:
    """
    Run one suite end-to-end. Returns exit code (0 = success).
    """
    cli_overrides = cli_overrides or {}
    output_dir.mkdir(parents=True, exist_ok=True)
    log, log_path = _setup_logger(output_dir)

    log(f"Suite: {suite_name}")
    log(f"Output: {output_dir}")
    log(f"Device requested: {device_str}")
    log(f"Smoke test: {smoke_test}")

    suite_cfg = build_suite_config_v5(suite_name, smoke_test=smoke_test)
    train_cfg = default_train_config(smoke_test=smoke_test)

    # Apply CLI overrides
    suite_cfg, train_cfg = apply_cli_overrides(suite_cfg, train_cfg, **cli_overrides)
    pretty_print_config(suite_cfg, train_cfg)

    device = _resolve_device(device_str)
    # Always use float64. float32 on CUDA causes NotPSDError on small/synthetic
    # datasets due to ill-conditioned K_MM. The float32 speedup isn't worth
    # silent failures.
    dtype = torch.float64
    log(f"Resolved device={device}, dtype={dtype}")

    dump_resolved_config_json(
        output_dir / "config.json", suite_cfg, train_cfg,
        extra={"device": str(device), "dtype": str(dtype), "smoke_test": smoke_test},
    )

    # Email setup
    email_cfg = load_email_config() if send_email else EmailConfig.disabled()
    if email_cfg.enabled:
        ok, msg = test_smtp_connection(email_cfg)
        log(f"SMTP test: {'OK' if ok else 'FAIL'} ({msg})")
        if not ok:
            log("Email disabled for this run; will still archive notifications locally.")

    # Expand cells
    cells = expand_suite_to_cells(suite_cfg)
    log(f"Total cells: {len(cells)}")

    # Run loop
    rows: List[dict] = []
    t0 = time.time()
    for i, cell in enumerate(cells):
        cell_start = time.time()
        log(f"  [{i+1}/{len(cells)}] {cell.dataset} | {cell.model_variant} | M={cell.M} | seed={cell.seed}")
        try:
            row = run_cell(
                cell, train_cfg, device, dtype, smoke_test,
                suite_tag=suite_cfg.run_label,
                save_curves_dir=output_dir / "curves" if suite_cfg.save_curves else None,
            )
        except Exception as e:
            log(f"     UNHANDLED: {type(e).__name__}: {e}")
            row = {
                "dataset": cell.dataset, "model_variant": cell.model_variant,
                "M": cell.M, "seed": cell.seed,
                "success": False, "error_message": f"{type(e).__name__}: {e}",
                "suite_tag": suite_cfg.run_label,
            }
        elapsed = time.time() - cell_start
        status = "OK" if row.get("success") else "FAIL"
        log(f"     {status} in {elapsed:.1f}s | "
            f"AUROC={row.get('auroc', float('nan')):.3f} | ECE={row.get('ece', float('nan')):.3f}")
        rows.append(row)

        # Incrementally save CSV (so a crash mid-suite doesn't lose work)
        pd.DataFrame(rows).to_csv(output_dir / "results.csv", index=False)

    total = time.time() - t0
    log(f"Suite finished in {total/60:.1f} min")

    csv_path = output_dir / "results.csv"
    df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    # Plots
    plot_paths: List[Path] = []
    if generate_plots and suite_cfg.generate_plots:
        plot_dir = output_dir / "plots"
        df_for_plots = df.rename(columns={"model_variant": "model"})  # plotting uses 'model'
        plot_paths = make_plots(suite_name, df_for_plots, plot_dir)
        log(f"Generated {len(plot_paths)} plot(s)")

    # Quick summary
    n_total = len(df); n_ok = int(df["success"].sum()) if "success" in df else 0
    summary = (
        f"cells: {n_ok}/{n_total} succeeded\n"
        f"runtime: {total/60:.1f} min\n"
    )
    if "ece" in df:
        s = df.dropna(subset=["ece"])
        if not s.empty:
            summary += "\nMean ECE per (dataset, model_variant):\n"
            summary += s.groupby(["dataset", "model_variant"])["ece"].mean().round(4).to_string() + "\n"

    # Notify (always archive locally, even when email is disabled or fails)
    archive_dir = output_dir / "email_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    log(f"Archive dir: {archive_dir}")

    # Retest SMTP at suite end (5+ hour suites: startup test no longer reliable)
    if not email_cfg.enabled:
        log("Email was disabled at startup; reloading config and retesting now.")
        email_cfg = load_email_config()
    if email_cfg.enabled:
        ok, msg = test_smtp_connection(email_cfg)
        log(f"SMTP retest at end of suite: {'OK' if ok else 'FAIL'} ({msg})")
        if not ok:
            log("SMTP unavailable; will archive locally only.")
            email_cfg = EmailConfig.disabled()
    else:
        log("Email config could not be loaded; archiving locally only.")

    if n_ok == 0:
        log("No cells succeeded; sending failure notification.")
        sent_ok, sent_msg = notify_suite_failure(
            email_cfg, suite_name,
            error_message=f"All cells failed.\n\nSee {log_path}.",
            log_path=log_path, local_archive_dir=archive_dir,
        )
        log(f"Failure notification: sent={sent_ok} msg={sent_msg!r}")
        # Verify archive
        archives = list(archive_dir.glob("*.txt"))
        log(f"Local archive contains {len(archives)} file(s)")
        return 1

    sent_ok, sent_msg = notify_suite_success(
        email_cfg, suite_name=suite_name, csv_path=csv_path,
        plot_paths=plot_paths, summary=summary,
        local_archive_dir=archive_dir,
    )
    log(f"Notification: sent={sent_ok} msg={sent_msg!r}")
    # Verify the archive file exists regardless of send outcome
    archives = list(archive_dir.glob("*.txt"))
    log(f"Local archive contains {len(archives)} file(s)")

    return 0 if n_ok > 0 else 1


# ============================================================================
# CLI
# ============================================================================

def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="CVGP classification experiment runner v6")
    p.add_argument("--suite", required=True, help="Suite name (see config_v5)")
    p.add_argument("--output-dir", required=True, type=str)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--datasets", nargs="+", type=str, default=None)
    p.add_argument("--m-grid", nargs="+", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--freeze-beta", action="store_true",
                   help="Freeze beta_M at its init (Path A: fixed N/M). Default: learnable (Path B).")
    p.add_argument("--beta-init-mode", type=str, default=None, choices=["correct", "buggy"],
                   help="beta_M init scheme. 'correct' (default) => beta_init==N/M; "
                        "'buggy' reproduces pre-fix numbers.")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-email", action="store_true")
    p.add_argument("--run-label", type=str, default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    cli_overrides = {
        "datasets": args.datasets, "seeds": args.seeds,
        "m_grid": args.m_grid, "epochs": args.epochs,
        "no_plots": args.no_plots, "run_label": args.run_label,
        "freeze_beta": args.freeze_beta, "beta_init_mode": args.beta_init_mode,
    }
    cli_overrides = {k: v for k, v in cli_overrides.items() if v is not None and v is not False}
    return run_suite(
        suite_name=args.suite,
        output_dir=Path(args.output_dir),
        smoke_test=args.smoke_test,
        device_str=args.device,
        cli_overrides=cli_overrides,
        generate_plots=not args.no_plots,
        send_email=not args.no_email,
    )


if __name__ == "__main__":
    sys.exit(main())
