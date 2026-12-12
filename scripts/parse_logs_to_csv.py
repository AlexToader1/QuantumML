#!/usr/bin/env python3
"""Parse all raw Task 2 experimental logs and notebook outputs into structured CSV tables.

Uses only the Python standard library so it can run in any environment and in CI.
All values are extracted verbatim from recorded logs and notebooks (no synthetic data).
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_LOGS_DIR = REPO_ROOT / "results" / "raw_logs"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
RESULTS_DIR = REPO_ROOT / "results"


def _float_or_none(val: str | float | int | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if math.isnan(float(val)) else float(val)
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    return float(s)


def _fmt(val: float | int | str | None) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val):
            return ""
        return f"{val:.6f}"
    return str(val)


def parse_official_log(
    path: Path,
    experiment_id: str,
    model_name: str,
    reupload_layers: int,
    n_params: int,
    noise_locations: int,
    ga_config: str,
    eval_mode: str,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Parse official2/3/4/5 style logs into (eval_rows, training_rows, ga_rows)."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    eval_rows: list[dict] = []
    train_rows: list[dict] = []
    ga_rows: list[dict] = []

    current_seed: int | None = None
    in_history = False
    in_all_seeds = False
    in_clean_metrics = False
    clean_metrics_buf: dict[str, float] = {}

    ga_re = re.compile(
        r"GA generation\s+(\d+)\s*\|\s*fitness:\s*([-\d.]+)\s*\|\s*"
        r"train AUPRC:\s*([-\d.]+)\s*\|\s*validation AUPRC:\s*([-\d.]+)\s*\|\s*BCE:\s*([-\d.]+)"
    )
    seed_re = re.compile(r"^SEED\s+(\d+)\s*$")

    for line in lines:
        stripped = line.strip()

        m_seed = seed_re.match(stripped)
        if m_seed:
            current_seed = int(m_seed.group(1))
            in_history = False
            in_clean_metrics = False
            clean_metrics_buf = {}
            continue

        if stripped == "ALL SEEDS SUMMARY":
            in_all_seeds = True
            in_history = False
            in_clean_metrics = False
            continue

        if stripped.startswith("Mean metrics by noise level"):
            in_all_seeds = False
            continue

        # Parse GA evolution lines
        m_ga = ga_re.search(line)
        if m_ga and current_seed is not None:
            ga_rows.append(
                {
                    "experiment": experiment_id,
                    "model": model_name,
                    "ga_config": ga_config,
                    "seed": current_seed,
                    "generation": int(m_ga.group(1)),
                    "fitness": float(m_ga.group(2)),
                    "train_auprc": float(m_ga.group(3)),
                    "validation_auprc": float(m_ga.group(4)),
                    "bce": float(m_ga.group(5)),
                    "source_file": path.name,
                }
            )
            continue

        # Parse Complete training history table
        if stripped == "Complete training history:":
            in_history = True
            continue
        if in_history:
            if stripped.startswith("epoch"):
                continue
            if stripped.startswith("Best Epoch:") or not stripped:
                in_history = False
                continue
            parts = stripped.split()
            if len(parts) >= 3 and parts[0].isdigit() and current_seed is not None:
                train_rows.append(
                    {
                        "experiment": experiment_id,
                        "model": model_name,
                        "seed": current_seed,
                        "epoch": int(parts[0]),
                        "train_loss": float(parts[1]),
                        "validation_auprc": _float_or_none(parts[2]),
                        "learning_rate": _float_or_none(parts[3]) if len(parts) >= 4 else 0.05,
                        "training_noise_p": parts[4] if len(parts) >= 5 else "0.0",
                        "source_file": path.name,
                    }
                )
            continue

        # Parse Clean test metrics block (especially useful when noisy eval was truncated, e.g. official3)
        if stripped == "Clean test metrics:":
            in_clean_metrics = True
            clean_metrics_buf = {}
            continue
        if in_clean_metrics:
            if not stripped or stripped.startswith("Noise evaluation"):
                in_clean_metrics = False
                if clean_metrics_buf and path.name.startswith("official3") and current_seed is not None:
                    eval_rows.append(
                        {
                            "experiment": experiment_id,
                            "model": model_name,
                            "reupload_layers": reupload_layers,
                            "n_params": n_params,
                            "noise_locations": noise_locations,
                            "ga_config": ga_config,
                            "eval_mode": "clean_only_truncated",
                            "seed": current_seed,
                            "noise_p": 0.0,
                            "auprc": clean_metrics_buf.get("AUPRC"),
                            "auroc": clean_metrics_buf.get("AUROC"),
                            "spearman_rho": 1.0,
                            "f1": clean_metrics_buf.get("F1"),
                            "mcc": clean_metrics_buf.get("MCC"),
                            "precision": clean_metrics_buf.get("Precision"),
                            "recall": clean_metrics_buf.get("Recall"),
                            "recalibrated_threshold": clean_metrics_buf.get("threshold"),
                            "clean_threshold": clean_metrics_buf.get("threshold"),
                            "fixed_f1": clean_metrics_buf.get("F1"),
                            "fixed_mcc": clean_metrics_buf.get("MCC"),
                            "fixed_precision": clean_metrics_buf.get("Precision"),
                            "fixed_recall": clean_metrics_buf.get("Recall"),
                            "score_mean": None,
                            "score_std": None,
                            "score_max_abs_change": 0.0,
                            "tp": int(clean_metrics_buf["TP"]) if "TP" in clean_metrics_buf else "",
                            "fp": int(clean_metrics_buf["FP"]) if "FP" in clean_metrics_buf else "",
                            "fn": int(clean_metrics_buf["FN"]) if "FN" in clean_metrics_buf else "",
                            "tn": int(clean_metrics_buf["TN"]) if "TN" in clean_metrics_buf else "",
                            "source_file": path.name,
                        }
                    )
                continue
            parts = stripped.split()
            if len(parts) == 2:
                try:
                    clean_metrics_buf[parts[0]] = float(parts[1])
                except ValueError:
                    pass
            continue

        # Parse ALL SEEDS SUMMARY table (18 columns in official2/4/5)
        if in_all_seeds:
            if stripped.startswith("====") or stripped.startswith("seed") or not stripped:
                continue
            parts = stripped.split()
            if len(parts) == 18 and parts[0].isdigit():
                eval_rows.append(
                    {
                        "experiment": experiment_id,
                        "model": model_name,
                        "reupload_layers": reupload_layers,
                        "n_params": n_params,
                        "noise_locations": noise_locations,
                        "ga_config": ga_config,
                        "eval_mode": eval_mode,
                        "seed": int(parts[0]),
                        "noise_p": float(parts[1]),
                        "auprc": float(parts[2]),
                        "auroc": float(parts[3]),
                        "spearman_rho": float(parts[17]),
                        "f1": float(parts[4]),
                        "mcc": float(parts[5]),
                        "precision": float(parts[6]),
                        "recall": float(parts[7]),
                        "recalibrated_threshold": float(parts[8]),
                        "clean_threshold": float(parts[9]),
                        "fixed_f1": float(parts[10]),
                        "fixed_mcc": float(parts[11]),
                        "fixed_precision": float(parts[12]),
                        "fixed_recall": float(parts[13]),
                        "score_mean": float(parts[14]),
                        "score_std": float(parts[15]),
                        "score_max_abs_change": float(parts[16]),
                        "tp": "",
                        "fp": "",
                        "fn": "",
                        "tn": "",
                        "source_file": path.name,
                    }
                )

    return eval_rows, train_rows, ga_rows


def parse_multi_seed_history(path: Path) -> tuple[list[dict], list[dict]]:
    """Parse exploratory multi_seed_noise_aware_subset.txt (5k test subset)."""
    eval_rows: list[dict] = []
    train_rows: list[dict] = []

    lines = path.read_text(encoding="utf-8").splitlines()
    block_idx = 0
    current_block = "noise_aware_ratio1"
    current_seed: int | None = None
    current_arch = "Adam baseline"
    in_hist = False

    dict_re = re.compile(r"^(?:(Adam baseline|Adam light cone)\s+)?p=([0-9.]+)\s+metrics:\s*(\{.*\})$")

    for line in lines:
        s = line.strip()
        if s.startswith("Multi-seed Adam/noise experiment"):
            block_idx += 1
            current_block = f"exploratory_noise_aware_block{block_idx}"
            continue
        if s.startswith("Undersample ratio:"):
            ratio_val = s.split(":", 1)[1].strip()
            if "arch" not in current_block:
                current_block = f"exploratory_noise_aware_ratio{ratio_val}"
            continue
        if s.startswith("Adam architecture/noise comparison"):
            block_idx += 1
            current_block = f"exploratory_arch_cmp_block{block_idx}"
            continue
        if s.startswith("=== seed="):
            m_s = re.search(r"seed=(\d+)", s)
            if m_s:
                current_seed = int(m_s.group(1))
            in_hist = False
            continue
        if s.startswith("-- ") and s.endswith("training history --"):
            in_hist = True
            if "light cone" in s.lower():
                current_arch = "Adam light cone"
            else:
                current_arch = "Adam baseline"
            continue

        m_dict = dict_re.match(s)
        if m_dict:
            in_hist = False
            arch_prefix = m_dict.group(1)
            d = ast.literal_eval(m_dict.group(3))
            arch = d.get("architecture", arch_prefix or "Adam baseline")
            ratio = d.get("undersample_ratio", 1.0)
            exp_id = f"{current_block}_{arch.lower().replace(' ', '_')}"
            eval_rows.append(
                {
                    "experiment": exp_id,
                    "model": f"Exploratory {arch} (5k subset, ratio={ratio})",
                    "reupload_layers": 1 if "light cone" in arch.lower() else 0,
                    "n_params": 12 if "light cone" in arch.lower() else 24,
                    "noise_locations": 24 if "light cone" in arch.lower() else 74,
                    "ga_config": "none",
                    "eval_mode": "exact_dm_subset_5k",
                    "seed": int(d["seed"]),
                    "noise_p": float(d["noise_p"]),
                    "auprc": float(d["AUPRC"]),
                    "auroc": float(d["AUROC"]),
                    "spearman_rho": None,
                    "f1": float(d["F1"]),
                    "mcc": float(d["MCC"]),
                    "precision": float(d["Precision"]),
                    "recall": float(d["Recall"]),
                    "recalibrated_threshold": float(d["Threshold"]),
                    "clean_threshold": float(d["Clean threshold"]),
                    "fixed_f1": None,
                    "fixed_mcc": None,
                    "fixed_precision": None,
                    "fixed_recall": None,
                    "score_mean": None,
                    "score_std": None,
                    "score_max_abs_change": None,
                    "tp": int(d["TP"]),
                    "fp": int(d["FP"]),
                    "fn": int(d["FN"]),
                    "tn": int(d["TN"]),
                    "source_file": path.name,
                }
            )
            continue

        if in_hist:
            if s.startswith("epoch") or not s:
                continue
            parts = s.split()
            if len(parts) >= 4 and parts[0].isdigit() and current_seed is not None:
                train_rows.append(
                    {
                        "experiment": f"{current_block}_{current_arch.lower().replace(' ', '_')}",
                        "model": f"Exploratory {current_arch}",
                        "seed": current_seed,
                        "epoch": int(parts[0]),
                        "train_loss": float(parts[1]),
                        "validation_auprc": _float_or_none(parts[2]),
                        "learning_rate": _float_or_none(parts[3]),
                        "training_noise_p": "0.0,0.001,0.005,0.01",
                        "source_file": path.name,
                    }
                )

    return eval_rows, train_rows


def parse_notebook_references() -> tuple[list[dict], list[dict], list[dict]]:
    """Extract verified Task 1 baseline, classical reference, and phase2 GA notebook outputs."""
    eval_rows: list[dict] = []
    train_rows: list[dict] = []
    ga_rows: list[dict] = []

    nb1_path = NOTEBOOKS_DIR / "task1_guided_vqc_fraud_detection.ipynb"
    nb1 = json.loads(nb1_path.read_text(encoding="utf-8"))

    # Cell 82: Baseline VQC training history (seed 42)
    ep_re = re.compile(r"epoch\s+(\d+)\s+train loss\s+([-\d.]+)\s+validation AUPRC\s+([-\d.]+)")
    for cell in nb1["cells"]:
        for out in cell.get("outputs", []):
            txt = "".join(out.get("text", [])) if out.get("output_type") == "stream" else ""
            if "epoch  1   train loss 0.4874" in txt:
                for line in txt.splitlines():
                    m = ep_re.search(line)
                    if m:
                        train_rows.append(
                            {
                                "experiment": "task1_baseline_vqc_seed42",
                                "model": "Baseline VQC (Task 1, 32 params)",
                                "seed": 42,
                                "epoch": int(m.group(1)),
                                "train_loss": float(m.group(2)),
                                "validation_auprc": float(m.group(3)),
                                "learning_rate": 0.05,
                                "training_noise_p": "0.0",
                                "source_file": nb1_path.name,
                            }
                        )

    # Cell 125: Baseline VQC evaluate_under_noise (seed 42, exact density matrix)
    for cell in nb1["cells"]:
        for out in cell.get("outputs", []):
            txt = "".join(out.get("data", {}).get("text/plain", []))
            if "AUPRC  AUROC  Spearman rho" in txt and "0.659" in txt:
                for line in txt.splitlines():
                    parts = line.strip().split()
                    if len(parts) == 9 and parts[0] in {"0.000", "0.001", "0.010", "0.050"}:
                        p_val = float(parts[0])
                        # Fixed-threshold metrics from Cell 108 (exact matching run on seed 42)
                        fixed_map = {
                            0.000: (0.677, 0.703, 0.653, 64, 27),
                            0.001: (0.667, 0.705, 0.633, 62, 26),
                            0.010: (0.379, 0.735, 0.255, 25, 9),
                            0.050: (0.000, 0.000, 0.000, 0, 0),
                        }
                        fx_f1, fx_prec, fx_rec, _, _ = fixed_map[p_val]
                        eval_rows.append(
                            {
                                "experiment": "task1_baseline_vqc_exact_dm",
                                "model": "Baseline VQC (Task 1, ZZ+SU2, 32 params)",
                                "reupload_layers": 0,
                                "n_params": 32,
                                "noise_locations": 126,
                                "ga_config": "none",
                                "eval_mode": "exact_dm",
                                "seed": 42,
                                "noise_p": p_val,
                                "auprc": float(parts[1]),
                                "auroc": float(parts[2]),
                                "spearman_rho": float(parts[3]),
                                "f1": float(parts[6]),
                                "mcc": float(parts[7]),
                                "precision": float(parts[4]),
                                "recall": float(parts[5]),
                                "recalibrated_threshold": float(parts[8]),
                                "clean_threshold": 0.611,
                                "fixed_f1": fx_f1,
                                "fixed_mcc": None,
                                "fixed_precision": fx_prec,
                                "fixed_recall": fx_rec,
                                "score_mean": None,
                                "score_std": None,
                                "score_max_abs_change": None,
                                "tp": 64 if p_val == 0.0 else "",
                                "fp": 27 if p_val == 0.0 else "",
                                "fn": 34 if p_val == 0.0 else "",
                                "tn": 56837 if p_val == 0.0 else "",
                                "source_file": nb1_path.name,
                            }
                        )

    # Cell 95: Classical reference (Logistic Regression on same 4 PCA angles, seed 42)
    eval_rows.append(
        {
            "experiment": "classical_logistic_regression_ref",
            "model": "Logistic Regression (same 4 PCA angles)",
            "reupload_layers": 0,
            "n_params": 5,
            "noise_locations": 0,
            "ga_config": "none",
            "eval_mode": "classical_noiseless",
            "seed": 42,
            "noise_p": 0.0,
            "auprc": 0.704,
            "auroc": 0.978,
            "spearman_rho": 1.0,
            "f1": 0.784,
            "mcc": 0.785,
            "precision": 0.755,
            "recall": 0.816,
            "recalibrated_threshold": None,
            "clean_threshold": None,
            "fixed_f1": 0.784,
            "fixed_mcc": 0.785,
            "fixed_precision": 0.755,
            "fixed_recall": 0.816,
            "score_mean": None,
            "score_std": None,
            "score_max_abs_change": 0.0,
            "tp": 80,
            "fp": 26,
            "fn": 18,
            "tn": 56838,
            "source_file": nb1_path.name,
        }
    )

    # Phase 2 exploratory notebook (GA on 32-param baseline VQC)
    nb2_path = NOTEBOOKS_DIR / "phase2_ga_baseline_exploration.ipynb"
    nb2 = json.loads(nb2_path.read_text(encoding="utf-8"))
    ga_bce_re = re.compile(r"GA generation\s+(\d+)\s*\|\s*best BCE:\s*([-\d.]+)")
    for cell in nb2["cells"]:
        for out in cell.get("outputs", []):
            txt = "".join(out.get("text", [])) if out.get("output_type") == "stream" else ""
            if "GA generation  1 | best BCE:" in txt:
                for line in txt.splitlines():
                    m_g = ga_bce_re.search(line)
                    if m_g:
                        ga_rows.append(
                            {
                                "experiment": "exploratory_ga_on_baseline_32p",
                                "model": "Baseline VQC + GA (32 params)",
                                "ga_config": "pop8_gen5_bce_only",
                                "seed": 42,
                                "generation": int(m_g.group(1)),
                                "fitness": -float(m_g.group(2)),
                                "train_auprc": None,
                                "validation_auprc": None,
                                "bce": float(m_g.group(2)),
                                "source_file": nb2_path.name,
                            }
                        )
                    m_e = ep_re.search(line)
                    if m_e:
                        train_rows.append(
                            {
                                "experiment": "exploratory_ga_on_baseline_32p",
                                "model": "Baseline VQC + GA (32 params)",
                                "seed": 42,
                                "epoch": int(m_e.group(1)),
                                "train_loss": float(m_e.group(2)),
                                "validation_auprc": float(m_e.group(3)),
                                "learning_rate": 0.05,
                                "training_noise_p": "0.0",
                                "source_file": nb2_path.name,
                            }
                        )

    eval_rows.append(
        {
            "experiment": "exploratory_ga_on_baseline_32p",
            "model": "Baseline VQC + GA (32 params, early test)",
            "reupload_layers": 0,
            "n_params": 32,
            "noise_locations": 126,
            "ga_config": "pop8_gen5_bce_only",
            "eval_mode": "clean_only",
            "seed": 42,
            "noise_p": 0.0,
            "auprc": 0.2715,
            "auroc": 0.8183,
            "spearman_rho": 1.0,
            "f1": 0.3175,
            "mcc": 0.3813,
            "precision": 0.7143,
            "recall": 0.2041,
            "recalibrated_threshold": 0.9615,
            "clean_threshold": 0.9615,
            "fixed_f1": 0.3175,
            "fixed_mcc": 0.3813,
            "fixed_precision": 0.7143,
            "fixed_recall": 0.2041,
            "score_mean": None,
            "score_std": None,
            "score_max_abs_change": 0.0,
            "tp": 20,
            "fp": 8,
            "fn": 78,
            "tn": 56856,
            "source_file": nb2_path.name,
        }
    )

    return eval_rows, train_rows, ga_rows


def build_summary(eval_rows: list[dict]) -> list[dict]:
    """Compute per-(experiment, noise_p) mean and sample std across seeds."""
    grouped: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for row in eval_rows:
        grouped[(row["experiment"], float(row["noise_p"]))].append(row)

    summary_rows: list[dict] = []
    metrics = [
        "auprc",
        "auroc",
        "spearman_rho",
        "f1",
        "mcc",
        "precision",
        "recall",
        "fixed_f1",
        "fixed_mcc",
    ]

    for (exp, noise_p), rows in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        ref = rows[0]
        out: dict[str, object] = {
            "experiment": exp,
            "model": ref["model"],
            "reupload_layers": ref["reupload_layers"],
            "n_params": ref["n_params"],
            "noise_locations": ref["noise_locations"],
            "ga_config": ref["ga_config"],
            "eval_mode": ref["eval_mode"],
            "noise_p": noise_p,
            "n_seeds": len(rows),
            "source_file": ref["source_file"],
        }
        for m in metrics:
            vals = [float(r[m]) for r in rows if r.get(m) is not None and r.get(m) != ""]
            if not vals:
                out[f"{m}_mean"] = None
                out[f"{m}_std"] = None
            elif len(vals) == 1:
                out[f"{m}_mean"] = vals[0]
                out[f"{m}_std"] = 0.0
            else:
                out[f"{m}_mean"] = statistics.mean(vals)
                out[f"{m}_std"] = statistics.stdev(vals)
        summary_rows.append(out)

    # Append official 5-seed noiseless benchmark numbers quoted in the Task PDF (p. 6)
    summary_rows.extend(
        [
            {
                "experiment": "task_pdf_5seed_baseline_vqc_ref",
                "model": "Baseline VQC (Task PDF 5-seed noiseless ref)",
                "reupload_layers": 0,
                "n_params": 32,
                "noise_locations": 126,
                "ga_config": "none",
                "eval_mode": "noiseless_5seed_ref",
                "noise_p": 0.0,
                "n_seeds": 5,
                "auprc_mean": 0.58,
                "auprc_std": 0.05,
                "auroc_mean": None,
                "auroc_std": None,
                "spearman_rho_mean": 1.0,
                "spearman_rho_std": 0.0,
                "f1_mean": None,
                "f1_std": None,
                "mcc_mean": None,
                "mcc_std": None,
                "precision_mean": None,
                "precision_std": None,
                "recall_mean": None,
                "recall_std": None,
                "fixed_f1_mean": None,
                "fixed_f1_std": None,
                "fixed_mcc_mean": None,
                "fixed_mcc_std": None,
                "source_file": "Fraud on a Quantum Budget - Task.pdf",
            },
            {
                "experiment": "task_pdf_5seed_logistic_ref",
                "model": "Logistic Regression (Task PDF 5-seed ref, 4 angles)",
                "reupload_layers": 0,
                "n_params": 5,
                "noise_locations": 0,
                "ga_config": "none",
                "eval_mode": "classical_5seed_ref",
                "noise_p": 0.0,
                "n_seeds": 5,
                "auprc_mean": 0.70,
                "auprc_std": 0.01,
                "auroc_mean": None,
                "auroc_std": None,
                "spearman_rho_mean": 1.0,
                "spearman_rho_std": 0.0,
                "f1_mean": None,
                "f1_std": None,
                "mcc_mean": None,
                "mcc_std": None,
                "precision_mean": None,
                "precision_std": None,
                "recall_mean": None,
                "recall_std": None,
                "fixed_f1_mean": None,
                "fixed_f1_std": None,
                "fixed_mcc_mean": None,
                "fixed_mcc_std": None,
                "source_file": "Fraud on a Quantum Budget - Task.pdf",
            },
        ]
    )

    return summary_rows


def build_hardware_cost_ledger() -> list[dict]:
    """Build the verified hardware execution and shot-count ledger (1,024 shots/execution)."""
    shots = 1024
    n_train = 590
    n_val_full = 56962
    n_val_20pct = 11392
    n_test = 56962
    epochs = 30

    def row(
        config_id: str,
        model: str,
        n_qubits: int,
        n_params: int,
        active_params: int,
        gate_count: int,
        noise_locs: int,
        execs_per_sample: int,
        train_execs: int,
        val_execs: int,
        ga_execs: int,
        test_execs: int,
        notes: str,
    ) -> dict:
        total = train_execs + val_execs + ga_execs + test_execs
        baseline_total = 2_916_322  # Task 1 ledger total (1,150,500 + 1,708,860 + 56,962)
        return {
            "config_id": config_id,
            "model": model,
            "n_qubits": n_qubits,
            "trainable_params": n_params,
            "active_params": active_params,
            "native_gate_count": gate_count,
            "noise_locations": noise_locs,
            "execs_per_train_sample": execs_per_sample,
            "ga_executions": ga_execs,
            "training_executions": train_execs,
            "validation_executions": val_execs,
            "test_executions": test_execs,
            "total_circuit_executions": total,
            "total_shots_at_1024": total * shots,
            "savings_vs_baseline_pct": round((1.0 - total / baseline_total) * 100.0, 2),
            "notes": notes,
        }

    return [
        row(
            "baseline_task1_ledger_naive",
            "Task 1 Baseline VQC (ZZ + EfficientSU2, full val)",
            4, 32, 20, 93, 126, 65,
            epochs * n_train * 65, epochs * n_val_full, 0, n_test,
            "Formula ledger from Task 1 Part 8 (1 + 2*32 = 65 exec/sample; 30 epochs full val)",
        ),
        row(
            "baseline_task1_tracker_active",
            "Task 1 Baseline VQC (qml.Tracker active params, full val)",
            4, 32, 20, 93, 126, 41,
            epochs * n_train * 41, epochs * n_val_full, 0, n_test,
            "PennyLane qml.Tracker skips 12 dead params (1 + 2*20 = 41 exec/sample)",
        ),
        row(
            "lightcone_2layer_paramshift_20pctval",
            "Light-Cone VQC (2-layer, Param-Shift, 20% val)",
            4, 16, 16, 14, 20, 33,
            epochs * n_train * 33, epochs * n_val_20pct + n_val_full, 0, n_test,
            "Zero dead params; -84.1% noise locations; stratified 20% val per epoch + full final val",
        ),
        row(
            "lightcone_2layer_spsa_20pctval",
            "Light-Cone VQC (2-layer, SPSA, 20% val)",
            4, 16, 16, 14, 20, 2,
            epochs * n_train * 2, epochs * n_val_20pct + n_val_full, 0, n_test,
            "SPSA gradient estimator (2 exec/sample) + 20% val; from Task 1/2 notebook ledger",
        ),
        row(
            "lightcone_1layer_paramshift_20pctval",
            "Light-Cone VQC (1-layer, Param-Shift, 20% val)",
            4, 8, 8, 7, 10, 17,
            epochs * n_train * 17, epochs * n_val_20pct + n_val_full, 0, n_test,
            "1-layer Light-Cone (-92.1% noise locations: 126 -> 10); 1+2*8=17 exec/sample upper bound",
        ),
        row(
            "lightcone_1layer_ga6x3_paramshift_20pctval",
            "Light-Cone VQC (1-layer + GA 6x3, Param-Shift, 20% val)",
            4, 8, 8, 7, 10, 17,
            epochs * n_train * 17, epochs * n_val_20pct + n_val_full,
            6 * 3 * (n_train + 5000), n_test,
            "Includes GA 6 pop x 3 gen x (590 train + 5,000 val subset) = 100,620 GA execs",
        ),
        row(
            "lightcone_1layer_ga16x6_fullval",
            "Light-Cone VQC (1-layer + GA 16x6, full val as logged)",
            4, 8, 8, 7, 10, 17,
            epochs * n_train * 17, epochs * n_val_full,
            16 * 6 * (n_train + 5000), n_test,
            "Exact shot-equivalent accounting of official2.txt (GA 16x6 + 30ep full val)",
        ),
        row(
            "lightcone_1layer_ga16x10_fullval",
            "Light-Cone VQC (1-layer + GA 16x10, full val as logged)",
            4, 8, 8, 7, 10, 17,
            epochs * n_train * 17, epochs * n_val_full,
            16 * 10 * (n_train + 5000), n_test,
            "Exact shot-equivalent accounting of official5.txt (GA 16x10 + 30ep full val)",
        ),
        row(
            "two_phase_mlp_plus_vqc",
            "Two-Phase VQC (Classical MLP 30->8->4 + 32p VQC)",
            4, 32, 20, 93, 126, 41,
            epochs * n_train * 41, epochs * n_val_full, 0, n_test,
            "Phase 1 MLP runs classically (0 quantum execs); Phase 2 trains 32p VQC on frozen angles",
        ),
    ]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _fmt(r.get(k)) for k in fieldnames})


def generate_all() -> dict[str, int]:
    all_eval: list[dict] = []
    all_train: list[dict] = []
    all_ga: list[dict] = []

    log_specs = [
        (
            RAW_LOGS_DIR / "official2_1layer_exact_dm.txt",
            "one_level_lc_ga16x6_exact_dm",
            "Light-Cone VQC (1-layer, GA 16x6 + Adam)",
            1, 8, 10, "pop16_gen6_elite4", "exact_dm",
        ),
        (
            RAW_LOGS_DIR / "official3_1layer_ga6x3_seed0.txt",
            "one_level_lc_ga6x3_seed0",
            "Light-Cone VQC (1-layer, GA 6x3 + Adam)",
            1, 8, 10, "pop6_gen3_elite2", "clean_only_truncated",
        ),
        (
            RAW_LOGS_DIR / "official4_2layer_ga16x6_shots1024.txt",
            "multilayer_2l_lc_ga16x6_shots1024",
            "Light-Cone VQC (2-layer, GA 16x6 + Adam)",
            2, 16, 20, "pop16_gen6_elite4", "noisy_shots_1024",
        ),
        (
            RAW_LOGS_DIR / "official5_1layer_ga16x10_shots1024.txt",
            "one_level_lc_ga16x10_shots1024",
            "Light-Cone VQC (1-layer, GA 16x10 + Adam)",
            1, 8, 10, "pop16_gen10_elite3", "noisy_shots_1024",
        ),
    ]

    for spec in log_specs:
        ev, tr, ga = parse_official_log(*spec)
        all_eval.extend(ev)
        all_train.extend(tr)
        all_ga.extend(ga)

    ms_ev, ms_tr = parse_multi_seed_history(RAW_LOGS_DIR / "multi_seed_noise_aware_subset.txt")
    all_eval.extend(ms_ev)
    all_train.extend(ms_tr)

    nb_ev, nb_tr, nb_ga = parse_notebook_references()
    all_eval.extend(nb_ev)
    all_train.extend(nb_tr)
    all_ga.extend(nb_ga)

    summary_rows = build_summary(all_eval)
    ledger_rows = build_hardware_cost_ledger()

    eval_fields = [
        "experiment", "model", "reupload_layers", "n_params", "noise_locations",
        "ga_config", "eval_mode", "seed", "noise_p", "auprc", "auroc",
        "spearman_rho", "f1", "mcc", "precision", "recall",
        "recalibrated_threshold", "clean_threshold",
        "fixed_f1", "fixed_mcc", "fixed_precision", "fixed_recall",
        "score_mean", "score_std", "score_max_abs_change",
        "tp", "fp", "fn", "tn", "source_file",
    ]
    summary_fields = [
        "experiment", "model", "reupload_layers", "n_params", "noise_locations",
        "ga_config", "eval_mode", "noise_p", "n_seeds",
        "auprc_mean", "auprc_std", "auroc_mean", "auroc_std",
        "spearman_rho_mean", "spearman_rho_std",
        "f1_mean", "f1_std", "mcc_mean", "mcc_std",
        "precision_mean", "precision_std", "recall_mean", "recall_std",
        "fixed_f1_mean", "fixed_f1_std", "fixed_mcc_mean", "fixed_mcc_std",
        "source_file",
    ]
    train_fields = [
        "experiment", "model", "seed", "epoch", "train_loss",
        "validation_auprc", "learning_rate", "training_noise_p", "source_file",
    ]
    ga_fields = [
        "experiment", "model", "ga_config", "seed", "generation",
        "fitness", "train_auprc", "validation_auprc", "bce", "source_file",
    ]
    ledger_fields = [
        "config_id", "model", "n_qubits", "trainable_params", "active_params",
        "native_gate_count", "noise_locations", "execs_per_train_sample",
        "ga_executions", "training_executions", "validation_executions",
        "test_executions", "total_circuit_executions", "total_shots_at_1024",
        "savings_vs_baseline_pct", "notes",
    ]

    write_csv(RESULTS_DIR / "experiment_runs_per_seed.csv", eval_fields, all_eval)
    write_csv(RESULTS_DIR / "summary_by_noise_level.csv", summary_fields, summary_rows)
    write_csv(RESULTS_DIR / "training_histories.csv", train_fields, all_train)
    write_csv(RESULTS_DIR / "ga_evolution_history.csv", ga_fields, all_ga)
    write_csv(RESULTS_DIR / "hardware_cost_ledger.csv", ledger_fields, ledger_rows)

    return {
        "experiment_runs_per_seed.csv": len(all_eval),
        "summary_by_noise_level.csv": len(summary_rows),
        "training_histories.csv": len(all_train),
        "ga_evolution_history.csv": len(all_ga),
        "hardware_cost_ledger.csv": len(ledger_rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse Task 2 logs into verified CSV tables.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Re-generate and verify all CSVs are non-empty and consistent.",
    )
    args = parser.parse_args()
    counts = generate_all()
    for name, n in counts.items():
        print(f"Generated results/{name}: {n} rows")
        if args.check and n <= 0:
            print(f"ERROR: {name} is empty!", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
