"""Verify integrity of all extracted results CSVs, split indices, and presentation artifacts.

These tests use only the standard library (plus numpy when available) so they always run fast.
"""

from __future__ import annotations

import csv
import math
import statistics
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
PRES_DIR = REPO_ROOT / "presentation"
DATA_DIR = REPO_ROOT / "data"


def _read_csv(path: Path) -> list[dict[str, str]]:
    assert path.exists(), f"Missing expected CSV: {path}"
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0, f"CSV is empty: {path}"
    return rows


def test_all_expected_csv_tables_exist_and_non_empty() -> None:
    expected = {
        "experiment_runs_per_seed.csv": 150,
        "summary_by_noise_level.csv": 30,
        "training_histories.csv": 500,
        "ga_evolution_history.csv": 80,
        "hardware_cost_ledger.csv": 8,
    }
    for filename, min_rows in expected.items():
        rows = _read_csv(RESULTS_DIR / filename)
        assert len(rows) >= min_rows, f"{filename} has only {len(rows)} rows (expected >= {min_rows})"


def test_summary_csv_matches_per_seed_runs() -> None:
    runs = _read_csv(RESULTS_DIR / "experiment_runs_per_seed.csv")
    summary = _read_csv(RESULTS_DIR / "summary_by_noise_level.csv")

    grouped: dict[tuple[str, float], list[float]] = defaultdict(list)
    for r in runs:
        grouped[(r["experiment"], round(float(r["noise_p"]), 6))].append(float(r["auprc"]))

    checked = 0
    for s in summary:
        key = (s["experiment"], round(float(s["noise_p"]), 6))
        if key not in grouped:
            # Reference rows from Task PDF have no per-seed raw rows
            assert s["source_file"] == "Fraud on a Quantum Budget - Task.pdf"
            continue
        vals = grouped[key]
        assert int(s["n_seeds"]) == len(vals)
        expected_mean = statistics.mean(vals)
        assert math.isclose(float(s["auprc_mean"]), expected_mean, abs_tol=1e-4)
        if len(vals) > 1:
            expected_std = statistics.stdev(vals)
            assert math.isclose(float(s["auprc_std"]), expected_std, abs_tol=1e-4)
        checked += 1

    assert checked >= 40


def test_headline_lightcone_metrics_beat_baseline_at_p_005() -> None:
    summary = _read_csv(RESULTS_DIR / "summary_by_noise_level.csv")
    by_key = {(r["experiment"], round(float(r["noise_p"]), 4)): r for r in summary}

    base_005 = float(by_key[("task1_baseline_vqc_exact_dm", 0.05)]["auprc_mean"])
    lc1_dm_005 = float(by_key[("one_level_lc_ga16x6_exact_dm", 0.05)]["auprc_mean"])
    lc2_shots_005 = float(by_key[("multilayer_2l_lc_ga16x6_shots1024", 0.05)]["auprc_mean"])
    lc1_shots_005 = float(by_key[("one_level_lc_ga16x10_shots1024", 0.05)]["auprc_mean"])

    assert lc1_dm_005 > base_005 + 0.10
    assert lc2_shots_005 > base_005 + 0.10
    assert lc1_shots_005 > base_005 + 0.10

    # At severe noise p=0.10 under 1,024 shots, 1-layer (10 noise locs) outperforms 2-layer (20 noise locs)
    lc1_shots_010 = float(by_key[("one_level_lc_ga16x10_shots1024", 0.10)]["auprc_mean"])
    lc2_shots_010 = float(by_key[("multilayer_2l_lc_ga16x6_shots1024", 0.10)]["auprc_mean"])
    assert lc1_shots_010 > lc2_shots_010 + 0.20


def test_hardware_cost_ledger_arithmetic() -> None:
    ledger = _read_csv(RESULTS_DIR / "hardware_cost_ledger.csv")
    by_id = {r["config_id"]: r for r in ledger}

    baseline_total = int(float(by_id["baseline_task1_ledger_naive"]["total_circuit_executions"]))
    assert baseline_total == 2_916_322

    for r in ledger:
        total = (
            int(float(r["ga_executions"]))
            + int(float(r["training_executions"]))
            + int(float(r["validation_executions"]))
            + int(float(r["test_executions"]))
        )
        assert total == int(float(r["total_circuit_executions"]))
        assert total * 1024 == int(float(r["total_shots_at_1024"]))
        expected_sav = round((1.0 - total / baseline_total) * 100.0, 2)
        assert math.isclose(float(r["savings_vs_baseline_pct"]), expected_sav, abs_tol=0.02)

    assert int(by_id["lightcone_1layer_paramshift_20pctval"]["noise_locations"]) == 10
    assert int(by_id["lightcone_2layer_paramshift_20pctval"]["noise_locations"]) == 20
    assert int(by_id["baseline_task1_ledger_naive"]["noise_locations"]) == 126


def test_split_indices_archive_structure() -> None:
    npz_path = DATA_DIR / "split_indices.npz"
    assert npz_path.exists()
    with zipfile.ZipFile(npz_path, "r") as zf:
        names = set(zf.namelist())
    assert {"train.npy", "val.npy", "test.npy"} <= names

    try:
        import numpy as np
    except ImportError:
        return

    split = np.load(npz_path)
    train_idx, val_idx, test_idx = split["train"], split["val"], split["test"]
    assert len(train_idx) == 170_883
    assert len(val_idx) == 56_962
    assert len(test_idx) == 56_962

    # Disjoint and complete coverage of all 284,807 rows
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    assert len(np.unique(all_idx)) == 284_807
    assert int(all_idx.min()) == 0
    assert int(all_idx.max()) == 284_806


def test_presentation_pptx_pdf_and_figures_valid() -> None:
    pptx_path = PRES_DIR / "Quantum_AIM_Task2_Presentation.pptx"
    pdf_path = PRES_DIR / "Quantum_AIM_Task2_Presentation.pdf"
    assert pptx_path.exists() and pptx_path.stat().st_size > 5_000
    assert pdf_path.exists() and pdf_path.stat().st_size > 5_000

    # Validate PPTX archive and parse all 10 slide XMLs
    with zipfile.ZipFile(pptx_path, "r") as zf:
        names = set(zf.namelist())
        assert "[Content_Types].xml" in names
        assert "ppt/presentation.xml" in names
        for i in range(1, 11):
            slide_name = f"ppt/slides/slide{i}.xml"
            assert slide_name in names
            ET.fromstring(zf.read(slide_name))

    # Validate PDF header and EOF marker
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_bytes[-64:]

    # Validate SVG figures are well-formed XML
    for svg_name in [
        "auprc_under_noise.svg",
        "threshold_robustness.svg",
        "hardware_cost_ledger.svg",
        "circuit_architecture.svg",
    ]:
        svg_path = PRES_DIR / "figures" / svg_name
        assert svg_path.exists()
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")


def test_no_task3_artifacts_leaked_into_repo() -> None:
    for p in REPO_ROOT.rglob("*"):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
            assert "task 3" not in p.name.lower()
            assert "task3" not in p.name.lower()
            assert "cma" not in p.name.lower()
