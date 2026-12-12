# Traceability & Audit Recap — Quantum-AIM (Task 2)

This document maps every Task 2 source script, exploratory iteration, raw execution log, and extracted CSV table in this repository so that every reported metric is 100% reproducible and auditable.

---

## 1. Recorded Runtime Environment

Confirmed in raw logs (`results/raw_logs/official2_1layer_exact_dm.txt`, `official4_2layer_ga16x6_shots1024.txt`, `official5_1layer_ga16x10_shots1024.txt`) and `notebooks/task1_guided_vqc_fraud_detection.ipynb`:

- **Python:** `3.13.x`
- **PennyLane:** `0.45.1` (`pennylane-lightning 0.45.0`)
- **PyTorch:** `2.14.1+cu126` (CUDA GPU enabled, TF32 disabled for float64 determinism)
- **NumPy / Pandas / SciPy / scikit-learn:** `2.5.4` / `3.1.0` / `1.18.1` / `1.7.2`

---

## 2. Code-to-Log-to-CSV Mapping

| Script / Notebook | Variant Description | Raw Log / Source | Experiment ID in `results/experiment_runs_per_seed.csv` |
|---|---|---|---|
| `notebooks/task1_guided_vqc_fraud_detection.ipynb` | Task 1 Baseline VQC (ZZ + SU2, 32p, 126 noise locs) & Logistic Regression reference (seed 42, exact DM) | Embedded notebook outputs (Cells 82, 86, 89, 95, 106, 108, 125) | `task1_baseline_vqc_exact_dm`, `classical_logistic_regression_ref` |
| `notebooks/phase2_ga_baseline_exploration.ipynb` | Early GA (8×5 BCE-only) on 32-param Baseline VQC | Embedded output (Cell 1) | `exploratory_ga_on_baseline_32p` |
| `experiments/v3_noise_aware_and_ratios.py` | Noise-aware training (`p ∈ {0, 0.001, 0.005, 0.01}`), undersampling ratios 1:1 & 4:1, 5k test subset | `results/raw_logs/multi_seed_noise_aware_subset.txt` | `exploratory_noise_aware_*`, `exploratory_arch_cmp_*` |
| `experiments/v5_lightcone_1layer_adamw.py` | 1-Layer Light-Cone VQC (`8` params, `10` noise locs), GA 16×6, Adam + LR scheduler, exact DM (recal only) | `results/raw_logs/outputs_1layer_exact_dm_recal.txt` | Identical metrics to `official2` (recalibrated columns) |
| `experiments/v6_lightcone_1layer_exact_dm.py` | 1-Layer Light-Cone VQC (`8` params, `10` noise locs), GA 16×6, exact DM (`shots=None`), fixed + recal thresholds, 5 seeds `[0..4]` | `results/raw_logs/official2_1layer_exact_dm.txt` | `one_level_lc_ga16x6_exact_dm` |
| `src/lightcone_vqc_one_level.py` | 1-Layer Light-Cone VQC, compact GA 6×3, plain notebook Adam, 1,024-shot noisy eval | `results/raw_logs/official3_1layer_ga6x3_seed0.txt` (Seed 0 clean logged; truncated before noisy table) | `one_level_lc_ga6x3_seed0` |
| `src/lightcone_vqc_multilayer.py` | 2-Layer Light-Cone VQC (`16` params, `20` noise locs), GA 16×6, plain notebook Adam, 1,024-shot noisy eval, 5 seeds `[0..4]` | `results/raw_logs/official4_2layer_ga16x6_shots1024.txt` | `multilayer_2l_lc_ga16x6_shots1024` |
| `experiments/v7_lightcone_1layer_ga16x10_shots.py` | 1-Layer Light-Cone VQC (`8` params, `10` noise locs), GA 16×10, plain notebook Adam, 1,024-shot noisy eval, 5 seeds `[0..4]` | `results/raw_logs/official5_1layer_ga16x10_shots1024.txt` | `one_level_lc_ga16x10_shots1024` |
| `src/baseline_vqc.py`, `src/two_phase_vqc.py`, `src/run_task2_benchmark.py` | Modular Task 2 runner locking `split_indices.npz` (seed 42), `p ∈ {0.001, 0.01, 0.05}`, Logistic Regression reference, and incremental CSV export | On-demand execution (`python src/run_task2_benchmark.py`) | Writes `results/task2_runs.csv` and `results/task2_ledger.csv` |

---

## 3. Protocol Differences to Keep in Mind When Comparing Runs

1. **Exact Density Matrix vs. Finite Shots (`1,024`) in Noisy Evaluation:**
   - `official2_1layer_exact_dm.txt` evaluates `default.mixed` with `shots=None` (matching Task 2 PDF p. 4). For 1-layer Light-Cone, exact depolarizing noise is a uniform contraction, so `Spearman rho = 1.000` and AUPRC stays `0.653391 ± 0.052499`.
   - `official4_2layer_ga16x6_shots1024.txt` and `official5_1layer_ga16x10_shots1024.txt` add `qml.set_shots(..., shots=1024)` on `default.mixed`, which realistically models finite-shot jitter alongside depolarizing noise.
2. **Data Split Protocol:**
   - `data/split_indices.npz`, `notebooks/task1_guided_vqc_fraud_detection.ipynb`, and `src/run_task2_benchmark.py` lock the stratified `60/20/20` split at `seed = 42` (`170,883 / 56,962 / 56,962`) and vary only training undersampling + parameter initialization per seed.
   - Standalone Light-Cone scripts (`src/lightcone_vqc_*.py`, `experiments/v4-v7`) call `train_test_split(..., random_state=seed)` inside the seed loop, testing robustness across 5 distinct stratified splits.
3. **Exploratory 5k Subset (`multi_seed_noise_aware_subset.txt`):**
   - Evaluated on a `5,000`-row test slice (`9` frauds) with seeds `[1..5]`; kept strictly separated in `results/experiment_runs_per_seed.csv` and never aggregated with full-test runs.

---

## 4. Regenerating All Verified CSVs & Presentation Assets

```bash
python scripts/parse_logs_to_csv.py --check
python scripts/build_presentation.py
pytest
```
