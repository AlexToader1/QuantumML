# Fraud on a Quantum Budget — Quantum-AIM (Task 2)

> Noise-resilient **Light-Cone Data Re-uploading Variational Quantum Classifier (VQC)** with **Genetic Algorithm (GA) pre-initialization**, **Bloch-contraction rescaled readout**, and a modular **Two-Phase learned angle encoder** for rare-event financial fraud detection on the ULB Credit Card Fraud dataset.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](#setup--quickstart)
[![PennyLane 0.45](https://img.shields.io/badge/PennyLane-0.45.1-0d9488.svg)](#setup--quickstart)
[![PyTorch 2.12+](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu126-ea580c.svg)](#setup--quickstart)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Executive Summary

Detecting credit card fraud (`492` frauds out of `284,807` transactions — **0.173%**) with a near-term Variational Quantum Classifier faces two hard hardware constraints:

1. **Gate-level depolarizing noise:** The Task 1 baseline circuit (4 qubits, 2-rep ZZ feature map + 3-rep EfficientSU2 ansatz, **93 native gates**, **126 noise locations**) suffers severe Bloch-sphere contraction. At depolarizing error $p = 0.05$ per gate, baseline AUPRC drops from `0.659 → 0.510`, Spearman $\rho$ drops to `0.653`, and fixed-clean-threshold F1 collapses to **`0.000`**.
2. **Hardware execution budget:** Twelve of the baseline's 32 trainable parameters lie outside qubit 0's causal light cone (plus one final `RZ` commuting with $\langle Z_0 \rangle$), while full-validation evaluation every epoch adds `1.71M` circuit executions (`2.92M` total executions / `2.99B` shots at 1,024 shots/exec).

### What We Built & Verified

| Improvement | What Changed vs. Task 1 Baseline | Verified Impact |
|---|---|---|
| **Light-Cone Data Re-uploading VQC** | Replaced 93-gate ZZ + EfficientSU2 with compact `RY(w₀·x + w₁)` + binary CNOT tree (`3→2`, `1→0`, `2→0`) into qubit `0` | **-92.1% noise locations** (`126 → 10` for 1-layer; `20` for 2-layer); **0 dead parameters** (`8` / `16` active vs `20/32`) |
| **Rescaled Sigmoid Readout** | Replaced linear `(1 - ⟨Z₀⟩)/2` with `σ(-3·⟨Z₀⟩)` to keep decision margins open under Bloch contraction | Fixed-clean-threshold F1 at $p = 0.05$: **`0.676–0.700`** vs **`0.000`** baseline |
| **Grant-Style Near-Identity Init + GA Warm-Start** | `w ~ 0.15·N(0,1)` with slope offset `+0.5`, evolved via elitist GA (uniform crossover + Gaussian mutation) before Adam | Clean AUPRC **`0.682 ± 0.090`** (2L) / **`0.667 ± 0.060`** (1L) vs **`0.58 ± 0.05`** 5-seed baseline (approaching `0.70 ± 0.01` Logistic Regression) |
| **Budget-Aware Validation & Accounting** | Stratified 20% validation subset + full hardware cost ledger (`results/hardware_cost_ledger.csv`) | **-64.4% to -74.1%** circuit executions (`0.76M–1.04M` vs `2.92M`; **-83.2%** with SPSA) |
| **Two-Phase Learned Angle Encoder** | Modular `AngleMLP` (`30 → 8 → 4` angles) trained classically with prototype separation & decorrelation spread loss | Zero extra quantum executions in Phase 1; visualizable angle separation (`src/two_phase_vqc.py`) |

---

## Quantum Circuit Architecture

<p align="center">
  <img src="presentation/figures/circuit_architecture.svg" alt="Light-Cone Data Re-uploading VQC Architecture" width="100%">
</p>

For each re-uploading layer $\ell \in \{1, \dots, L\}$ (we benchmarked both $L=1$ and $L=2$):

```python
for layer in range(REUPLOAD_LAYERS):
    for i in range(4):
        qml.RY(weights[layer, i, 0] * x[..., i] + weights[layer, i, 1], wires=i)
    qml.CNOT(wires=[3, 2])
    qml.CNOT(wires=[1, 0])
    qml.CNOT(wires=[2, 0])
return qml.expval(qml.PauliZ(0))
```

### Analytical Property of the 1-Layer Light-Cone Circuit ($L=1$)

Propagating the readout observable $Z_0$ backwards through the binary CNOT tree gives:

$$U_{\text{CNOT}}^\dagger Z_0 U_{\text{CNOT}} = Z_3 \otimes Z_2 \otimes Z_1 \otimes Z_0 \implies \langle Z_0 \rangle = \prod_{i=0}^{3} \cos\big(w_{i,0} x_i + w_{i,1}\big)$$

Because every gate after the four `RY` rotations is Clifford (`CNOT`), exact single- and two-qubit depolarizing channels act as a **uniform multiplicative contraction** $(1 - \frac{4}{3}p)^k$ on $\langle Z_0 \rangle$. Consequently:
- Under **exact density-matrix simulation** (`default.mixed`, `shots=None`), ranking is strictly invariant (`Spearman ρ = 1.000`, constant AUPRC `0.653 ± 0.052` up to $p = 0.50$).
- Under **finite-shot hardware sampling** (`1,024 shots`), depolarizing contraction competes directly against binomial shot noise ($\sigma_Z \approx 1/\sqrt{1024} \approx 0.031$). Here, the **10-channel 1-layer circuit** preserves `0.569` AUPRC even at $p = 0.10$, whereas the **20-channel 2-layer circuit** drops to `0.291` at $p = 0.10$ while winning at low noise ($p \le 0.01$: `0.682` clean / `0.671` at $p = 0.01$).

---

## Experimental Results Under Noise

All numbers below are extracted directly from the recorded logs in [`results/raw_logs/`](results/raw_logs/) into [`results/summary_by_noise_level.csv`](results/summary_by_noise_level.csv) via [`scripts/parse_logs_to_csv.py`](scripts/parse_logs_to_csv.py).

<p align="center">
  <img src="presentation/figures/auprc_under_noise.svg" alt="Test AUPRC Under Depolarizing Noise" width="100%">
</p>

### Primary Comparison Table (Full Test Set: 56,962 Transactions)

| Model & Evaluation Mode | Seeds | Noise Locs | Clean ($p=0$) AUPRC | $p=0.01$ AUPRC | $p=0.05$ AUPRC | $p=0.10$ AUPRC | $p=0.05$ F1 (Recal / Fixed) | $p=0.05$ Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** (4 PCA angles, ref) | 1 / 5 | 0 | `0.704` (`0.70±0.01`) | `0.704` | `0.704` | `0.704` | `0.784` / `0.784` | `1.000` |
| **Task 1 Baseline VQC** (Exact DM, Seed 42) | 1 / 5 | 126 | `0.659` (`0.58±0.05`) | `0.617` | `0.510` | — | `0.620` / `0.000` | `0.653` |
| **1-Layer Light-Cone + GA 16×6** (Exact DM) | 5 | **10** | `0.653 ± 0.052` | **`0.653 ± 0.052`** | **`0.653 ± 0.052`** | **`0.653 ± 0.052`** | **`0.746`** / **`0.700`** | **`1.000`** |
| **2-Layer Light-Cone + GA 16×6** (1,024 shots) | 5 | **20** | **`0.682 ± 0.090`** | **`0.671 ± 0.086`** | `0.624 ± 0.068` | `0.291 ± 0.093` | `0.712` / `0.698` | `0.232 ± 0.093` |
| **1-Layer Light-Cone + GA 16×10** (1,024 shots) | 5 | **10** | `0.667 ± 0.060` | `0.647 ± 0.056` | `0.630 ± 0.054` | `0.569 ± 0.033` | `0.687` / `0.676` | `0.244 ± 0.045` |

<p align="center">
  <img src="presentation/figures/threshold_robustness.svg" alt="Decision Threshold Robustness Under Noise" width="100%">
</p>

### Why Spearman $\rho$ Drops Under 1,024 Shots While AUPRC Holds Strong

In the 1,024-shot evaluations (`official4` and `official5`), legitimate transaction scores cluster tightly (`std ≈ 0.022`), while finite-shot measurement noise introduces `std ≈ 0.023` per transaction. This swaps ordering among low-risk legitimate pairs (lowering global Spearman $\rho$ to `0.23–0.45`), yet high-risk fraud scores stay well above the legitimate bulk—preserving AUPRC (`0.624–0.630`) and F1 (`0.687–0.712`) at $p = 0.05$.

---

## Hardware Cost Ledger

Full breakdown in [`results/hardware_cost_ledger.csv`](results/hardware_cost_ledger.csv) (30 epochs on `590` balanced training samples, `56,962` validation / `11,392` stratified 20% validation, `56,962` test, `1,024 shots/execution`):

<p align="center">
  <img src="presentation/figures/hardware_cost_ledger.svg" alt="Hardware Cost Ledger" width="100%">
</p>

| Configuration | Params (Active) | Noise Locs | GA Execs | Train Execs | Val Execs | Total Execs | Total Shots (×1,024) | Savings vs. Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Task 1 Baseline (Formula 65/ex, Full Val) | 32 (20) | 126 | 0 | 1,150,500 | 1,708,860 | 2,916,322 | 2,986,313,728 | 0.0% (ref) |
| Task 1 Baseline (`qml.Tracker` 41/ex, Full Val) | 32 (20) | 126 | 0 | 725,700 | 1,708,860 | 2,491,522 | 2,551,318,528 | -14.6% |
| 2-Layer Light-Cone (Param-Shift, 20% Val) | 16 (16) | 20 | 0 | 584,100 | 398,722 | 1,039,784 | 1,064,738,816 | **-64.4%** |
| 1-Layer Light-Cone (Param-Shift, 20% Val) | 8 (8) | 10 | 0 | 300,900 | 398,722 | 756,584 | 774,742,016 | **-74.1%** |
| 1-Layer Light-Cone + GA 6×3 (20% Val) | 8 (8) | 10 | 100,620 | 300,900 | 398,722 | 857,204 | 877,776,896 | **-70.6%** |
| 1-Layer Light-Cone + GA 16×6 (Full Val, logged) | 8 (8) | 10 | 536,640 | 300,900 | 1,708,860 | 2,603,362 | 2,665,842,688 | -10.7% |
| 2-Layer Light-Cone + SPSA (20% Val) | 16 (16) | 20 | 0 | 35,400 | 398,722 | 491,084 | 502,870,016 | **-83.2%** |

> **Transparent accounting note:** In the standalone Light-Cone scripts, GA and Adam training execute analytically on `default.qubit` (`backprop`), while noisy evaluation uses `default.mixed` (exact DM in `v6` / 1,024 shots in `src/`). All GA and training shot counts above represent exact **hardware shot-equivalent** budgets.

---

## What Did Not Work (Honest Negative Results)

Documented directly in our logs and CSVs (`results/experiment_runs_per_seed.csv`):

1. **Noise-aware training:** Training inside depolarizing noise degraded baseline test AUPRC at $p = 0.05$ (`0.510 → 0.453`, notebook Cell 116). On the exploratory 5k subset (`multi_seed_noise_aware_subset.txt`), combining training noise $p \in \{0, 0.001, 0.005, 0.01\}$ with 4:1 undersampling, `fraud_loss_weight = 2.0`, and `lr = 0.005` stalled at `0.109–0.140` AUPRC.
2. **GA pre-initialization on the 32-parameter baseline circuit:** Running GA directly on the 32-parameter ZZ+SU2 ansatz (`notebooks/phase2_ga_baseline_exploration.ipynb`) reached only `0.2715` clean test AUPRC (vs `0.4230` Logistic Regression) due to 12 dead dimensions and sparse search.
3. **GA vs. Adam objective mismatch:** Because GA fitness included validation-subset AUPRC (`weight = 0.5`) while Adam minimized balanced-train BCE, Adam frequently reached its best validation AUPRC in epochs `1–4` and declined afterward through epoch `30` (visible in `results/training_histories.csv`).
4. **Protocol alignment note:** Standalone Light-Cone scripts re-split train/val/test per seed (`random_state=seed`) and used noise grid `[0.005, 0.01, 0.05, 0.1, 0.5]`, whereas `src/run_task2_benchmark.py` and the guided notebook strictly lock `data/split_indices.npz` (seed `42`) and noise grid `[0.001, 0.01, 0.05]`. Every experiment is tagged cleanly with its exact protocol in `results/experiment_runs_per_seed.csv` and [`docs/TRACEABILITY_RECAP.md`](docs/TRACEABILITY_RECAP.md).

---

## Repository Structure

```text
quantum-fraud-detection-task2/
├── README.md                                   # Project documentation & results
├── LICENSE                                     # MIT License
├── requirements.txt                            # Pinned Python dependencies
├── pyproject.toml                              # Package & pytest configuration
├── .gitignore                                  # Excludes raw 144 MB CSV; keeps results CSVs
├── .github/workflows/ci.yml                    # Automated CI (CSV check + pytest)
├── src/                                        # Primary Task 2 implementations
│   ├── lightcone_vqc_one_level.py              # 1-Layer Light-Cone VQC + GA 6x3 + Adam
│   ├── lightcone_vqc_multilayer.py             # 2-Layer Light-Cone VQC + GA 16x6 + Adam
│   ├── baseline_vqc.py                         # Modular Task 1 Baseline VQC + AngleEncoder
│   ├── two_phase_vqc.py                        # Two-Phase MLP Angle Encoder + VQC
│   ├── run_task2_benchmark.py                  # Modular Task 2 benchmark runner + cost ledger
│   └── visualize_angle_separation.py           # PCA vs. Two-Phase angle separation plot
├── experiments/                                # Earlier & ablation Task 2 iterations (v1-v7)
│   ├── v1_template_baseline.py
│   ├── v2_baseline_pipeline.py
│   ├── v3_noise_aware_and_ratios.py
│   ├── v4_lightcone_2layer_adamw.py
│   ├── v5_lightcone_1layer_adamw.py
│   ├── v6_lightcone_1layer_exact_dm.py         # Produced official2 (exact DM, 5 seeds)
│   └── v7_lightcone_1layer_ga16x10_shots.py    # Produced official5 (1,024 shots, 5 seeds)
├── notebooks/
│   ├── task1_guided_vqc_fraud_detection.ipynb  # Guided baseline + Task 2 protocol
│   └── phase2_ga_baseline_exploration.ipynb    # Early GA-on-baseline ablation
├── data/
│   ├── README.md                               # Dataset download & split instructions
│   └── split_indices.npz                       # Official common 60/20/20 stratified split (seed 42)
├── results/                                    # Verified CSV datasets + raw audit logs
│   ├── experiment_runs_per_seed.csv            # 202 per-seed, per-noise evaluation rows
│   ├── summary_by_noise_level.csv              # 52 aggregated mean ± std rows
│   ├── training_histories.csv                  # 1,078 epoch-by-epoch training rows
│   ├── ga_evolution_history.csv                # 118 GA generation evolution rows
│   ├── hardware_cost_ledger.csv                # 9 hardware execution & shot-count rows
│   └── raw_logs/                               # Verbatim .txt logs from all runs
├── presentation/
│   ├── Quantum_AIM_Task2_Presentation.pptx     # 10-slide editable widescreen PowerPoint deck
│   ├── Quantum_AIM_Task2_Presentation.pdf      # 10-slide vector PDF deck
│   ├── SLIDES_NOTES.md                         # Speaker notes & jury talking points
│   └── figures/                                # Vector SVG plots embedded in README
├── scripts/
│   ├── parse_logs_to_csv.py                    # Rebuilds all results/*.csv from raw_logs + notebooks
│   └── build_presentation.py                   # Rebuilds SVG figures, PPTX, and PDF from results/*.csv
├── tests/                                      # Pytest unit, circuit, CSV & smoke test suite
│   ├── test_results_and_artifacts.py
│   ├── test_preprocessing_and_metrics.py
│   ├── test_quantum_circuits.py
│   └── test_training_and_two_phase_smoke.py
└── docs/
    ├── Fraud on a Quantum Budget - Task.pdf    # Official challenge specification
    └── TRACEABILITY_RECAP.md                   # Full experiment-to-log traceability audit
```

---

## Setup & Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Prepare Dataset

Download `creditcard.csv` from [Kaggle (`mlg-ulb/creditcardfraud`)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv` (or let the scripts fetch OpenML ID `42175` automatically). See [`data/README.md`](data/README.md).

### 3. Run Experiments

```bash
# Primary 1-layer Light-Cone VQC (8 params, 10 noise locations)
python src/lightcone_vqc_one_level.py

# 2-layer Light-Cone VQC (16 params, 20 noise locations)
python src/lightcone_vqc_multilayer.py

# Modular Task 2 benchmark (Baseline vs. Two-Phase MLP Encoder on fixed seed-42 split)
python src/run_task2_benchmark.py --models baseline two_phase --seeds 0 1 2 3 4

# Regenerate all results CSVs and presentation decks from raw logs
python scripts/parse_logs_to_csv.py --check
python scripts/build_presentation.py
```

### 4. Run Test Suite

```bash
pytest
```

The test suite verifies:
- `data/split_indices.npz` disjointness and exact `170,883 / 56,962 / 56,962` row partitioning;
- `AngleEncoder` bounds `[0, π]`, 1:1 `undersample` determinism, and classification metric accuracy;
- `BaselineVQC` (`126` noise locations) vs. `lightcone_vqc` (`10` / `20` noise locations), exact analytical 1-layer cosine-product identity, **0 dead parameters**, and depolarizing contraction behavior;
- Synthetic end-to-end smoke tests for GA pre-initialization, Adam fine-tuning, noisy evaluation, and `TwoPhaseVQC`;
- Schema and numerical consistency across all 5 CSV files in `results/` plus PPTX/PDF presentation integrity.

---

## References

1. Dinuț, Constantinescu, Alexandrescu (2026). *Comparative analysis and noise robustness study of quantum kernel methods and variational quantum classifiers for financial fraud detection.* Electronics 15(11), 2489.
2. Dal Pozzolo et al. (2015). *Calibrating probability with undersampling for unbalanced classification.* IEEE SSCI.
3. Pérez-Salinas et al. (2020). *Data re-uploading for a universal quantum classifier.* Quantum 4, 226.
4. Grant et al. (2019). *An initialization strategy for addressing barren plateaus in parametrized quantum circuits.* Quantum 3, 214.
5. Schuld et al. (2019). *Evaluating analytic gradients on quantum hardware (parameter-shift rule).* Physical Review A 99, 032331.
6. Bowles, Ahmed, Schuld (2024). *Better than classical? The subtle art of benchmarking quantum machine learning models.* arXiv:2403.07059.
