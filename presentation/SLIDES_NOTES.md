# Presentation Speaker Notes — Fraud on a Quantum Budget (Task 2)

Decks available in this folder:
- [`Quantum_AIM_Task2_Presentation.pptx`](./Quantum_AIM_Task2_Presentation.pptx) (editable 16:9 widescreen PowerPoint)
- [`Quantum_AIM_Task2_Presentation.pdf`](./Quantum_AIM_Task2_Presentation.pdf) (16:9 vector PDF for instant viewing/submission)
- Vector figures in [`figures/`](./figures/) generated directly from [`../results/`](../results/) CSV tables via `python scripts/build_presentation.py`.

---

## Slide-by-Slide Talking Points

### Slide 1 — Title & Headline Metrics
- Open with the core tension of *Fraud on a Quantum Budget*: on near-term quantum devices, every gate injects depolarizing error and every parameter adds $2$ shifted circuit executions per sample.
- Highlight the four verified headline numbers: **-92.1% noise locations** ($126 \to 10$ in 1-layer; $20$ in 2-layer), **0 dead parameters**, **0.653–0.682 AUPRC**, and **up to -74.1% circuit executions** (or **-83.2%** with SPSA).

### Slide 2 — End-to-End Pipeline
- Walk through the leak-free preprocessing pipeline: stratified `60% / 20% / 20%` split saved in `data/split_indices.npz` **before** any balancing, 1:1 undersampling on train only (`590` balanced rows), and natural `0.173%` fraud prevalence preserved in validation and test.
- Explain both encoding tracks implemented in the repo:
  1. Primary `AngleEncoder` (`StandardScaler(Time, Amount) → PCA(4) → MinMaxScaler([0, π])`).
  2. Modular `TwoPhaseVQC` (`AngleMLP`: `30 → 8 → 4` with prototype separation & decorrelation loss in `src/two_phase_vqc.py`).

### Slide 3 — Diagnosing the Task 1 Baseline Weakness
- Show why the Task 1 93-gate ZZ + EfficientSU2 circuit struggles: **126 noise locations** and **12 dead parameters** (+ 1 commuting final `RZ` on qubit 0).
- Emphasize the operational failure mode: under a fixed clean threshold, F1 drops from `0.677` → `0.379` ($p=0.01$) → **`0.000`** ($p=0.05$, zero frauds caught!), while AUPRC falls from `0.659` to `0.510` and Spearman $\rho$ drops to `0.653`.

### Slide 4 — Circuit Redesign: Light-Cone Data Re-uploading VQC
- Present the compact 4-qubit Light-Cone unit block: 4 data-reuploading `RY(w[i,0]*x[i] + w[i,1])` rotations + binary CNOT tree `(3→2, 1→0, 2→0)` feeding measured qubit 0.
- Point out the analytical property for 1 layer:
  $$\langle Z_0 \rangle = \prod_{i=0}^{3} \cos(w_{i,0} x_i + w_{i,1})$$
  Because all post-`RY` gates are Clifford (`CNOT`), exact depolarizing noise acts as a uniform multiplicative damping factor $(1 - 4p/3)^k$, preserving exact transaction ordering ($\rho = 1.000$) under exact density-matrix simulation.

### Slide 5 — Algorithmic Improvements
- Explain the three complementary components:
  1. **Rescaled readout** `sigmoid(-3 * <Z0>)` to keep decision margins open under Bloch contraction (while noting honestly that it is a monotonic remapping and cannot recover lost information).
  2. **Grant-inspired near-identity initialization** (`w ~ 0.15 N(0,1)`, `w[:,:,0] += 0.5`) to keep initial data-reuploading slopes well-conditioned.
  3. **GA pre-initialization** (elitism + uniform crossover + Gaussian mutation) prior to Adam fine-tuning.

### Slide 6 — Results Under Noise (Mean ± Std over 5 Seeds)
- Always read VQC results next to the classical Logistic Regression reference on the same 4 angles (`0.704` Seed 42 / `0.70 ± 0.01` over 5 seeds).
- Highlight the clear **depth vs. noise crossover**:
  - 2-Layer Light-Cone achieves the best clean (`0.682 ± 0.090`) and `p=0.01` (`0.671 ± 0.086`) AUPRC;
  - 1-Layer Light-Cone outperforms 2-Layer at severe noise: `p=0.05` (`0.630` vs `0.624` at 1,024 shots; `0.653` exact DM) and `p=0.10` (`0.569` vs `0.291`).

### Slide 7 — Exact Density Matrices vs. Finite Shot Noise
- Explain the subtle contrast between `official2.txt` (exact DM: $\rho = 1.000$) and `official4.txt` / `official5.txt` (`1,024 shots`: $\rho = 0.23$–$0.45$):
  - Legitimate transaction scores cluster tightly ($\sigma \approx 0.022$), while 1,024 shots add measurement jitter $\sigma \approx 0.023$.
  - This permutes low-risk legitimate pairs (lowering global Spearman $\rho$), yet high-risk frauds stay clearly separated from the bulk so AUPRC and F1 remain strong!

### Slide 8 — Hardware Cost Ledger
- Walk through the execution breakdown (`results/hardware_cost_ledger.csv`):
  - Full validation every epoch (`1.71M` executions) costs more than training itself (`1.15M` naive / `726k` Tracker).
  - Combining Light-Cone (8–16 params, 0 dead) with stratified 20% validation cuts total circuit executions by **64.4%–74.1%** (and **83.2%** with SPSA).
  - Explicitly note that logged GA + Adam ran analytically on `default.qubit`, so the ledger reports exact hardware shot-equivalents.

### Slide 9 — What Did Not Work
- Present negative results candidly:
  1. **Noise-aware training** hurt AUPRC (`0.510 → 0.453` on baseline; `0.109–0.140` in the `multi_seed_history.txt` 5k subset grid with 4:1 undersampling & `lr=0.005`).
  2. **GA on the 32-parameter baseline** stalled at `0.272` AUPRC (`copyphase2.ipynb`).
  3. **GA vs. Adam objective mismatch**: GA optimizing validation AUPRC caused Adam (minimizing balanced train BCE) to peak at epochs 1–4 and then decline on validation.
  4. **Per-seed splitting & large GA validation budget**: explicitly flagged in `docs/TRACEABILITY_RECAP.md` for future standardization.

### Slide 10 — Conclusions & Next Steps
- Conclude with the four concrete engineering next steps strictly within the Task 2 roadmap: combining `TwoPhaseVQC` learned angles with the Light-Cone circuit, enforcing `split_indices.npz` across all standalone runners with live `qml.Tracker` accounting, aligning GA/Adam objectives with early stopping, and benchmarking ZNE + adaptive shot allocation near the decision threshold.
