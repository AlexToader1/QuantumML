#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Șablon Curat: Quantum Machine Learning pentru Detectarea Fraudelor (Pipeline & Task 2)
======================================================================================
Conține exclusiv codul util pentru încărcarea datelor, preprocesare, construire VQC,
antrenare, evaluare clasică vs. cuantică, calculul bugetului hardware, simularea
zgomotului și experimentare modulară (fără exerciții de test sau assert-uri).
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from scipy.stats import spearmanr
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# ==============================================================================
# 1. CONFIGURARE & HIPERPARAMETRI GLOBALI
# ==============================================================================
SEED = 42                     # Seed principal: split, undersampling, inițializare
SAMPLE_FRACTION = 1.0         # < 1.0 păstrează o fracțiune stratificată pentru teste rapide (ex. 0.3)
N_QUBITS = 4                  # O componentă PCA per qubit
FEATURE_MAP_REPS = 2          # Repetiții ale ZZ feature map
ANSATZ_REPS = 3               # Straturi de entanglement: (ANSATZ_REPS + 1) * N_QUBITS * 2 parametri
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.05
SHOTS_PER_EXECUTION = 1024    # Folosit pentru calculul bugetului pe hardware cuantic
NOISE_LEVELS = [0.001, 0.01, 0.05]                                   # Probabilitatea de depolarizare per poartă
NATIVE_GATES = {"RX", "RY", "RZ", "Rot", "Hadamard", "CNOT", "CZ"}   # Setul de porți native pentru modelul de zgomot
SEEDS = [0, 1, 2, 3, 4]       # Seed-uri pentru evaluarea multi-run

LEGIT_COLOR, FRAUD_COLOR = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def set_seed(seed: int = SEED):
    """Fixează generatorul de numere aleatoare pentru reproducibilitate."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==============================================================================
# 2. FUNCȚII DE COST ȘI METRICI DE EVALUARE
# ==============================================================================
def binary_cross_entropy(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Media Binary Cross-Entropy între probabilitățile prezise p și etichetele 0/1 y."""
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()


def confusion_counts(y_true, y_pred):
    """Returnează (TP, FP, FN, TN) pentru vectori de etichete 0/1 și predicții 0/1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def precision_recall_f1(tp: int, fp: int, fn: int):
    """Calculează precizia, recall-ul și scorul F1 din valorile matricei de confuzie."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Alege pragul de decizie pe setul de validare care maximizează scorul F1."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    denom = precisions[:-1] + recalls[:-1]
    f1_scores = np.where(denom > 0, 2 * precisions[:-1] * recalls[:-1] / denom, 0.0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_predictions(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Calculează toate metricile relevante (AUPRC, AUROC, F1, MCC, Precision, Recall)."""
    preds = (scores >= threshold).astype(int)
    tp, fp, fn, tn = confusion_counts(y_true, preds)
    prec, rec, f1 = precision_recall_f1(tp, fp, fn)
    return {
        "AUPRC": average_precision_score(y_true, scores),
        "AUROC": roc_auc_score(y_true, scores),
        "F1": f1,
        "MCC": matthews_corrcoef(y_true, preds) if (tp + fp) > 0 and (tn + fn) > 0 else 0.0,
        "Precision": prec,
        "Recall": rec,
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
    }


# ==============================================================================
# 3. ÎNCĂRCAREA ȘI PREPROCESAREA DATELOR (SPLIT, BALANCE, ENCODE)
# ==============================================================================
def load_dataset(data_path: Path = Path("data/creditcard.csv"), sample_fraction: float = SAMPLE_FRACTION) -> pd.DataFrame:
    """Încarcă setul de date local sau îl descarcă de pe OpenML (ID 42175)."""
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = fetch_openml(data_id=42175, as_frame=True, parser="auto").frame
    df["Class"] = df["Class"].astype(int)

    if sample_fraction < 1.0:
        df, _ = train_test_split(df, train_size=sample_fraction, stratify=df["Class"], random_state=SEED)

    n_fraud = int((df["Class"] == 1).sum())
    n_legit = int((df["Class"] == 0).sum())
    print(f"Dataset încărcat: {len(df):,} rânduri | legitime: {n_legit:,} | fraude: {n_fraud:,} ({n_fraud / len(df):.3%})")
    return df


def split_dataset(df: pd.DataFrame, seed: int = SEED):
    """Împarte setul de date stratificat în 60% train, 20% validation, 20% test."""
    X = df.drop(columns="Class")
    y = df["Class"].to_numpy()

    X_trval, X_test, y_trval, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_trval, y_trval, test_size=0.25, stratify=y_trval, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def undersample(X_part: pd.DataFrame, y_part: np.ndarray, seed: int = SEED, ratio: float = 1.0):
    """
    Echilibrează setul de antrenare păstrând toate fraudele și extrăgând aleatoriu
    tranzacții legitime (implicit 1:1 pentru ratio=1.0).
    """
    rng = np.random.default_rng(seed)
    fraud = np.flatnonzero(y_part == 1)
    n_legit_to_draw = int(fraud.size * ratio)
    legit = rng.choice(np.flatnonzero(y_part == 0), size=n_legit_to_draw, replace=False)
    keep = rng.permutation(np.concatenate([fraud, legit]))
    return X_part.iloc[keep], y_part[keep]


class AngleEncoder:
    """
    Transformă cele 30 de trăsături în `n_components` unghiuri de rotație în [0, max_angle]:
    1. StandardScaler pe 'Time' și 'Amount'
    2. PCA la `n_components` dimensiuni
    3. MinMaxScaler în intervalul [0, max_angle] + clipping pentru validare și test
    """
    raw_columns = ["Time", "Amount"]

    def __init__(self, n_components: int = N_QUBITS, seed: int = SEED, max_angle: float = np.pi):
        self.n_components = n_components
        self.max_angle = max_angle
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.angles = MinMaxScaler(feature_range=(0, max_angle))

    def _scaled(self, frame: pd.DataFrame) -> np.ndarray:
        out = frame.copy()
        out[self.raw_columns] = self.scaler.transform(frame[self.raw_columns])
        return out.to_numpy()

    def fit(self, frame: pd.DataFrame):
        self.scaler.fit(frame[self.raw_columns])
        pca_output = self.pca.fit_transform(self._scaled(frame))
        self.angles.fit(pca_output)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return np.clip(self.angles.transform(self.pca.transform(self._scaled(frame))), 0, self.max_angle)


def prepare_data(df: pd.DataFrame, n_qubits: int = N_QUBITS, seed: int = SEED, undersample_ratio: float = 1.0):
    """Execută împărțirea, echilibrarea și codificarea unghiulară a datelor."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df, seed=seed)
    X_bal, y_bal = undersample(X_train, y_train, seed=seed, ratio=undersample_ratio)

    encoder = AngleEncoder(n_qubits, seed).fit(X_bal)
    Z_bal = encoder.transform(X_bal)
    Z_val = encoder.transform(X_val)
    Z_test = encoder.transform(X_test)

    print(f"Set antrenare echilibrat: {len(y_bal)} exemple ({y_bal.sum()} fraude, {len(y_bal) - y_bal.sum()} legitime)")
    print(f"Varianță explicată PCA ({n_qubits} componente): {encoder.pca.explained_variance_ratio_.sum():.1%}")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "X_bal": X_bal, "y_bal": y_bal,
        "Z_bal": Z_bal, "Z_val": Z_val, "Z_test": Z_test,
        "encoder": encoder,
    }


# ==============================================================================
# 4. ARHITECTURA CLASIFICATORULUI CUANTIC VARIAȚIONAL (VQC)
# ==============================================================================
def parameter_shift(f, theta: float) -> float:
    """Derivata exactă a unei porți Pauli prin regula Parameter-Shift."""
    return (f(theta + np.pi / 2) - f(theta - np.pi / 2)) / 2


def feature_map(x, n_qubits: int = N_QUBITS, reps: int = FEATURE_MAP_REPS):
    """ZZ Feature Map (Havlíček et al.). Acceptă un vector sau un batch de formă (..., n_qubits)."""
    for _ in range(reps):
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            qml.RZ(2 * x[..., i], wires=i)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                phi = 2 * (np.pi - x[..., i]) * (np.pi - x[..., j])
                qml.CNOT(wires=[i, j])
                qml.RZ(phi, wires=j)
                qml.CNOT(wires=[i, j])


def ansatz(weights, n_qubits: int = N_QUBITS, reps: int = ANSATZ_REPS):
    """Ansatz de tip EfficientSU2; weights are forma (reps + 1, n_qubits, 2)."""
    for layer in range(reps + 1):
        for i in range(n_qubits):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)
        if layer < reps:
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])


def vqc(x, weights):
    """Circuitul VQC complet (Feature Map + Ansatz + Măsurare PauliZ pe qubitul 0)."""
    feature_map(x)
    ansatz(weights)
    return qml.expval(qml.PauliZ(0))


device = qml.device("default.qubit", wires=N_QUBITS)
circuit = qml.QNode(vqc, device, interface="torch", diff_method="backprop")


def fraud_probability(x, weights):
    """Convertește valoarea medie <Z_0> în probabilitatea de a măsura starea |1>."""
    return (1 - circuit(x, weights)) / 2


def init_weights(seed: int = SEED, n_qubits: int = N_QUBITS, reps: int = ANSATZ_REPS) -> torch.nn.Parameter:
    """Inițializează ponderile antrenabile uniform în [0, 2*pi)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.Parameter(
        2 * np.pi * torch.rand(reps + 1, n_qubits, 2, generator=generator, dtype=torch.float64)
    )


def gate_counts(circuit_fn, *args, n_qubits: int = N_QUBITS):
    """Numără porțile native din circuitul descompus."""
    dev_tmp = qml.device("default.qubit", wires=n_qubits)

    def full():
        circuit_fn(*args)
        return qml.state()

    decomposed = qml.transforms.decompose(qml.QNode(full, dev_tmp), gate_set=NATIVE_GATES)
    return qml.specs(decomposed)()["resources"].gate_types


# ==============================================================================
# 5. ANTRENARE, INFERENȚĂ ȘI EVALUARE MULTI-SEED
# ==============================================================================
def predict(Z: np.ndarray, weights: torch.Tensor, model=None, chunk: int = 20000) -> np.ndarray:
    """Evaluează probabilitatea de fraudă pe un set de date, pe calupuri (chunks)."""
    model = model or fraud_probability
    X_t = torch.tensor(Z, dtype=torch.float64)
    with torch.no_grad():
        return torch.cat([model(X_t[k:k + chunk], weights) for k in range(0, len(X_t), chunk)]).numpy()


def train_vqc(
    Z_train: np.ndarray,
    y_train_part: np.ndarray,
    Z_valid: np.ndarray,
    y_valid: np.ndarray,
    seed: int = SEED,
    model=None,
    init=None,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    verbose: bool = True,
):
    """
    Antrenează VQC-ul cu Adam și păstrează ponderile din epoca având cel mai mare
    AUPRC pe setul de validare (early stopping).
    """
    model, init = model or fraud_probability, init or init_weights
    set_seed(seed)
    weights = init(seed)
    optimizer = torch.optim.Adam([weights], lr=lr)
    loss_fn = torch.nn.BCELoss()
    X_t = torch.tensor(Z_train, dtype=torch.float64)
    y_t = torch.tensor(y_train_part, dtype=torch.float64)

    history, best_ap, best_weights, best_epoch = [], -1.0, None, 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(X_t))
        losses = []
        for k in range(0, len(X_t), batch_size):
            idx = order[k:k + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[idx], weights), y_t[idx])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val_ap = average_precision_score(y_valid, predict(Z_valid, weights, model))
        history.append({"epoch": epoch, "train loss": np.mean(losses), "validation AUPRC": val_ap})
        if val_ap > best_ap:
            best_ap = val_ap
            best_weights = weights.detach().clone()
            best_epoch = epoch

        if verbose:
            print(f"epoch {epoch:2d}   train loss {np.mean(losses):.4f}   validation AUPRC {val_ap:.3f}")

    elapsed = time.time() - t0
    if verbose:
        print(f"Antrenare finalizată în {elapsed:.1f} s | Cea mai bună epocă: {best_epoch} (val AUPRC: {best_ap:.4f})")

    return best_weights, pd.DataFrame(history)


def compare_with_classical_baseline(data: dict, vqc_weights: torch.Tensor, model=None):
    """Antrenează LogisticRegression pe aceleași componente unghiulare și compară cu VQC pe setul de test."""
    Z_bal, y_bal = data["Z_bal"], data["y_bal"]
    Z_val, y_val = data["Z_val"], data["y_val"]
    Z_test, y_test = data["Z_test"], data["y_test"]

    clf = LogisticRegression(random_state=SEED)
    clf.fit(Z_bal, y_bal)
    lr_val_scores = clf.predict_proba(Z_val)[:, 1]
    lr_test_scores = clf.predict_proba(Z_test)[:, 1]
    lr_thresh = best_f1_threshold(y_val, lr_val_scores)
    lr_metrics = evaluate_predictions(y_test, lr_test_scores, lr_thresh)

    vqc_val_scores = predict(Z_val, vqc_weights, model=model)
    vqc_test_scores = predict(Z_test, vqc_weights, model=model)
    vqc_thresh = best_f1_threshold(y_val, vqc_val_scores)
    vqc_metrics = evaluate_predictions(y_test, vqc_test_scores, vqc_thresh)

    df_comp = pd.DataFrame([lr_metrics, vqc_metrics], index=["Logistic Regression", "VQC"])
    print("Comparație pe Setul de Test ---")
    print(df_comp.round(4))
    return df_comp, vqc_val_scores, vqc_test_scores, vqc_thresh


def run_multi_seed_evaluation(
    df: pd.DataFrame,
    seeds: list = SEEDS,
    n_qubits: int = N_QUBITS,
    model=None,
    init=None,
    epochs: int = EPOCHS,
    vary_split: bool = False,
):
    """
    Rulează evaluarea pe mai multe seed-uri și raportează incertitudinea metricilor.

    Cu `vary_split=False`, seturile de validare și test sunt comune tuturor rulărilor,
    ceea ce izolează variația produsă de undersampling, PCA și inițializarea VQC.
    Cu `vary_split=True`, seed-ul schimbă și împărțirea stratificată, pentru o
    estimare mai largă a variației experimentului.
    """
    if not seeds:
        raise ValueError("seeds trebuie să conțină cel puțin un seed.")

    fixed_split = split_dataset(df, seed=SEED) if not vary_split else None
    rows = []

    for s in seeds:
        split = split_dataset(df, seed=s) if vary_split else fixed_split
        X_train, X_val, X_test, y_train, y_val, y_test = split
        X_b, y_b = undersample(X_train, y_train, seed=s)
        enc = AngleEncoder(n_qubits, s).fit(X_b)
        Z_b, Z_v, Z_t = enc.transform(X_b), enc.transform(X_val), enc.transform(X_test)

        w, _ = train_vqc(Z_b, y_b, Z_v, y_val, seed=s, model=model, init=init, epochs=epochs, verbose=False)
        val_scores = predict(Z_v, w, model=model)
        test_scores = predict(Z_t, w, model=model)
        thresh = best_f1_threshold(y_val, val_scores)

        metrics = evaluate_predictions(y_test, test_scores, thresh)
        metrics["seed"] = s
        metrics["best_validation_AUPRC"] = float(
            average_precision_score(y_val, val_scores)
        )
        rows.append(metrics)
        print(f"Seed {s} -> Test AUPRC: {metrics['AUPRC']:.4f} | F1: {metrics['F1']:.4f} | MCC: {metrics['MCC']:.4f}")

    df_seeds = pd.DataFrame(rows).set_index("seed")
    metric_columns = [
        "AUPRC",
        "AUROC",
        "F1",
        "MCC",
        "Precision",
        "Recall",
        "Threshold",
    ]
    summary = df_seeds[metric_columns].agg(["mean", "std", "count"]).T
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary["ci95_low"] = summary["mean"] - 1.96 * summary["sem"]
    summary["ci95_high"] = summary["mean"] + 1.96 * summary["sem"]
    print(
        "Statistici multi-seed "
        f"({'split comun' if not vary_split else 'split variabil'}):"
    )
    print(summary.round(4))
    df_seeds.attrs["summary"] = summary
    return df_seeds


# ==============================================================================
# 6. COSTUL PE HARDWARE CUANTIC REAL & SIMULAREA ZGOMOTULUI
# ==============================================================================
def compute_hardware_cost_ledger(
    n_train_examples: int,
    n_val_examples: int,
    n_params: int = (ANSATZ_REPS + 1) * N_QUBITS * 2,
    epochs: int = EPOCHS,
    shots_per_exec: int = SHOTS_PER_EXECUTION,
):
    """Calculează numărul total de execuții de circuit și shot-uri necesare pe un QPU."""
    execs_per_train_example = 1 + 2 * n_params
    train_execs_per_epoch = n_train_examples * execs_per_train_example
    val_execs_per_epoch = n_val_examples
    total_execs_per_epoch = train_execs_per_epoch + val_execs_per_epoch
    total_execs = epochs * total_execs_per_epoch
    total_shots = total_execs * shots_per_exec

    ledger = {
        "trainable_parameters": n_params,
        "execs_per_train_example": execs_per_train_example,
        "train_execs_per_epoch": train_execs_per_epoch,
        "val_execs_per_epoch": val_execs_per_epoch,
        "total_execs": total_execs,
        "total_shots": total_shots,
    }
    print("Buget de Execuție Hardware ---")
    for k, v in ledger.items():
        print(f"  {k:28s}: {v:,}")
    return ledger


def make_noisy_model(p_depol: float, n_qubits: int = N_QUBITS, circuit_body_fn=None):
    """
    Construiește un QNode pe `default.mixed` care inserează un canal de depolarizare
    de probabilitate `p_depol` după fiecare poartă nativă.
    """
    noisy_dev = qml.device("default.mixed", wires=n_qubits)

    def default_vqc(x, weights):
        feature_map(x, n_qubits=n_qubits)
        ansatz(weights, n_qubits=n_qubits)
        return qml.expval(qml.PauliZ(0))

    target_fn = circuit_body_fn or default_vqc
    decomp_fn = qml.transforms.decompose(target_fn, gate_set=NATIVE_GATES)
    noisy_fn = qml.transforms.insert(decomp_fn, qml.DepolarizingChannel, p_depol, position="all")
    noisy_qnode = qml.QNode(noisy_fn, noisy_dev, interface="torch", diff_method="backprop")

    def noisy_fraud_prob(x, weights):
        return (1 - noisy_qnode(x, weights)) / 2

    return noisy_fraud_prob


def evaluate_noise_robustness(
    data: dict,
    weights: torch.Tensor,
    clean_test_scores: np.ndarray,
    clean_threshold: float,
    noise_levels: list = NOISE_LEVELS,
    max_eval_samples: int = 5000,
    circuit_body_fn=None,
):
    """Evaluează impactul zgomotului de depolarizare asupra scorurilor, rangurilor și F1."""
    print("Studiu de Robustețe la Zgomot ---")
    Z_val, y_val = data["Z_val"][:max_eval_samples], data["y_val"][:max_eval_samples]
    Z_test, y_test = data["Z_test"][:max_eval_samples], data["y_test"][:max_eval_samples]
    clean_sub = clean_test_scores[:max_eval_samples]

    rows = []
    for p_noise in noise_levels:
        t0 = time.time()
        noisy_model = make_noisy_model(p_noise, circuit_body_fn=circuit_body_fn)
        noisy_val_scores = predict(Z_val, weights, model=noisy_model, chunk=1000)
        noisy_test_scores = predict(Z_test, weights, model=noisy_model, chunk=1000)

        rho, _ = spearmanr(clean_sub, noisy_test_scores)
        auprc = average_precision_score(y_test, noisy_test_scores)

        tp_old, fp_old, fn_old, _ = confusion_counts(y_test, (noisy_test_scores >= clean_threshold).astype(int))
        _, _, f1_old_thresh = precision_recall_f1(tp_old, fp_old, fn_old)

        new_thresh = best_f1_threshold(y_val, noisy_val_scores)
        tp_new, fp_new, fn_new, _ = confusion_counts(y_test, (noisy_test_scores >= new_thresh).astype(int))
        _, _, f1_new_thresh = precision_recall_f1(tp_new, fp_new, fn_new)

        rows.append({
            "noise_p": p_noise,
            "score_min": noisy_test_scores.min(),
            "score_max": noisy_test_scores.max(),
            "spearman_rho": rho,
            "AUPRC": auprc,
            "F1 (old threshold)": f1_old_thresh,
            "F1 (recalibrated)": f1_new_thresh,
            "new_threshold": new_thresh,
            "time_s": time.time() - t0,
        })

    df_noise = pd.DataFrame(rows).set_index("noise_p")
    print(df_noise.round(4))
    return df_noise


# ==============================================================================
# 7. FUNCȚII UTILE DE VIZUALIZARE (PLOTTING)
# ==============================================================================
def plot_training_history(history: pd.DataFrame):
    """Afișează evoluția funcției de cost și a AUPRC pe validare în timpul antrenării."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(history["epoch"], history["train loss"], marker="o", markersize=3, color=LEGIT_COLOR)
    axes[0].set(xlabel="Epoch", ylabel="Train BCE Loss", title="Training Loss")
    axes[1].plot(history["epoch"], history["validation AUPRC"], marker="o", markersize=3, color=FRAUD_COLOR)
    axes[1].set(xlabel="Epoch", ylabel="Validation AUPRC", title="Validation AUPRC")
    plt.tight_layout()
    plt.show()


# ==============================================================================
# 8. ȘABLON MODULAR PENTRU EXPERIMENTE (TASK 2 PLAYGROUND)
# ==============================================================================
class CustomVQCExperiment:
    """
    Clasă-șablon pentru Task 2:
    Permite configurarea rapidă a arhitecturii (tipul de encoding, tipul de ansatz,
    numărul de qubiți, straturi, rata de învățare) pentru optimizarea AUPRC și a
    rezistenței la zgomot.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        encoding_type: str = "angle",       # "zz", "iqp", "angle"
        ansatz_type: str = "strongly",      # "efficient_su2", "strongly", "basic"
        feature_map_reps: int = 1,
        ansatz_reps: int = 2,
        lr: float = 0.05,
        epochs: int = 25,
        seed: int = SEED,
    ):
        self.n_qubits = n_qubits
        self.encoding_type = encoding_type
        self.ansatz_type = ansatz_type
        self.feature_map_reps = feature_map_reps
        self.ansatz_reps = ansatz_reps
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.dev = qml.device("default.qubit", wires=n_qubits)
        self.qnode = qml.QNode(self._circuit, self.dev, interface="torch", diff_method="backprop")

    def _encode(self, x):
        if self.encoding_type == "zz":
            feature_map(x, n_qubits=self.n_qubits, reps=self.feature_map_reps)
        elif self.encoding_type == "iqp":
            qml.IQPEmbedding(x, wires=range(self.n_qubits), n_repeats=self.feature_map_reps)
        elif self.encoding_type == "angle":
            for _ in range(self.feature_map_reps):
                qml.AngleEmbedding(x, wires=range(self.n_qubits), rotation="Y")
        else:
            raise ValueError(f"Encoding necunoscut: {self.encoding_type}")

    def _ansatz(self, weights):
        if self.ansatz_type == "efficient_su2":
            ansatz(weights, n_qubits=self.n_qubits, reps=self.ansatz_reps)
        elif self.ansatz_type == "strongly":
            qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
        elif self.ansatz_type == "basic":
            qml.BasicEntanglerLayers(weights, wires=range(self.n_qubits))
        else:
            raise ValueError(f"Ansatz necunoscut: {self.ansatz_type}")

    def _circuit(self, x, weights):
        self._encode(x)
        self._ansatz(weights)
        return qml.expval(qml.PauliZ(0))

    def init_weights(self, seed: int = None) -> torch.nn.Parameter:
        seed = self.seed if seed is None else seed
        gen = torch.Generator().manual_seed(seed)
        if self.ansatz_type == "efficient_su2":
            shape = (self.ansatz_reps + 1, self.n_qubits, 2)
        elif self.ansatz_type == "strongly":
            shape = qml.StronglyEntanglingLayers.shape(n_layers=self.ansatz_reps, n_wires=self.n_qubits)
        elif self.ansatz_type == "basic":
            shape = qml.BasicEntanglerLayers.shape(n_layers=self.ansatz_reps, n_wires=self.n_qubits)
        else:
            raise ValueError(f"Ansatz necunoscut: {self.ansatz_type}")
        # Inițializare cu unghiuri mici (aproape de identitate) pentru stabilitate la antrenare
        return torch.nn.Parameter(0.1 * torch.randn(*shape, generator=gen, dtype=torch.float64))

    def model_prob(self, x, weights):
        return (1 - self.qnode(x, weights)) / 2

    def inspect_resources(self):
        dummy_x = torch.zeros(self.n_qubits, dtype=torch.float64)
        dummy_w = self.init_weights()
        counts = gate_counts(lambda x, w: (self._encode(x), self._ansatz(w)), dummy_x, dummy_w, n_qubits=self.n_qubits)
        print(f"[Experiment {self.encoding_type} + {self.ansatz_type}] Porți native: {dict(counts)} | Parametri: {dummy_w.numel()}")
        return counts

    def run(self, data: dict, verbose: bool = True):
        """Antrenează și evaluează direct arhitectura custom pe datele pregătite."""
        self.inspect_resources()
        best_w, hist = train_vqc(
            data["Z_bal"],
            data["y_bal"],
            data["Z_val"],
            data["y_val"],
            seed=self.seed,
            model=self.model_prob,
            init=self.init_weights,
            epochs=self.epochs,
            lr=self.lr,
            verbose=verbose,
        )
        df_comp, val_s, test_s, thresh = compare_with_classical_baseline(data, best_w, model=self.model_prob)
        return best_w, hist, df_comp, val_s, test_s, thresh


# ==============================================================================
# 9. EXECUȚIA PRINCIPALĂ
# ==============================================================================
def main():
    set_seed(SEED)
    print(f"Mediu: pennylane {qml.__version__} | torch {torch.__version__}")

    # 1. Încărcare și preprocesare date
    df = load_dataset(sample_fraction=SAMPLE_FRACTION)
    data = prepare_data(df, n_qubits=N_QUBITS, seed=SEED)

    # 2. Calculul costului pe hardware pentru arhitectura de bază
    compute_hardware_cost_ledger(
        n_train_examples=len(data["y_bal"]),
        n_val_examples=len(data["y_val"]),
    )

    # 3. Antrenare VQC Baseline
    print("--- Antrenare VQC Baseline ---")
    best_weights, history = train_vqc(
        data["Z_bal"],
        data["y_bal"],
        data["Z_val"],
        data["y_val"],
        seed=SEED,
        epochs=EPOCHS,
        verbose=True,
    )

    # 4. Evaluare pe setul de test și comparație cu Regresia Logistică
    df_comp, val_scores, test_scores, best_thresh = compare_with_classical_baseline(data, best_weights)

    # 5. Opțiuni suplimentare pentru experimente (decomentează după nevoie):
    # plot_training_history(history)
    # evaluate_noise_robustness(data, best_weights, test_scores, best_thresh, max_eval_samples=2000)
    # multi_seed_results = run_multi_seed_evaluation(df, seeds=SEEDS, vary_split=False)
    # Pentru o estimare care include și variația împărțirii datelor:
    # multi_seed_results = run_multi_seed_evaluation(df, seeds=SEEDS, vary_split=True)

    # Exemplu de rulare a unui experiment Task 2:
    # exp = CustomVQCExperiment(n_qubits=N_QUBITS, encoding_type="angle", ansatz_type="strongly", ansatz_reps=2)
    # exp.run(data, verbose=True)


if __name__ == "__main__":
    main()