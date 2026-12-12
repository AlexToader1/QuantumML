from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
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
)
from sklearn.model_selection import train_test_split

from baseline_vqc import AngleEncoder, BaselineVQC
from two_phase_vqc import FEATURE_COLUMNS, TwoPhaseVQC, load_transactions, undersample

SPLIT_SEED = 42
SEEDS = (0, 1, 2, 3, 4)
NOISE_LEVELS = (0.001, 0.01, 0.05)
HEADLINE_LEVELS = (0.01, 0.05)
SHOTS_PER_EXECUTION = 1024
RESULTS_DIR = Path("results")
RUNS_PATH = RESULTS_DIR / "task2_runs.csv"
LEDGER_PATH = RESULTS_DIR / "task2_ledger.csv"


def choose_threshold(y_true, scores) -> float:
    """Threshold that maximises F1 on the validation scores. Never uses the test set."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, scores, threshold) -> dict:
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "AUPRC": average_precision_score(y_true, scores),
        "AUROC": roc_auc_score(y_true, scores),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "F1": f1_score(y_true, predicted, zero_division=0),
        "MCC": matthews_corrcoef(y_true, predicted),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def fixed_split(frame: pd.DataFrame, seed: int = SPLIT_SEED):
    """Notebook split. Balancing is left to the seed loop."""
    features = frame.loc[:, FEATURE_COLUMNS]
    labels = frame["Class"].to_numpy()
    x_trval, x_test, y_trval, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=seed
    )
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_trval, y_trval, test_size=0.25, stratify=y_trval, random_state=seed
    )
    return x_train, y_train, x_valid, y_valid, x_test, y_test


def evaluate_under_noise(model: BaselineVQC, weights, angles_valid, angles_test, y_valid, y_test) -> pd.DataFrame:
    """Notebook protocol: threshold from validation at the same noise level as the test scores."""
    clean_valid = model.predict(angles_valid, weights)
    clean_test = model.predict(angles_test, weights)
    rows = []
    for probability in (0.0, *NOISE_LEVELS):
        if probability == 0.0:
            valid_scores, test_scores = clean_valid, clean_test
        else:
            valid_scores = model.predict_noisy(angles_valid, probability, weights)
            test_scores = model.predict_noisy(angles_test, probability, weights)
        threshold = choose_threshold(y_valid, valid_scores)
        rows.append(
            {
                "p": probability,
                **evaluate(y_test, test_scores, threshold),
                "Spearman rho": float(spearmanr(clean_test, test_scores).statistic),
                "threshold": threshold,
            }
        )
    return pd.DataFrame(rows)


def cost_ledger(n_train: int, n_valid: int, n_test: int, n_parameters: int, epochs: int) -> dict:
    """Part 8 ledger: one circuit execution plus two shifted executions per parameter."""
    executions_per_sample = 1 + 2 * n_parameters
    training = epochs * n_train * executions_per_sample
    validation = epochs * n_valid
    test = n_test
    executions = training + validation + test
    return {
        "n_parameters": n_parameters,
        "epochs": epochs,
        "executions_per_sample": executions_per_sample,
        "training_executions": training,
        "validation_executions": validation,
        "test_executions": test,
        "circuit_executions": executions,
        "shots": executions * SHOTS_PER_EXECUTION,
    }


def logistic_row(angles_train, y_train, angles_valid, y_valid, angles_test, y_test) -> dict:
    reference = LogisticRegression(max_iter=1000).fit(angles_train, y_train)
    valid_scores = reference.predict_proba(angles_valid)[:, 1]
    test_scores = reference.predict_proba(angles_test)[:, 1]
    threshold = choose_threshold(y_valid, valid_scores)
    return {"p": 0.0, **evaluate(y_test, test_scores, threshold), "Spearman rho": np.nan, "threshold": threshold}


def train_baseline(x_balanced, y_balanced, x_valid, y_valid, x_test, seed: int):
    encoder = AngleEncoder(n_components=4, seed=seed).fit(x_balanced)
    angles = {
        "train": encoder.transform(x_balanced),
        "valid": encoder.transform(x_valid),
        "test": encoder.transform(x_test),
    }
    model = BaselineVQC()
    history = model.fit(angles["train"], y_balanced, angles["valid"], y_valid, seed, verbose=False)
    return model, model.weights, angles, history


def train_two_phase(x_balanced, y_balanced, x_valid, y_valid, x_test, seed: int):
    model = TwoPhaseVQC()
    _, history = model.fit(x_balanced, y_balanced, x_valid, y_valid, seed, verbose=False)
    angles = {
        "train": model.encode(x_balanced),
        "valid": model.encode(x_valid),
        "test": model.encode(x_test),
    }
    return model.vqc, model.vqc.weights, angles, history


TRAINERS = {"baseline": train_baseline, "two_phase": train_two_phase}


def finished_cells(runs: pd.DataFrame) -> set[tuple[str, int]]:
    if runs.empty:
        return set()
    required = {0.0, *NOISE_LEVELS}
    done = set()
    for (model, seed), group in runs[runs["kind"] == "vqc"].groupby(["model", "seed"]):
        if required <= set(group["p"].astype(float)):
            done.add((str(model), int(seed)))
    return done


def append_rows(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_cell(name: str, seed: int, splits) -> None:
    x_train, y_train, x_valid, y_valid, x_test, y_test = splits
    x_balanced, y_balanced = undersample(x_train, y_train, seed)
    print(f"\n{name} seed {seed}: training on {len(y_balanced)} balanced rows", flush=True)
    started = time.time()
    circuit, weights, angles, history = TRAINERS[name](
        x_balanced, y_balanced, x_valid, y_valid, x_test, seed
    )
    print(f"{name} seed {seed}: trained in {time.time() - started:.0f}s", flush=True)

    noise = evaluate_under_noise(circuit, weights, angles["valid"], angles["test"], y_valid, y_test)
    noise.insert(0, "seed", seed)
    noise.insert(0, "kind", "vqc")
    noise.insert(0, "model", name)
    reference = logistic_row(angles["train"], y_balanced, angles["valid"], y_valid, angles["test"], y_test)
    reference.update({"model": name, "kind": "logistic", "seed": seed})
    append_rows(RUNS_PATH, [*noise.to_dict("records"), reference])

    ledger = cost_ledger(
        n_train=len(y_balanced),
        n_valid=len(y_valid),
        n_test=len(y_test),
        n_parameters=circuit.config.n_parameters,
        epochs=circuit.config.epochs,
    )
    ledger.update(
        {
            "model": name,
            "seed": seed,
            "n_train": len(y_balanced),
            "n_valid": len(y_valid),
            "n_test": len(y_test),
            "noise_locations": circuit.noise_locations(torch.tensor(angles["train"][0]), weights.detach().cpu()),
            "best_validation_AUPRC": float(history["validation AUPRC"].max()),
        }
    )
    append_rows(LEDGER_PATH, [ledger])
    for probability in HEADLINE_LEVELS:
        score = float(noise.loc[noise["p"] == probability, "AUPRC"].iloc[0])
        print(f"{name} seed {seed}: test AUPRC at p={probability:.3f} is {score:.3f}", flush=True)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    quantum = runs[runs["kind"] == "vqc"].copy()
    grouped = quantum.groupby(["model", "p"])["AUPRC"].agg(["mean", "std", "count"])
    grouped = grouped.rename(columns={"mean": "AUPRC mean", "std": "AUPRC std", "count": "seeds"})
    return grouped.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train both models over the Task 2 seed grid.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--models", nargs="+", choices=tuple(TRAINERS), default=list(TRAINERS))
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        if not RUNS_PATH.exists():
            raise SystemExit(f"No results at {RUNS_PATH}")
        summary = summarise(pd.read_csv(RUNS_PATH))
        print(summary.round(3).to_string(index=False))
        return

    splits = fixed_split(load_transactions())
    done = finished_cells(pd.read_csv(RUNS_PATH)) if RUNS_PATH.exists() else set()
    for name in args.models:
        for seed in args.seeds:
            if (name, seed) in done:
                print(f"skip {name} seed {seed}: already in {RUNS_PATH}", flush=True)
                continue
            run_cell(name, seed, splits)

    if RUNS_PATH.exists():
        summary = summarise(pd.read_csv(RUNS_PATH))
        print("\nTest AUPRC, mean ± std over finished seeds")
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
