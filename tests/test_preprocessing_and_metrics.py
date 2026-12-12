"""Unit tests for Task 2 preprocessing, undersampling, thresholding, and evaluation metrics."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("torch")
pytest.importorskip("pennylane")

from lightcone_vqc_one_level import (  # noqa: E402
    AngleEncoder,
    best_f1_threshold,
    evaluate_predictions,
    stratified_subset,
    undersample,
)


def _synthetic_transactions(n_legit: int = 200, n_fraud: int = 20, seed: int = 7) -> tuple:
    rng = np.random.default_rng(seed)
    cols = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
    X_legit = rng.normal(0.0, 1.0, size=(n_legit, 30))
    X_fraud = rng.normal(1.5, 1.0, size=(n_fraud, 30))
    X = np.vstack([X_legit, X_fraud])
    X[:, 0] = rng.uniform(0, 172800, size=len(X))  # Time
    X[:, -1] = np.abs(rng.normal(88.0, 120.0, size=len(X)))  # Amount
    y = np.array([0] * n_legit + [1] * n_fraud, dtype=int)
    return pd.DataFrame(X, columns=cols), y


def test_undersample_creates_exact_balanced_dataset_and_is_deterministic() -> None:
    df, y = _synthetic_transactions(n_legit=200, n_fraud=18)
    X1, y1 = undersample(df, y, seed=42, ratio=1)
    X2, y2 = undersample(df, y, seed=42, ratio=1)

    assert len(y1) == 36
    assert int((y1 == 1).sum()) == 18
    assert int((y1 == 0).sum()) == 18
    assert np.array_equal(y1, y2)
    assert X1.index.equals(X2.index)


def test_angle_encoder_maps_and_clips_strictly_into_zero_pi() -> None:
    df, _ = _synthetic_transactions(n_legit=120, n_fraud=20, seed=11)
    train_df = df.iloc[:100]
    outlier_df = df.iloc[100:].copy()
    outlier_df.iloc[0, :] = 100.0  # force extreme out-of-range test values

    enc = AngleEncoder(n_components=4, seed=42).fit(train_df)
    Z_train = enc.transform(train_df)
    Z_out = enc.transform(outlier_df)

    assert Z_train.shape == (100, 4)
    assert Z_out.shape == (40, 4)
    assert np.all(Z_train >= 0.0) and np.all(Z_train <= np.pi + 1e-12)
    assert np.all(Z_out >= 0.0) and np.all(Z_out <= np.pi + 1e-12)


def test_stratified_subset_preserves_class_ratio() -> None:
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, np.pi, size=(1000, 4))
    y = np.array([0] * 950 + [1] * 50)
    Z_sub, y_sub = stratified_subset(Z, y, max_samples=200, seed=42)
    assert len(Z_sub) == 200
    assert int((y_sub == 1).sum()) == 10


def test_threshold_selection_and_evaluation_metrics() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.70, 0.80, 0.90, 0.95])

    thr = best_f1_threshold(y_true, scores)
    assert 0.30 < thr <= 0.70

    metrics = evaluate_predictions(y_true, scores, thr)
    assert math.isclose(metrics["AUPRC"], 1.0, abs_tol=1e-9)
    assert math.isclose(metrics["AUROC"], 1.0, abs_tol=1e-9)
    assert math.isclose(metrics["F1"], 1.0, abs_tol=1e-9)
    assert math.isclose(metrics["MCC"], 1.0, abs_tol=1e-9)
    assert metrics["TP"] == 4 and metrics["FP"] == 0 and metrics["FN"] == 0 and metrics["TN"] == 6
