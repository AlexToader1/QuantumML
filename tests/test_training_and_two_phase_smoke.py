"""Fast synthetic end-to-end smoke tests for GA pre-initialization, Adam fine-tuning, and TwoPhaseVQC."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("pennylane")

import lightcone_vqc_one_level as lc1  # noqa: E402
from baseline_vqc import VQCConfig  # noqa: E402
from two_phase_vqc import FEATURE_COLUMNS, TwoPhaseConfig, TwoPhaseVQC  # noqa: E402


def _synthetic_angles(n_train: int = 24, n_val: int = 30, n_test: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    half = n_train // 2
    Z_tr = np.vstack([rng.uniform(0.1, 1.2, (half, 4)), rng.uniform(1.8, 3.0, (half, 4))])
    y_tr = np.array([0] * half + [1] * half, dtype=int)

    Z_va = np.vstack([rng.uniform(0.1, 1.2, (n_val - 5, 4)), rng.uniform(1.8, 3.0, (5, 4))])
    y_va = np.array([0] * (n_val - 5) + [1] * 5, dtype=int)

    Z_te = np.vstack([rng.uniform(0.1, 1.2, (n_test - 5, 4)), rng.uniform(1.8, 3.0, (5, 4))])
    y_te = np.array([0] * (n_test - 5) + [1] * 5, dtype=int)
    return Z_tr, y_tr, Z_va, y_va, Z_te, y_te


def test_lightcone_ga_plus_adam_and_noise_eval_smoke() -> None:
    Z_tr, y_tr, Z_va, y_va, Z_te, y_te = _synthetic_angles()

    ga_w = lc1.genetic_initialize_vqc(
        Z_tr,
        y_tr,
        seed=0,
        model=lc1.lc_fraud_probability,
        init=lc1.init_lightcone_weights,
        population_size=4,
        generations=2,
        elite_count=2,
        Z_valid=Z_va,
        y_valid=y_va,
        verbose=False,
    )
    assert tuple(ga_w.shape) == (1, 4, 2)

    trained_w, history = lc1.train_vqc(
        Z_tr,
        y_tr,
        Z_va,
        y_va,
        seed=0,
        model=lc1.lc_fraud_probability,
        init=lc1.init_lightcone_weights,
        epochs=2,
        batch_size=8,
        initial_weights=ga_w,
        circuit_body_fn=lc1.lightcone_vqc,
        verbose=False,
    )
    assert len(history) == 2
    assert tuple(trained_w.shape) == (1, 4, 2)

    noise_df = lc1.evaluate_under_noise(
        lc1.lightcone_vqc,
        trained_w,
        Z_va,
        y_va,
        Z_te,
        y_te,
        readout=lc1.rescaled_readout,
        levels=[0.01],
        shots=None,
    )
    assert list(noise_df.index) == [0.0, 0.01]
    assert 0.0 <= float(noise_df.loc[0.01, "AUPRC"]) <= 1.0


def test_two_phase_vqc_smoke() -> None:
    rng = np.random.default_rng(42)
    X_tr = pd.DataFrame(
        np.vstack([rng.normal(0.0, 1.0, (12, 30)), rng.normal(2.0, 1.0, (12, 30))]),
        columns=FEATURE_COLUMNS,
    )
    y_tr = np.array([0] * 12 + [1] * 12, dtype=int)
    X_va = pd.DataFrame(
        np.vstack([rng.normal(0.0, 1.0, (15, 30)), rng.normal(2.0, 1.0, (5, 30))]),
        columns=FEATURE_COLUMNS,
    )
    y_va = np.array([0] * 15 + [1] * 5, dtype=int)

    cfg = TwoPhaseConfig(
        vqc=VQCConfig(feature_map_reps=1, ansatz_reps=1, epochs=2, batch_size=8),
        mlp_epochs=3,
    )
    model = TwoPhaseVQC(cfg)
    phase1_hist, phase2_hist = model.fit(X_tr, y_tr, X_va, y_va, seed=0, verbose=False)

    assert len(phase1_hist) == 3
    assert len(phase2_hist) == 2

    angles = model.encode(X_va)
    assert angles.shape == (20, 4)
    assert np.all(angles >= 0.0) and np.all(angles <= np.pi)

    preds = model.predict(X_va)
    assert preds.shape == (20,)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
