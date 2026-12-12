"""Quantum circuit verification tests: gate counts, noise locations, analytical identity, and zero dead params."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
qml = pytest.importorskip("pennylane")

import lightcone_vqc_multilayer as lc2  # noqa: E402
import lightcone_vqc_one_level as lc1  # noqa: E402
from baseline_vqc import BaselineVQC  # noqa: E402


def test_noise_location_reduction_baseline_vs_lightcone() -> None:
    x0 = torch.tensor([0.4, 1.1, 2.0, 0.7], dtype=torch.float64)

    base_model = BaselineVQC()
    base_locs = base_model.noise_locations(x0, base_model.initialize(42).detach().cpu())
    lc1_locs = lc1.noise_locations(lc1.lightcone_vqc, x0, lc1.init_lightcone_weights(42).detach().cpu())
    lc2_locs = lc2.noise_locations(lc2.lightcone_vqc, x0, lc2.init_lightcone_weights(42).detach().cpu())

    assert base_locs == 126
    assert lc2_locs == 20
    assert lc1_locs == 10
    assert lc1_locs < lc2_locs < base_locs


def test_one_layer_lightcone_matches_exact_product_of_cosines_identity() -> None:
    """For REUPLOAD_LAYERS=1, CNOT tree maps Z0 -> Z3 Z2 Z1 Z0, so <Z0> = prod_i cos(w[0,i,0]*x_i + w[0,i,1])."""
    x = torch.tensor([0.5, 1.2, 2.1, 0.8], dtype=torch.float64)
    w = lc1.init_lightcone_weights(0).detach().cpu()

    dev = qml.device("default.qubit", wires=4)
    qnode = qml.QNode(lc1.lightcone_vqc, dev, interface="torch")
    simulated = float(qnode(x, w).item())

    angles = w[0, :, 0] * x + w[0, :, 1]
    analytical = float(torch.prod(torch.cos(angles)).item())

    assert math.isclose(simulated, analytical, abs_tol=1e-10)


def test_lightcone_circuits_have_zero_dead_parameters() -> None:
    """Every trainable weight in both 1-layer (8p) and 2-layer (16p) Light-Cone must have a non-zero gradient."""
    x = torch.tensor([[0.6, 1.3, 2.2, 0.9], [2.4, 0.4, 1.1, 1.8]], dtype=torch.float64)
    y = torch.tensor([1.0, 0.0], dtype=torch.float64)

    for mod, expected_params in [(lc1, 8), (lc2, 16)]:
        dev = qml.device("default.qubit", wires=4)
        qn = qml.QNode(mod.lightcone_vqc, dev, interface="torch", diff_method="backprop")
        w = torch.nn.Parameter(mod.init_lightcone_weights(3).detach().cpu().clone())
        probs = mod.rescaled_readout(qn(x, w))
        loss = torch.nn.BCELoss()(probs, y)
        loss.backward()

        assert w.numel() == expected_params
        assert w.grad is not None
        assert torch.all(torch.abs(w.grad) > 1e-8), f"Found dead parameter(s): {w.grad}"


def test_rescaled_readout_monotonicity_and_bounds() -> None:
    expvals = np.linspace(-1.0, 1.0, 21)
    scores = lc1.rescaled_readout(expvals, alpha=3.0)
    assert np.all((scores > 0.0) & (scores < 1.0))
    # Strictly decreasing in <Z0> (since p(fraud) = sigmoid(-alpha * <Z0>))
    assert np.all(np.diff(scores) < 0.0)


def test_exact_depolarizing_noise_contracts_expectation_toward_zero() -> None:
    x = torch.tensor([0.3, 0.7, 1.1, 0.5], dtype=torch.float64)
    w = lc1.init_lightcone_weights(1).detach().cpu()

    q_clean = lc1.noisy_qnode(lc1.lightcone_vqc, p=0.0, shots=None)
    q_noisy = lc1.noisy_qnode(lc1.lightcone_vqc, p=0.05, shots=None)

    z_clean = float(q_clean(x, w).item())
    z_noisy = float(q_noisy(x, w).item())

    assert abs(z_noisy) < abs(z_clean)
    assert math.copysign(1.0, z_noisy) == math.copysign(1.0, z_clean)
