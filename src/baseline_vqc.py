from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pennylane as qml
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def resolve_torch_device() -> torch.device:
    """Device that holds the circuit state. Matches the notebook."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        return torch.device("cuda")
    return torch.device("cpu")


TORCH_DEVICE = resolve_torch_device()
NATIVE_GATES = {"RX", "RY", "RZ", "Rot", "Hadamard", "CNOT", "CZ"}


@dataclass(frozen=True)
class VQCConfig:
    n_qubits: int = 4
    feature_map_reps: int = 2
    ansatz_reps: int = 3
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.05
    predict_chunk: int = 20000
    noisy_chunk: int = 8192 if TORCH_DEVICE.type == "cuda" else 2000
    noise_levels: tuple[float, ...] = (0.001, 0.01, 0.05)
    native_gates: frozenset[str] = field(default_factory=lambda: frozenset(NATIVE_GATES))

    @property
    def weight_shape(self) -> tuple[int, int, int]:
        return (self.ansatz_reps + 1, self.n_qubits, 2)

    @property
    def n_parameters(self) -> int:
        layers, qubits, angles = self.weight_shape
        return layers * qubits * angles


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_quantum(array, dtype=torch.float64) -> torch.Tensor:
    return torch.as_tensor(array, dtype=dtype, device=TORCH_DEVICE)


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


@contextmanager
def quantum_runtime():
    previous_device = torch.get_default_device()
    previous_dtype = torch.get_default_dtype()
    torch.set_default_device(TORCH_DEVICE)
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_device(previous_device)
        torch.set_default_dtype(previous_dtype)


def score_circuit(qnode, features, weights, readout, chunk: int) -> np.ndarray:
    features_t = as_quantum(features)
    weights_t = weights.to(TORCH_DEVICE)
    with quantum_runtime(), torch.no_grad():
        pieces = []
        for start in range(0, len(features_t), chunk):
            values = qnode(features_t[start : start + chunk], weights_t)
            if isinstance(values, (tuple, list)):
                values = torch.stack(list(values))
            pieces.append(readout(values).reshape(-1))
        return to_numpy(torch.cat(pieces))


class AngleEncoder:
   
    raw_columns = ["Time", "Amount"]

    def __init__(self, n_components: int, seed: int):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.angles = MinMaxScaler(feature_range=(0, np.pi))

    def _scaled(self, frame: pd.DataFrame) -> np.ndarray:
        out = frame.copy()
        out[self.raw_columns] = self.scaler.transform(frame[self.raw_columns])
        return out.to_numpy()

    def fit(self, frame: pd.DataFrame) -> AngleEncoder:
        self.scaler.fit(frame[self.raw_columns])
        pca_output = self.pca.fit_transform(self._scaled(frame))
        self.angles.fit(pca_output)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        projected = self.pca.transform(self._scaled(frame))
        return np.clip(self.angles.transform(projected), 0, np.pi)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)


class ZZFeatureMap:
    def __init__(self, n_qubits: int, reps: int):
        self.n_qubits = n_qubits
        self.reps = reps

    def __call__(self, x) -> None:
        """Apply the map. ``x`` has shape ``(..., n_qubits)`` and entries in ``[0, π]``."""
        for _ in range(self.reps):
            for i in range(self.n_qubits):
                qml.Hadamard(wires=i)
                qml.RZ(2 * x[..., i], wires=i)
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    phi = 2 * (np.pi - x[..., i]) * (np.pi - x[..., j])
                    qml.CNOT(wires=[i, j])
                    qml.RZ(phi, wires=j)
                    qml.CNOT(wires=[i, j])


class EfficientSU2Ansatz:
    def __init__(self, n_qubits: int, reps: int):
        self.n_qubits = n_qubits
        self.reps = reps

    @property
    def weight_shape(self) -> tuple[int, int, int]:
        return (self.reps + 1, self.n_qubits, 2)

    def __call__(self, weights) -> None:
        for layer in range(self.reps + 1):
            for i in range(self.n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            if layer < self.reps:
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])


class BaselineVQC:
    def __init__(self, config: VQCConfig | None = None):
        self.config = config or VQCConfig()
        self.feature_map = ZZFeatureMap(self.config.n_qubits, self.config.feature_map_reps)
        self.ansatz = EfficientSU2Ansatz(self.config.n_qubits, self.config.ansatz_reps)
        self.device = qml.device("default.qubit", wires=self.config.n_qubits)
        self.qnode = qml.QNode(self.circuit, self.device, interface="torch", diff_method="backprop")
        self.weights: torch.nn.Parameter | None = None

    def circuit(self, x, weights):
        self.feature_map(x)
        self.ansatz(weights)
        return qml.expval(qml.PauliZ(0))

    @staticmethod
    def expectation_to_probability(expectation):
        return (1 - expectation) / 2

    def fraud_probability(self, x, weights):
        return self.expectation_to_probability(self.qnode(x, weights))

    def initialize(self, seed: int) -> torch.nn.Parameter:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        values = 2 * np.pi * torch.rand(
            *self.config.weight_shape, generator=generator, dtype=torch.float64, device="cpu"
        )
        return torch.nn.Parameter(values.to(torch.get_default_device()))

    def predict(self, features, weights=None, chunk: int | None = None) -> np.ndarray:
        weights = self._require_weights(weights)
        if chunk is None:
            chunk = self.config.predict_chunk
        features_t = as_quantum(features)
        weights_t = weights.to(TORCH_DEVICE)
        with quantum_runtime(), torch.no_grad():
            scores = torch.cat(
                [
                    self.fraud_probability(features_t[start : start + chunk], weights_t).reshape(-1)
                    for start in range(0, len(features_t), chunk)
                ]
            )
        return to_numpy(scores)

    def fit(
        self,
        features_train,
        labels_train,
        features_valid,
        labels_valid,
        seed: int,
        epochs: int | None = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        if epochs is None:
            epochs = self.config.epochs
        set_seed(seed)
        with quantum_runtime():
            weights = self.initialize(seed)
            if weights.device != TORCH_DEVICE:
                weights = torch.nn.Parameter(weights.detach().to(TORCH_DEVICE))
            optimizer = torch.optim.Adam([weights], lr=self.config.learning_rate)
            loss_fn = torch.nn.BCELoss()
            features_t = as_quantum(features_train)
            labels_t = as_quantum(labels_train)
            history: list[dict] = []
            best_ap = -1.0
            best_weights = None
            for epoch in range(1, epochs + 1):
                order = torch.randperm(len(features_t))
                losses = []
                for start in range(0, len(features_t), self.config.batch_size):
                    idx = order[start : start + self.config.batch_size]
                    optimizer.zero_grad()
                    loss = loss_fn(self.fraud_probability(features_t[idx], weights), labels_t[idx])
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
                val_ap = average_precision_score(labels_valid, self.predict(features_valid, weights))
                history.append(
                    {"epoch": epoch, "train loss": float(np.mean(losses)), "validation AUPRC": val_ap}
                )
                if val_ap > best_ap:
                    best_ap = val_ap
                    best_weights = weights.detach().clone()
                if verbose:
                    print(
                        f"epoch {epoch:2d}   train loss {np.mean(losses):.4f}"
                        f"   validation AUPRC {val_ap:.3f}"
                    )
        self.weights = torch.nn.Parameter(best_weights.detach().to("cpu"))
        return pd.DataFrame(history)

    def noisy_qnode(self, probability: float):
        noisy_device = qml.noise.insert(
            qml.device("default.mixed", wires=self.config.n_qubits),
            qml.DepolarizingChannel,
            probability,
            position="all",
        )
        qnode = qml.QNode(self.circuit, noisy_device, interface="torch", diff_method="backprop")
        return qml.transforms.decompose(qnode, gate_set=set(self.config.native_gates))

    def predict_noisy(self, features, probability: float, weights=None, chunk: int | None = None) -> np.ndarray:
        weights = self._require_weights(weights)
        if chunk is None:
            chunk = self.config.noisy_chunk
        return score_circuit(
            self.noisy_qnode(probability),
            features,
            weights,
            self.expectation_to_probability,
            chunk,
        )

    def noise_locations(self, features=None, weights=None) -> int:
        if features is None:
            features = torch.zeros(self.config.n_qubits, dtype=torch.float64)
        if weights is None:
            weights = torch.zeros(self.config.weight_shape, dtype=torch.float64)
        qnode = qml.transforms.decompose(
            qml.QNode(self.circuit, qml.device("default.qubit", wires=self.config.n_qubits)),
            gate_set=set(self.config.native_gates),
        )
        resources = qml.specs(qnode)(features, weights)["resources"]
        return sum(size * count for size, count in resources.gate_sizes.items())

    def specs(self, features=None, weights=None) -> dict:
        if features is None:
            features = torch.zeros(self.config.n_qubits, dtype=torch.float64)
        if weights is None:
            weights = torch.zeros(self.config.weight_shape, dtype=torch.float64)
        return qml.specs(self.qnode)(features, weights)

    def _require_weights(self, weights) -> torch.Tensor:
        if weights is None:
            weights = self.weights
        if weights is None:
            raise RuntimeError("No weights yet. Call initialize or fit, or pass weights explicitly.")
        return weights


if __name__ == "__main__":
    model = BaselineVQC()
    print(f"parameters: {model.config.n_parameters}   weight shape: {model.config.weight_shape}")
    print(f"noise locations: {model.noise_locations()}")
    resources = model.specs()["resources"]
    print(f"gates: {resources.num_gates}   depth: {resources.depth}   gate types: {dict(resources.gate_types)}")
