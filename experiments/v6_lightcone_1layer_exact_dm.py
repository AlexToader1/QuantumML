import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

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
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ==============================================================================
# 1. CONFIGURARE GLOBALĂ ȘI HIPERPARAMETRI (VQC + GA + ADAM/ADAMW)
# ==============================================================================
SEED = 42
SAMPLE_FRACTION = 1.0         # Setează < 1.0 (ex. 0.3) pentru teste rapide
N_QUBITS = 4
FEATURE_MAP_REPS = 2
ANSATZ_REPS = 3
REUPLOAD_LAYERS = 1           # One light-cone re-uploading level

EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.05
SHOTS_PER_EXECUTION = 1024
NOISE_LEVELS = [0.005, 0.01, 0.05, 0.1, 0.5]
NATIVE_GATES = {"RX", "RY", "RZ", "Rot", "Hadamard", "CNOT", "CZ"}
SEEDS = [0, 1, 2, 3, 4]

# Hiperparametri Algoritm Genetic (GA Pre-processing)
GA_POPULATION_SIZE = 16
GA_GENERATIONS = 6
GA_MUTATION_STD = 0.25
GA_ELITE_COUNT = 4
GA_VALIDATION_WEIGHT = 0.5
GA_MAX_VALIDATION_SAMPLES = 5000

# Hiperparametri Optimizare Adam / AdamW & Early Stopping
EARLY_STOPPING_PATIENCE = 8
VALIDATION_INTERVAL = 1
MAX_VALIDATION_SAMPLES = 15000
FRAUD_LOSS_WEIGHT = 1.25
ADAMW_WEIGHT_DECAY = 1e-2
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
ADAM_LR_FACTOR = 0.5
ADAM_LR_PATIENCE = 3
ADAM_MIN_LR = 1e-4
ADAM_GRAD_CLIP_NORM = 1.0

# Configurare Hardware (CUDA GPU / CPU)
if torch.cuda.is_available():
    TORCH_DEVICE = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
else:
    TORCH_DEVICE = torch.device("cpu")

PREDICT_CHUNK = 20000
NOISY_CHUNK = 8192 if TORCH_DEVICE.type == "cuda" else 2000


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_quantum(array, dtype=torch.float64):
    return torch.as_tensor(array, dtype=dtype, device=TORCH_DEVICE)


def to_numpy(tensor):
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


# ==============================================================================
# 2. ÎNCĂRCAREA DATELOR, PREPROCESARE ȘI METRICI
# ==============================================================================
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

    def fit(self, frame: pd.DataFrame):
        self.scaler.fit(frame[self.raw_columns])
        pca_output = self.pca.fit_transform(self._scaled(frame))
        self.angles.fit(pca_output)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return np.clip(
            self.angles.transform(self.pca.transform(self._scaled(frame))),
            0.0,
            np.pi,
        )


def undersample(X_part: pd.DataFrame, y_part: np.ndarray, seed: int, ratio: int = 1):
    rng = np.random.default_rng(seed)
    fraud = np.flatnonzero(y_part == 1)
    legit_pool = np.flatnonzero(y_part == 0)
    legit = rng.choice(legit_pool, size=len(fraud) * ratio, replace=False)
    keep = rng.permutation(np.concatenate([fraud, legit]))
    return X_part.iloc[keep], y_part[keep]


def stratified_subset(Z: np.ndarray, y: np.ndarray, max_samples: int, seed: int):
    """Extrage un eșantion stratificat pentru validare rapidă în GA și train_vqc."""
    if max_samples is None or len(Z) <= max_samples:
        return Z, y
    Z_sub, _, y_sub, _ = train_test_split(
        Z, y, train_size=max_samples, stratify=y, random_state=seed
    )
    return Z_sub, y_sub


def load_and_prepare_data(seed: int = SEED, sample_fraction: float = SAMPLE_FRACTION) -> dict:
    data_path = Path("data/creditcard.csv")
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        print("Se descarcă setul de date ULB Credit Card Fraud din OpenML (id=42175)...")
        df = fetch_openml(data_id=42175, as_frame=True, parser="auto").frame
    df["Class"] = df["Class"].astype(int)

    if sample_fraction < 1.0:
        df, _ = train_test_split(
            df, train_size=sample_fraction, stratify=df["Class"], random_state=seed
        )

    X = df.drop(columns="Class")
    y = df["Class"].to_numpy()

    X_trval, X_test, y_trval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval, y_trval, test_size=0.25, stratify=y_trval, random_state=seed
    )

    X_bal, y_bal = undersample(X_train, y_train, seed)
    encoder = AngleEncoder(N_QUBITS, seed).fit(X_bal)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "X_bal": X_bal, "y_bal": y_bal,
        "Z_bal": encoder.transform(X_bal),
        "Z_val": encoder.transform(X_val),
        "Z_test": encoder.transform(X_test),
    }


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate_predictions(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "AUPRC": average_precision_score(y_true, scores),
        "AUROC": roc_auc_score(y_true, scores),
        "F1": f1_score(y_true, preds, zero_division=0),
        "MCC": matthews_corrcoef(y_true, preds),
        "Precision": precision_score(y_true, preds, zero_division=0),
        "Recall": recall_score(y_true, preds, zero_division=0),
        "threshold": threshold,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def print_training_history(history: pd.DataFrame):
    valid_rows = history.dropna(subset=["validation AUPRC"])
    if not valid_rows.empty:
        best_row = valid_rows.loc[valid_rows["validation AUPRC"].idxmax()]
        print(
            f"Best Epoch: {int(best_row['epoch'])} | "
            f"Train Loss: {best_row['train loss']:.4f} | "
            f"Val AUPRC: {best_row['validation AUPRC']:.4f}"
        )


# ==============================================================================
# 3. ARHITECTURI CUANTICE (BASELINE VQC & LIGHT-CONE RE-UPLOADING VQC)
# ==============================================================================
device = qml.device("default.qubit", wires=N_QUBITS)


# --- A. Arhitectura Baseline (Task 1) ---
def feature_map(x):
    for _ in range(FEATURE_MAP_REPS):
        for i in range(N_QUBITS):
            qml.Hadamard(wires=i)
            qml.RZ(2 * x[..., i], wires=i)
        for i in range(N_QUBITS):
            for j in range(i + 1, N_QUBITS):
                phi = 2 * (np.pi - x[..., i]) * (np.pi - x[..., j])
                qml.CNOT(wires=[i, j])
                qml.RZ(phi, wires=j)
                qml.CNOT(wires=[i, j])


def ansatz(weights):
    for layer in range(ANSATZ_REPS + 1):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)
        if layer < ANSATZ_REPS:
            for i in range(N_QUBITS - 1):
                qml.CNOT(wires=[i, i + 1])


def vqc(x, weights):
    feature_map(x)
    ansatz(weights)
    return qml.expval(qml.PauliZ(0))


circuit = qml.QNode(vqc, device, interface="torch", diff_method="backprop")


def standard_readout(expval):
    return (1.0 - expval) / 2.0


def fraud_probability(x, weights):
    return standard_readout(circuit(x, weights))


def init_weights(seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vals = 2 * np.pi * torch.rand(
        ANSATZ_REPS + 1, N_QUBITS, 2, generator=gen, dtype=torch.float64, device="cpu"
    )
    return torch.nn.Parameter(vals.to(TORCH_DEVICE))


# --- B. Arhitectura Optimizată Task 2: Light-Cone Data Re-uploading VQC ---
def lightcone_vqc(x, weights):
    """
    Arhitectură cu adâncime redusă și con de lumină orientat spre qubitul 0.
    Elimină parametrii morți și reduce canalele de zgomot de la 126 la 20.
    """
    for layer in range(REUPLOAD_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i, 0] * x[..., i] + weights[layer, i, 1], wires=i)
        qml.CNOT(wires=[3, 2])
        qml.CNOT(wires=[1, 0])
        qml.CNOT(wires=[2, 0])
    return qml.expval(qml.PauliZ(0))


lc_qnode = qml.QNode(lightcone_vqc, device, interface="torch", diff_method="backprop")


def rescaled_readout(expval, alpha: float = 3.0):
    """Compensează contracția Bloch (1 - 4p/3) sub zgomot de depolarizare."""
    if isinstance(expval, torch.Tensor):
        return torch.sigmoid(-alpha * expval)
    return 1.0 / (1.0 + np.exp(alpha * expval))


def lc_fraud_probability(x, weights):
    return rescaled_readout(lc_qnode(x, weights))


def init_lightcone_weights(seed: int):
    """Inițializare Grant et al. aproape de identitate pentru gradienți puternici."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = 0.15 * torch.randn(
        REUPLOAD_LAYERS, N_QUBITS, 2, generator=gen, dtype=torch.float64, device="cpu"
    )
    w[:, :, 0] += 0.5
    return torch.nn.Parameter(w.to(TORCH_DEVICE))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            try:
                stream.write(text)
            except UnicodeEncodeError:
                encoding = getattr(stream, "encoding", None) or "utf-8"
                stream.write(text.encode(encoding, errors="replace").decode(encoding))
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


# --- C. Utilitare de Zgomot Cuantic (Part 10 & 11) ---
def gate_counts(circuit_fn, *args, n_qubits: int = N_QUBITS):
    """Numără porțile native din circuitul descompus."""
    dev_tmp = qml.device("default.qubit", wires=n_qubits)

    def full():
        circuit_fn(*args)
        return qml.state()

    decomposed = qml.transforms.decompose(qml.QNode(full, dev_tmp), gate_set=NATIVE_GATES)
    return qml.specs(decomposed)()["resources"].gate_types


def noise_locations(circuit_fn, *args, n_wires: int = N_QUBITS) -> int:
    qnode = qml.transforms.decompose(
        qml.QNode(circuit_fn, qml.device("default.qubit", wires=n_wires)),
        gate_set=NATIVE_GATES,
    )
    return sum(
        size * count
        for size, count in qml.specs(qnode)(*args)["resources"].gate_sizes.items()
    )


def noisy_qnode(circuit_fn, p: float, n_wires: int = N_QUBITS):
    mixed_dev = qml.device("default.mixed", wires=n_wires)
    qnode = qml.QNode(circuit_fn, mixed_dev, interface="torch", diff_method="backprop")
    decomposed = qml.transforms.decompose(qnode, gate_set=NATIVE_GATES)
    if p <= 0:
        return decomposed
    return qml.noise.insert(
        decomposed, qml.DepolarizingChannel, p, position="all"
    )


def make_noisy_model(level: float, circuit_body_fn=None, readout_fn=None):
    circuit_body_fn = circuit_body_fn or vqc
    if readout_fn is None:
        readout_fn = rescaled_readout if circuit_body_fn is lightcone_vqc else standard_readout
    nq = noisy_qnode(circuit_body_fn, level)
    return lambda x, w: readout_fn(nq(x, w))


def score_circuit(qnode, Z: np.ndarray, weights: torch.Tensor, readout, chunk: int):
    X_t = as_quantum(Z)
    w = weights.to(TORCH_DEVICE)
    with quantum_runtime(), torch.no_grad():
        pieces = []
        for k in range(0, len(X_t), chunk):
            values = qnode(X_t[k : k + chunk], w)
            if isinstance(values, (tuple, list)):
                values = torch.stack(list(values))
            scored = readout(values)
            pieces.append(scored.reshape(-1))
        return to_numpy(torch.cat(pieces))


# ==============================================================================
# 4. ALGORITM GENETIC PENTRU PRE-INIȚIALIZARE ÎNAINTE DE ADAM
# ==============================================================================
def genetic_initialize_vqc(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = SEED,
    model=None,
    init=None,
    population_size: int = GA_POPULATION_SIZE,
    generations: int = GA_GENERATIONS,
    mutation_std: float = GA_MUTATION_STD,
    elite_count: int = GA_ELITE_COUNT,
    max_fitness_samples: int = 2000,
    Z_valid: np.ndarray | None = None,
    y_valid: np.ndarray | None = None,
    validation_weight: float = GA_VALIDATION_WEIGHT,
    max_validation_samples: int = GA_MAX_VALIDATION_SAMPLES,
    verbose: bool = True,
) -> torch.Tensor:
    """
    Evoluează ponderi VQC pentru o inițializare bună înainte de Adam.

    Fitness-ul combină AUPRC și BCE pe un eșantion fix din antrenare. Eșantionul
    fix face comparația dintre generații reproductibilă și limitează costul.
    """
    if population_size < 2:
        raise ValueError("population_size trebuie să fie cel puțin 2.")
    if not 1 <= elite_count < population_size:
        raise ValueError("elite_count trebuie să fie între 1 și population_size - 1.")
    if generations < 1:
        raise ValueError("generations trebuie să fie cel puțin 1.")
    if not 0.0 <= validation_weight <= 1.0:
        raise ValueError("validation_weight trebuie să fie între 0 și 1.")
    if (Z_valid is None) != (y_valid is None):
        raise ValueError("Z_valid și y_valid trebuie furnizate împreună.")

    model, init = model or fraud_probability, init or init_weights
    set_seed(seed)
    rng = np.random.default_rng(seed)
    sample_size = min(max_fitness_samples, len(Z_train))
    sample_indices = rng.choice(len(Z_train), size=sample_size, replace=False)

    X_t = as_quantum(Z_train[sample_indices])
    y_t = as_quantum(y_train[sample_indices])
    y_t_np = y_train[sample_indices]

    if Z_valid is not None and y_valid is not None:
        Z_valid_sub, y_valid_sub = stratified_subset(
            Z_valid,
            y_valid,
            max_validation_samples,
            seed,
        )
        X_v = as_quantum(Z_valid_sub)
    else:
        y_valid_sub = None

    with quantum_runtime():
        population = [
            init(seed + index).detach().clone().to(TORCH_DEVICE)
            for index in range(population_size)
        ]

        def fitness_details(weights: torch.Tensor) -> tuple[float, float, float, float]:
            with torch.no_grad():
                probabilities = model(X_t, weights).reshape(-1).clamp(1e-7, 1 - 1e-7)
                loss = torch.nn.functional.binary_cross_entropy(probabilities, y_t)
            scores = to_numpy(probabilities)
            train_auprc = float(average_precision_score(y_t_np, scores))
            bce = float(loss.item())
            if Z_valid is not None and y_valid_sub is not None:
                with torch.no_grad():
                    validation_scores = model(X_v, weights).reshape(-1).clamp(1e-7, 1 - 1e-7)
                validation_auprc = float(
                    average_precision_score(
                        y_valid_sub,
                        to_numpy(validation_scores),
                    )
                )
            else:
                validation_auprc = train_auprc
            auprc = (
                (1.0 - validation_weight) * train_auprc
                + validation_weight * validation_auprc
            )
            return auprc - 0.1 * bce, train_auprc, validation_auprc, bce

        def fitness(weights: torch.Tensor) -> float:
            return fitness_details(weights)[0]

        for generation in range(1, generations + 1):
            ranked = sorted(
                ((fitness(weights), weights) for weights in population),
                key=lambda item: item[0],
                reverse=True,
            )
            elites = [weights.detach().clone() for _, weights in ranked[:elite_count]]
            best_fitness, train_auprc, validation_auprc, best_bce = fitness_details(
                ranked[0][1]
            )

            if verbose:
                print(
                    f"GA generation {generation:2d} | "
                    f"fitness: {best_fitness:.6f} | "
                    f"train AUPRC: {train_auprc:.6f} | "
                    f"validation AUPRC: {validation_auprc:.6f} | "
                    f"BCE: {best_bce:.6f}"
                )

            next_population = list(elites)
            while len(next_population) < population_size:
                # Recombinare uniformă (crossover) între 2 elite + mutație gaussiană
                p1 = elites[rng.integers(len(elites))]
                p2 = elites[rng.integers(len(elites))]
                mask = as_quantum(rng.random(size=tuple(p1.shape)) < 0.5, dtype=torch.bool)
                child = torch.where(mask, p1, p2)
                mutation = as_quantum(
                    rng.normal(0.0, mutation_std, size=tuple(p1.shape))
                )
                next_population.append(child + mutation)
            population = next_population

        best_weights = max(population, key=fitness).detach().clone().to("cpu")

    if verbose:
        print("GA initialization completed; Adam fine-tuning will start next.")
    return best_weights


# ==============================================================================
# 5. ANTRENARE, INFERENȚĂ ȘI EVALUARE COMPARATIVĂ
# ==============================================================================
def predict(Z: np.ndarray, weights: torch.Tensor, model=None, chunk: int = PREDICT_CHUNK) -> np.ndarray:
    """Evaluează probabilitatea de fraudă pe un set de date, pe calupuri (chunks)."""
    model = model or fraud_probability
    X_t = as_quantum(Z)
    w = weights.to(TORCH_DEVICE)
    with quantum_runtime(), torch.no_grad():
        scores = torch.cat(
            [model(X_t[k : k + chunk], w).reshape(-1) for k in range(0, len(X_t), chunk)]
        )
    return to_numpy(scores)


def balanced_batch_indices(
    labels: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> list[torch.Tensor]:
    """Construiește batch-uri cu clasele intercalate direct pe GPU (TORCH_DEVICE)."""
    if batch_size < 2:
        raise ValueError("batch_size trebuie să fie cel puțin 2.")
    
    dev = labels.device
    positive = torch.nonzero(labels == 1, as_tuple=False).flatten()
    negative = torch.nonzero(labels == 0, as_tuple=False).flatten()
    
    if len(positive) == 0 or len(negative) == 0:
        order = torch.randperm(len(labels), generator=generator, device=dev)
        return [
            order[start : start + batch_size]
            for start in range(0, len(order), batch_size)
        ]

    positive = positive[torch.randperm(len(positive), generator=generator, device=dev)]
    negative = negative[torch.randperm(len(negative), generator=generator, device=dev)]
    
    paired_count = min(len(positive), len(negative))
    paired = torch.stack(
        (positive[:paired_count], negative[:paired_count]),
        dim=1,
    ).flatten()
    
    remaining = torch.cat((positive[paired_count:], negative[paired_count:]))
    if len(remaining):
        remaining = remaining[
            torch.randperm(len(remaining), generator=generator, device=dev)
        ]
        
    order = torch.cat((paired, remaining))
    return [
        order[start : start + batch_size]
        for start in range(0, len(order), batch_size)
    ]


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
    initial_weights: torch.Tensor | None = None,
    patience: int = EARLY_STOPPING_PATIENCE,
    optimizer_name: str = "adam",
    weight_decay: float = ADAMW_WEIGHT_DECAY,
    fraud_loss_weight: float = FRAUD_LOSS_WEIGHT,
    validation_interval: int = VALIDATION_INTERVAL,
    max_validation_samples: int = MAX_VALIDATION_SAMPLES,
    verbose: bool = True,
    noise_levels: list[float] | None = None,
    circuit_body_fn=None,
):
    """
    Antrenează VQC-ul cu Adam/AdamW și păstrează ponderile din epoca având cel mai mare
    AUPRC pe setul de validare (early stopping).
    """
    model, init = model or fraud_probability, init or init_weights
    circuit_body_fn = circuit_body_fn or vqc
    if patience < 1:
        raise ValueError("patience trebuie să fie cel puțin 1.")
    if optimizer_name not in {"adam", "adamw"}:
        raise ValueError("optimizer_name trebuie să fie 'adam' sau 'adamw'.")
    if validation_interval < 1:
        raise ValueError("validation_interval trebuie să fie cel puțin 1.")
    if fraud_loss_weight <= 0:
        raise ValueError("fraud_loss_weight trebuie să fie strict pozitiv.")
    if noise_levels is not None:
        if not noise_levels:
            raise ValueError("noise_levels trebuie să conțină cel puțin o valoare.")
        if any(level < 0 or level > 1 for level in noise_levels):
            raise ValueError("noise_levels trebuie să fie în intervalul [0, 1].")

    set_seed(seed)
    with quantum_runtime():
        base_w = (
            initial_weights.detach().clone()
            if initial_weights is not None
            else init(seed).detach().clone()
        )
        weights = torch.nn.Parameter(base_w.to(TORCH_DEVICE))

        if optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                [weights],
                lr=lr,
                betas=ADAM_BETAS,
                eps=ADAM_EPS,
            )
        else:
            optimizer = torch.optim.AdamW(
                [weights],
                lr=lr,
                weight_decay=weight_decay,
                betas=ADAM_BETAS,
                eps=ADAM_EPS,
            )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=ADAM_LR_FACTOR,
            patience=ADAM_LR_PATIENCE,
            threshold=1e-4,
            threshold_mode="abs",
            min_lr=ADAM_MIN_LR,
        )

        noisy_models = {
            level: make_noisy_model(level, circuit_body_fn=circuit_body_fn)
            for level in (noise_levels or [])
            if level > 0
        }

        X_t = as_quantum(Z_train)
        y_t = as_quantum(y_train_part)
        Z_valid_eval, y_valid_eval = stratified_subset(
            Z_valid,
            y_valid,
            max_validation_samples,
            seed,
        )

        history, best_ap, best_weights, best_epoch = [], -1.0, None, 0
        epochs_without_improvement = 0
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            generator = torch.Generator(device=TORCH_DEVICE).manual_seed(seed + epoch)
            batches = balanced_batch_indices(y_t, batch_size, generator)
            losses = []
            batch_noise_levels = noise_levels or [0.0]

            for batch_number, idx in enumerate(batches):
                batch_noise = batch_noise_levels[
                    ((epoch - 1) * len(batches) + batch_number)
                    % len(batch_noise_levels)
                ]
                batch_model = noisy_models.get(batch_noise, model)
                optimizer.zero_grad()
                probabilities = (
                    batch_model(X_t[idx], weights).reshape(-1).clamp(1e-7, 1 - 1e-7)
                )
                sample_weights = torch.where(
                    y_t[idx] == 1,
                    torch.full_like(y_t[idx], fraud_loss_weight),
                    torch.ones_like(y_t[idx]),
                )
                loss = torch.nn.functional.binary_cross_entropy(
                    probabilities,
                    y_t[idx],
                    weight=sample_weights,
                )
                loss.backward()
                if ADAM_GRAD_CLIP_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [weights],
                        max_norm=ADAM_GRAD_CLIP_NORM,
                    )
                optimizer.step()
                losses.append(loss.item())

            should_validate = (
                epoch == 1
                or epoch == epochs
                or epoch % validation_interval == 0
            )
            val_ap = np.nan
            if should_validate:
                val_ap = float(
                    average_precision_score(
                        y_valid_eval,
                        predict(Z_valid_eval, weights, model),
                    )
                )
                if val_ap > best_ap:
                    best_ap = val_ap
                    best_weights = weights.detach().clone()
                    best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                scheduler.step(val_ap)

            current_lr = optimizer.param_groups[0]["lr"]
            history.append({
                "epoch": epoch,
                "train loss": float(np.mean(losses)),
                "validation AUPRC": val_ap,
                "learning rate": current_lr,
                "training noise p": (
                    ", ".join(str(level) for level in batch_noise_levels)
                    if noise_levels is not None
                    else "0.0"
                ),
            })

            if verbose:
                validation_text = (
                    f"{val_ap:.4f}" if should_validate else "skipped"
                )
                print(
                    f"epoch {epoch:2d}   train loss {np.mean(losses):.4f} "
                    f"  validation AUPRC {validation_text} "
                    f"  lr {current_lr:.6f}"
                )
            if epochs_without_improvement >= patience:
                if verbose:
                    print(
                        f"Early stopping la epoca {epoch}: "
                        f"fără îmbunătățire în ultimele {patience} validări."
                    )
                break

        elapsed = time.time() - t0
        if verbose:
            print(
                f"Antrenare finalizată în {elapsed:.1f} s | "
                f"Cea mai bună epocă: {best_epoch} (val AUPRC: {best_ap:.4f})"
            )

    return best_weights.detach().to("cpu"), pd.DataFrame(history)


def evaluate_under_noise(
    circuit_fn,
    weights: torch.Tensor,
    Z_valid: np.ndarray,
    y_valid: np.ndarray,
    Z_test_part: np.ndarray,
    y_test_part: np.ndarray,
    readout=None,
    levels=None,
) -> pd.DataFrame:
    """Evaluate noise with both clean and per-noise thresholds."""
    readout = readout or standard_readout
    levels = [0.0] + list(NOISE_LEVELS if levels is None else levels)
    clean_test = None
    clean_threshold = None
    rows = []
    for p in levels:
        qnode = noisy_qnode(circuit_fn, p)
        chunk = PREDICT_CHUNK if p == 0.0 else NOISY_CHUNK
        val_s = score_circuit(qnode, Z_valid, weights, readout, chunk)
        test_s = score_circuit(qnode, Z_test_part, weights, readout, chunk)
        if p == 0.0:
            clean_test = test_s
            clean_threshold = best_f1_threshold(y_valid, val_s)
        rho = 1.0 if p == 0.0 else float(spearmanr(clean_test, test_s).statistic)
        recalibrated_threshold = best_f1_threshold(y_valid, val_s)
        recalibrated = evaluate_predictions(
            y_test_part,
            test_s,
            recalibrated_threshold,
        )
        fixed_threshold = evaluate_predictions(
            y_test_part,
            test_s,
            clean_threshold,
        )
        rows.append({
            "p": p,
            "AUPRC": recalibrated["AUPRC"],
            "AUROC": recalibrated["AUROC"],
            "F1": recalibrated["F1"],
            "MCC": recalibrated["MCC"],
            "Precision": recalibrated["Precision"],
            "Recall": recalibrated["Recall"],
            "recalibrated threshold": recalibrated_threshold,
            "clean threshold": clean_threshold,
            "fixed F1": fixed_threshold["F1"],
            "fixed MCC": fixed_threshold["MCC"],
            "fixed Precision": fixed_threshold["Precision"],
            "fixed Recall": fixed_threshold["Recall"],
            "score mean": float(np.mean(test_s)),
            "score std": float(np.std(test_s)),
            "score max abs change": float(np.max(np.abs(test_s - clean_test))),
            "Spearman rho": rho,
        })
    return pd.DataFrame(rows).set_index("p")


def compare_initializations(
    data: dict,
    seed: int = SEED,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    patience: int = EARLY_STOPPING_PATIENCE,
    model=None,
    init=None,
    circuit_body_fn=None,
):
    """Compară Adam-only cu GA + Adam folosind aceleași date și seed."""
    model = model or lc_fraud_probability
    init = init or init_lightcone_weights
    circuit_body_fn = circuit_body_fn or lightcone_vqc

    runs = {}
    for name, initial_weights in (
        ("Adam only", None),
        (
            "GA + Adam",
            genetic_initialize_vqc(
                data["Z_bal"],
                data["y_bal"],
                Z_valid=data["Z_val"],
                y_valid=data["y_val"],
                seed=seed,
                model=model,
                init=init,
                population_size=GA_POPULATION_SIZE,
                generations=GA_GENERATIONS,
                mutation_std=GA_MUTATION_STD,
                elite_count=GA_ELITE_COUNT,
            ),
        ),
    ):
        print(f"\n--- {name} ---")
        weights, history = train_vqc(
            data["Z_bal"],
            data["y_bal"],
            data["Z_val"],
            data["y_val"],
            seed=seed,
            model=model,
            init=init,
            epochs=epochs,
            lr=lr,
            initial_weights=initial_weights,
            patience=patience,
            circuit_body_fn=circuit_body_fn,
            verbose=True,
        )
        val_scores = predict(data["Z_val"], weights, model=model)
        test_scores = predict(data["Z_test"], weights, model=model)
        threshold = best_f1_threshold(data["y_val"], val_scores)
        metrics = evaluate_predictions(data["y_test"], test_scores, threshold)
        metrics["best validation AUPRC"] = float(history["validation AUPRC"].max())
        metrics["best epoch"] = int(
            history.loc[history["validation AUPRC"].idxmax(), "epoch"]
        )
        runs[name] = {
            "weights": weights,
            "history": history,
            "metrics": metrics,
        }
        print_training_history(history)

    comparison = pd.DataFrame(
        {name: run["metrics"] for name, run in runs.items()}
    ).T
    print("\n--- Adam-only vs GA + Adam ---")
    print(comparison.round(4).to_string())
    return runs, comparison


def compare_ga_optimizers(
    data: dict,
    seed: int = SEED,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    patience: int = EARLY_STOPPING_PATIENCE,
    weight_decay: float = ADAMW_WEIGHT_DECAY,
    model=None,
    init=None,
    circuit_body_fn=None,
):
    """Compară GA + Adam cu GA + AdamW folosind exact aceeași inițializare GA."""
    model = model or lc_fraud_probability
    init = init or init_lightcone_weights
    circuit_body_fn = circuit_body_fn or lightcone_vqc

    ga_weights = genetic_initialize_vqc(
        data["Z_bal"],
        data["y_bal"],
        Z_valid=data["Z_val"],
        y_valid=data["y_val"],
        seed=seed,
        model=model,
        init=init,
        population_size=GA_POPULATION_SIZE,
        generations=GA_GENERATIONS,
        mutation_std=GA_MUTATION_STD,
        elite_count=GA_ELITE_COUNT,
    )
    runs = {}
    for name, optimizer_name in (("GA + Adam", "adam"), ("GA + AdamW", "adamw")):
        print(f"\n--- {name} ---")
        weights, history = train_vqc(
            data["Z_bal"],
            data["y_bal"],
            data["Z_val"],
            data["y_val"],
            seed=seed,
            model=model,
            init=init,
            epochs=epochs,
            lr=lr,
            initial_weights=ga_weights,
            patience=patience,
            optimizer_name=optimizer_name,
            weight_decay=weight_decay,
            circuit_body_fn=circuit_body_fn,
            verbose=True,
        )
        val_scores = predict(data["Z_val"], weights, model=model)
        test_scores = predict(data["Z_test"], weights, model=model)
        threshold = best_f1_threshold(data["y_val"], val_scores)
        metrics = evaluate_predictions(data["y_test"], test_scores, threshold)
        metrics["best validation AUPRC"] = float(history["validation AUPRC"].max())
        metrics["best epoch"] = int(
            history.loc[history["validation AUPRC"].idxmax(), "epoch"]
        )
        metrics["weight decay"] = weight_decay if optimizer_name == "adamw" else 0.0
        runs[name] = {
            "weights": weights,
            "history": history,
            "metrics": metrics,
        }
        print_training_history(history)

    comparison = pd.DataFrame(
        {name: run["metrics"] for name, run in runs.items()}
    ).T
    print("\n--- GA + Adam vs GA + AdamW ---")
    print(comparison.round(4).to_string())
    return runs, comparison


# ==============================================================================
# 6. PUNCT DE INTRARE (ONE-LEVEL CIRCUIT, FIVE SEEDS, INCREASING NOISE)
# ==============================================================================
if __name__ == "__main__":
    with open("official2.txt", "w", encoding="utf-8") as output_file, redirect_stdout(
        Tee(__import__("sys").stdout, output_file)
    ):
        print(
            f"PennyLane {qml.__version__} | PyTorch {torch.__version__} | "
            f"Device: {TORCH_DEVICE}"
        )
        print("\nOne-level light-cone circuit experiment")
        print(f"REUPLOAD_LAYERS: {REUPLOAD_LAYERS}")
        print(f"Seeds: {SEEDS}")
        print(f"Noise levels: {NOISE_LEVELS}")

        reference_data = load_and_prepare_data(seed=SEEDS[0], sample_fraction=SAMPLE_FRACTION)
        x0 = torch.tensor(reference_data["Z_bal"][0], dtype=torch.float64)
        one_level_locs = noise_locations(
            lightcone_vqc,
            x0,
            init_lightcone_weights(SEEDS[0]).cpu(),
        )
        print(f"One-level light-cone noise locations: {one_level_locs}")

        all_results = []
        for seed in SEEDS:
            print(f"\n{'=' * 80}\nSEED {seed}\n{'=' * 80}")
            data = load_and_prepare_data(seed=seed, sample_fraction=SAMPLE_FRACTION)

            print("\n--- GA initialization (one-level light-cone VQC) ---")
            ga_weights = genetic_initialize_vqc(
                data["Z_bal"],
                data["y_bal"],
                seed=seed,
                model=lc_fraud_probability,
                init=init_lightcone_weights,
                Z_valid=data["Z_val"],
                y_valid=data["y_val"],
                population_size=GA_POPULATION_SIZE,
                generations=GA_GENERATIONS,
                mutation_std=GA_MUTATION_STD,
                elite_count=GA_ELITE_COUNT,
                verbose=True,
            )

            print("\n--- Adam fine-tuning (30 epochs maximum) ---")
            weights, history = train_vqc(
                data["Z_bal"],
                data["y_bal"],
                data["Z_val"],
                data["y_val"],
                seed=seed,
                model=lc_fraud_probability,
                init=init_lightcone_weights,
                epochs=EPOCHS,
                lr=LEARNING_RATE,
                initial_weights=ga_weights,
                patience=EPOCHS,
                circuit_body_fn=lightcone_vqc,
                verbose=True,
            )
            print("\nComplete training history:")
            print(history.to_string(index=False))
            print_training_history(history)

            clean_val = predict(data["Z_val"], weights, model=lc_fraud_probability)
            clean_test = predict(data["Z_test"], weights, model=lc_fraud_probability)
            clean_threshold = best_f1_threshold(data["y_val"], clean_val)
            clean_metrics = evaluate_predictions(
                data["y_test"], clean_test, clean_threshold
            )
            print("\nClean test metrics:")
            print(pd.Series(clean_metrics).to_string())

            print("\nNoise evaluation:")
            noise_results = evaluate_under_noise(
                lightcone_vqc,
                weights,
                data["Z_val"],
                data["y_val"],
                data["Z_test"],
                data["y_test"],
                readout=rescaled_readout,
                levels=NOISE_LEVELS,
            )
            print(noise_results.to_string())
            print("\nFixed-clean-threshold noise metrics:")
            print(
                noise_results[
                    [
                        "fixed F1",
                        "fixed MCC",
                        "fixed Precision",
                        "fixed Recall",
                        "clean threshold",
                        "recalibrated threshold",
                        "score mean",
                        "score std",
                        "score max abs change",
                    ]
                ].to_string()
            )
            for noise_level, row in noise_results.iterrows():
                all_results.append(
                    {
                        "seed": seed,
                        "noise": noise_level,
                        **row.to_dict(),
                    }
                )

        summary = pd.DataFrame(all_results)
        print(f"\n{'=' * 80}\nALL SEEDS SUMMARY\n{'=' * 80}")
        print(summary.to_string(index=False))
        print("\nMean metrics by noise level:")
        print(
            summary.groupby("noise")[
                [
                    "AUPRC",
                    "AUROC",
                    "Spearman rho",
                    "F1",
                    "MCC",
                    "fixed F1",
                    "fixed MCC",
                    "score mean",
                    "score std",
                    "score max abs change",
                ]
            ]
            .agg(["mean", "std"])
            .round(6)
            .to_string()
        )