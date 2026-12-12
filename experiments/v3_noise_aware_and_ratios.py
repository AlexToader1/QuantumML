import time
import sys
from contextlib import redirect_stdout
from io import StringIO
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


def configure_console_encoding():
    """Permite afișarea mesajelor Unicode și în consola Windows cu cp1252."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


# ==============================================================================
# 1. CONFIGURARE & HIPERPARAMETRI GLOBALI
# ==============================================================================
SEED = 42                     # Seed principal: split, undersampling, inițializare
SAMPLE_FRACTION = 1.0         # < 1.0 păstrează o fracțiune stratificată pentru teste rapide (ex. 0.3)
N_QUBITS = 4                  # O componentă PCA per qubit; test 4, 6 și 8
FEATURE_MAP_REPS = 2
ANSATZ_REPS = 3
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.05
TRAIN_UNDERSAMPLE_RATIO = 1.0
ROBUST_TRAINING = False
TRAIN_NOISE_LEVELS = [0.0]
FRAUD_LOSS_WEIGHT = 1.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
ADAM_GRAD_CLIP_NORM = 0.0
ADAM_LR_FACTOR = 0.5
ADAM_LR_PATIENCE = 2
ADAM_MIN_LR = 1e-4
USE_GENETIC_INITIALIZATION = True
RUN_INITIALIZATION_COMPARISON = False
RUN_GA_OPTIMIZER_COMPARISON = False
RUN_MULTI_SEED_COMPARISON = False
RUN_NOISE_SEED_GRID = False
RUN_ARCHITECTURE_COMPARISON = False
# Keep the notebook's full 30-epoch training run; no early termination.
EARLY_STOPPING_PATIENCE = EPOCHS
MAX_VALIDATION_SAMPLES = 5000
VALIDATION_INTERVAL = 2
GA_POPULATION_SIZE = 8
GA_GENERATIONS = 5
GA_MUTATION_STD = 0.15
GA_ELITE_COUNT = 2
GA_VALIDATION_WEIGHT = 0.3
GA_MAX_VALIDATION_SAMPLES = 1000
ADAMW_WEIGHT_DECAY = 1e-4
SHOTS_PER_EXECUTION = 1024    # Folosit pentru calculul bugetului pe hardware cuantic
NATIVE_GATES = {"RX", "RY", "RZ", "Rot", "Hadamard", "CNOT", "CZ"}   # Setul de porți native pentru modelul de zgomot
SEEDS = [0, 1, 2, 3, 4]       # Seed-uri pentru evaluarea multi-run
NOISE_LEVELS = [0.1, 0.01, 0.005, 0.001, 0.0]
HISTORY_FILE = Path("multi_seed_history.txt")
UNDERSAMPLE_RATIOS = [1.0, 2.0, 4.0]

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
    f1_scores = np.zeros_like(denom)
    np.divide(
        2 * precisions[:-1] * recalls[:-1],
        denom,
        out=f1_scores,
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_predictions(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Calculează metrici de ranking și clasificare pentru detectarea fraudelor."""
    preds = (scores >= threshold).astype(int)
    tp, fp, fn, tn = confusion_counts(y_true, preds)
    prec, rec, f1 = precision_recall_f1(tp, fp, fn)
    total = tp + fp + fn + tn
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = (rec + specificity) / 2
    return {
        "AUPRC": average_precision_score(y_true, scores),
        "AUROC": roc_auc_score(y_true, scores),
        "F1": f1,
        "MCC": matthews_corrcoef(y_true, preds) if (tp + fp) > 0 and (tn + fn) > 0 else 0.0,
        "Precision": prec,
        "Recall": rec,
        "Specificity": specificity,
        "FPR": 1 - specificity,
        "FNR": 1 - rec,
        "Accuracy": (tp + tn) / total if total else 0.0,
        "Balanced accuracy": balanced_accuracy,
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }


# ==============================================================================
# 3. ÎNCĂRCAREA ȘI PREPROCESAREA DATELOR (SPLIT, BALANCE, ENCODE)
# ==============================================================================
def load_dataset(data_path: Path = Path("data/creditcard.csv"), sample_fraction: float = SAMPLE_FRACTION) -> pd.DataFrame:
    """Încarcă setul de date local sau îl descarcă de pe OpenML (ID 42175)."""
    configure_console_encoding()
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = fetch_openml(data_id=42175, as_frame=True, parser="auto").frame
    df["Class"] = df["Class"].astype(int)
    df["Amount"] = np.log1p(df["Amount"])

    seconds_per_day = 24 * 60 * 60
    time_of_day = df["Time"] % seconds_per_day
    df["Time_sin"] = np.sin(2 * np.pi * time_of_day / seconds_per_day)
    df["Time_cos"] = np.cos(2 * np.pi * time_of_day / seconds_per_day)
    df = df.drop(columns="Time")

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
    if ratio <= 0:
        raise ValueError("ratio trebuie să fie strict pozitiv.")
    rng = np.random.default_rng(seed)
    fraud = np.flatnonzero(y_part == 1)
    n_legit_to_draw = int(fraud.size * ratio)
    legit = rng.choice(np.flatnonzero(y_part == 0), size=n_legit_to_draw, replace=False)
    keep = rng.permutation(np.concatenate([fraud, legit]))
    return X_part.iloc[keep], y_part[keep]


class AngleEncoder:
    """
    Transformă cele 30 de trăsături în `n_components` unghiuri de rotație în [0, max_angle]:
    1. Log-transformarea lui 'Amount' și standardizarea sa
    2. PCA la `n_components` dimensiuni
    3. MinMaxScaler în [0, 1] și conversie în [0, max_angle]
    """
    raw_columns = ["Amount"]

    def __init__(self, n_components: int = N_QUBITS, seed: int = SEED, max_angle: float = np.pi):
        self.n_components = n_components
        self.max_angle = max_angle
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.angles = MinMaxScaler()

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
        scaled = self.angles.transform(self.pca.transform(self._scaled(frame)))
        return np.clip(scaled * self.max_angle, 0, self.max_angle)


def report_angle_saturation(Z: np.ndarray):
    """Raportează cât de des valorile codificate ajung la limitele unghiului."""
    low = np.isclose(Z, 0.0).mean()
    high = np.isclose(Z, np.pi).mean()
    print(f"Valori aproape de 0: {low:.2%} | valori aproape de pi: {high:.2%}")


def prepare_data(
    df: pd.DataFrame,
    n_qubits: int = N_QUBITS,
    seed: int = SEED,
    undersample_ratio: float = TRAIN_UNDERSAMPLE_RATIO,
):
    """Execută împărțirea, echilibrarea și codificarea unghiulară a datelor."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df, seed=seed)
    X_bal, y_bal = undersample(X_train, y_train, seed=seed, ratio=undersample_ratio)

    # Fit only on training data, but retain the full training distribution.
    encoder = AngleEncoder(n_qubits, seed).fit(X_train)
    Z_bal = encoder.transform(X_bal)
    Z_val = encoder.transform(X_val)
    Z_test = encoder.transform(X_test)
    report_angle_saturation(Z_val)
    report_angle_saturation(Z_test)

    print(
        f"Set antrenare undersampled: {len(y_bal)} exemple "
        f"({y_bal.sum()} fraude, {len(y_bal) - y_bal.sum()} legitime; "
        f"raport 1:{undersample_ratio:g})"
    )
    print(
        f"Validare: {int(y_val.sum())} fraude, {int((y_val == 0).sum())} legitime | "
        f"Test: {int(y_test.sum())} fraude, {int((y_test == 0).sum())} legitime"
    )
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


def light_cone_vqc(x, weights, n_qubits: int = N_QUBITS, reps: int = ANSATZ_REPS):
    """Circuit redus la conul cauzal al măsurătorii Z pe qubitul 0."""
    for i in range(n_qubits):
        qml.RY(x[..., i], wires=i)
    for i in range(n_qubits):
        qml.RY(weights[2 * i], wires=i)
        qml.RZ(weights[2 * i + 1], wires=i)
    for i in range(n_qubits - 1, 0, -1):
        qml.CNOT(wires=[i, i - 1])
    offset = 2 * n_qubits
    for layer in range(reps):
        qml.RY(x[..., 0], wires=0)
        qml.RY(weights[offset + 2 * layer], wires=0)
        qml.RZ(weights[offset + 2 * layer + 1], wires=0)
    return qml.expval(qml.PauliZ(0))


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


light_cone_device = qml.device("default.qubit", wires=N_QUBITS)
light_cone_circuit = qml.QNode(
    light_cone_vqc,
    light_cone_device,
    interface="torch",
    diff_method="backprop",
)


def light_cone_fraud_probability(x, weights):
    return (1 - light_cone_circuit(x, weights)) / 2


def init_weights(seed: int = SEED, n_qubits: int = N_QUBITS, reps: int = ANSATZ_REPS) -> torch.nn.Parameter:
    """Inițializează ponderile antrenabile uniform în [0, 2*pi)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.Parameter(
        2 * np.pi * torch.rand(reps + 1, n_qubits, 2, generator=generator, dtype=torch.float64)
    )


def init_light_cone_weights(
    seed: int = SEED,
    n_qubits: int = N_QUBITS,
    reps: int = ANSATZ_REPS,
) -> torch.nn.Parameter:
    """Inițializează cei 2*n_qubits + 2*reps parametri ai light cone-ului."""
    generator = torch.Generator().manual_seed(seed)
    count = 2 * n_qubits + 2 * reps
    return torch.nn.Parameter(
        2 * np.pi * torch.rand(count, generator=generator, dtype=torch.float64)
    )


def stratified_subset(
    Z: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Selectează un subset stratificat pentru validare cu cost controlat."""
    if max_samples <= 0 or len(y) <= max_samples:
        return Z, y
    rng = np.random.default_rng(seed)
    selected_parts = []
    classes, counts = np.unique(y, return_counts=True)
    target_counts = np.maximum(
        1,
        np.rint(max_samples * counts / len(y)).astype(int),
    )
    target_counts = np.minimum(target_counts, counts)
    while target_counts.sum() > max_samples:
        largest = int(np.argmax(target_counts))
        if target_counts[largest] <= 1:
            break
        target_counts[largest] -= 1

    for class_value, target_count in zip(classes, target_counts):
        class_indices = np.flatnonzero(y == class_value)
        selected_parts.append(
            rng.choice(class_indices, size=int(target_count), replace=False)
        )

    selected = np.concatenate(selected_parts)
    if len(selected) < max_samples:
        remaining = np.setdiff1d(np.arange(len(y)), selected, assume_unique=False)
        extra = rng.choice(remaining, size=max_samples - len(selected), replace=False)
        selected = np.concatenate([selected, extra])
    rng.shuffle(selected)
    return Z[selected], y[selected]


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
    X_t = torch.tensor(Z_train[sample_indices], dtype=torch.float64)
    y_t = torch.tensor(y_train[sample_indices], dtype=torch.float64)
    if Z_valid is not None and y_valid is not None:
        Z_valid, y_valid = stratified_subset(
            Z_valid,
            y_valid,
            max_validation_samples,
            seed,
        )
        X_v = torch.tensor(Z_valid, dtype=torch.float64)
        y_v = torch.tensor(y_valid, dtype=torch.float64)

    population = [
        init(seed + index).detach().clone()
        for index in range(population_size)
    ]

    def fitness_details(weights: torch.Tensor) -> tuple[float, float, float, float]:
        with torch.no_grad():
            probabilities = model(X_t, weights).clamp(1e-7, 1 - 1e-7)
            loss = torch.nn.functional.binary_cross_entropy(probabilities, y_t)
        scores = probabilities.numpy()
        train_auprc = average_precision_score(y_train[sample_indices], scores)
        bce = float(loss.item())
        if Z_valid is not None and y_valid is not None:
            with torch.no_grad():
                validation_scores = model(X_v, weights).clamp(1e-7, 1 - 1e-7)
            validation_auprc = average_precision_score(
                y_valid,
                validation_scores.numpy(),
            )
        else:
            validation_auprc = train_auprc
        auprc = (
            (1 - validation_weight) * train_auprc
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

        next_population = elites
        while len(next_population) < population_size:
            parent = elites[rng.integers(len(elites))]
            mutation = torch.tensor(
                rng.normal(0.0, mutation_std, size=tuple(parent.shape)),
                dtype=torch.float64,
            )
            next_population.append(parent + mutation)
        population = next_population

    best_weights = max(population, key=fitness).detach().clone()
    if verbose:
        print("GA initialization completed; Adam fine-tuning will start next.")
    return best_weights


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


def balanced_batch_indices(
    labels: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> list[torch.Tensor]:
    """Construiește batch-uri cu clasele intercalate pentru gradient mai stabil."""
    if batch_size < 2:
        raise ValueError("batch_size trebuie să fie cel puțin 2.")
    positive = torch.nonzero(labels == 1, as_tuple=False).flatten()
    negative = torch.nonzero(labels == 0, as_tuple=False).flatten()
    if len(positive) == 0 or len(negative) == 0:
        order = torch.randperm(len(labels), generator=generator)
        return [
            order[start:start + batch_size]
            for start in range(0, len(order), batch_size)
        ]

    positive = positive[torch.randperm(len(positive), generator=generator)]
    negative = negative[torch.randperm(len(negative), generator=generator)]
    paired_count = min(len(positive), len(negative))
    paired = torch.stack(
        (positive[:paired_count], negative[:paired_count]),
        dim=1,
    ).flatten()
    remaining = torch.cat((positive[paired_count:], negative[paired_count:]))
    if len(remaining):
        remaining = remaining[
            torch.randperm(len(remaining), generator=generator)
        ]
    order = torch.cat((paired, remaining))
    return [
        order[start:start + batch_size]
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
    Antrenează VQC-ul cu Adam și păstrează ponderile din epoca având cel mai mare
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
    weights = torch.nn.Parameter(
        (initial_weights.detach().clone() if initial_weights is not None else init(seed))
    )
    optimizer_class = (
        torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    )
    optimizer_kwargs = {"lr": lr}
    if optimizer_name == "adamw":
        optimizer_kwargs["weight_decay"] = weight_decay
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            [weights],
            lr=lr,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
        )
    else:
        optimizer = optimizer_class([weights], **optimizer_kwargs)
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
    X_t = torch.tensor(Z_train, dtype=torch.float64)
    y_t = torch.tensor(y_train_part, dtype=torch.float64)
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
        generator = torch.Generator().manual_seed(seed + epoch)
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
            probabilities = batch_model(
                X_t[idx],
                weights,
            ).clamp(1e-7, 1 - 1e-7)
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
            val_ap = average_precision_score(
                y_valid_eval,
                predict(Z_valid_eval, weights, model),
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
            "train loss": np.mean(losses),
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
                f"{val_ap:.3f}" if should_validate else "skipped"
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
                    f"fără îmbunătățire în ultimele {patience} epoci."
                )
            break

    elapsed = time.time() - t0
    if verbose:
        print(f"Antrenare finalizată în {elapsed:.1f} s | Cea mai bună epocă: {best_epoch} (val AUPRC: {best_ap:.4f})")

    return best_weights, pd.DataFrame(history)


def compare_initializations(
    data: dict,
    seed: int = SEED,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    patience: int = EARLY_STOPPING_PATIENCE,
):
    """Compară Adam-only cu GA + Adam folosind aceleași date și seed."""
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
            epochs=epochs,
            lr=lr,
            initial_weights=initial_weights,
            patience=patience,
            verbose=True,
        )
        val_scores = predict(data["Z_val"], weights)
        test_scores = predict(data["Z_test"], weights)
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
):
    """Compară GA + Adam cu GA + AdamW folosind exact aceeași inițializare GA."""
    ga_weights = genetic_initialize_vqc(
        data["Z_bal"],
        data["y_bal"],
        Z_valid=data["Z_val"],
        y_valid=data["y_val"],
        seed=seed,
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
            epochs=epochs,
            lr=lr,
            initial_weights=ga_weights,
            patience=patience,
            optimizer_name=optimizer_name,
            weight_decay=weight_decay,
            verbose=True,
        )
        val_scores = predict(data["Z_val"], weights)
        test_scores = predict(data["Z_test"], weights)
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


def summarize_seed_metrics(results: pd.DataFrame, metric_columns: list[str]) -> pd.DataFrame:
    """Calculează medii, deviații standard și intervale aproximative de 95%."""
    summary = results[metric_columns].agg(["mean", "std", "count"]).T
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary["ci95_low"] = summary["mean"] - 1.96 * summary["sem"]
    summary["ci95_high"] = summary["mean"] + 1.96 * summary["sem"]
    return summary


def compare_initializations_across_seeds(
    df: pd.DataFrame,
    seeds: list = SEEDS,
    n_qubits: int = N_QUBITS,
    epochs: int = EPOCHS,
    undersample_ratio: float = 1.0,
    patience: int = EARLY_STOPPING_PATIENCE,
):
    """Compară Adam-only și GA + Adam pe mai multe seed-uri."""
    if not seeds:
        raise ValueError("seeds trebuie să conțină cel puțin un seed.")

    split = split_dataset(df, seed=SEED)
    X_train, X_val, X_test, y_train, y_val, y_test = split
    rows = []
    for seed in seeds:
        X_bal, y_bal = undersample(
            X_train,
            y_train,
            seed=seed,
            ratio=undersample_ratio,
        )
        encoder = AngleEncoder(n_qubits, seed).fit(X_train)
        Z_bal = encoder.transform(X_bal)
        Z_val = encoder.transform(X_val)
        Z_test = encoder.transform(X_test)

        ga_weights = genetic_initialize_vqc(
            Z_bal,
            y_bal,
            Z_valid=Z_val,
            y_valid=y_val,
            seed=seed,
            verbose=False,
        )
        for method, initial_weights in (
            ("Adam only", None),
            ("GA + Adam", ga_weights),
        ):
            weights, history = train_vqc(
                Z_bal,
                y_bal,
                Z_val,
                y_val,
                seed=seed,
                epochs=epochs,
                initial_weights=initial_weights,
                patience=patience,
                verbose=False,
            )
            val_scores = predict(Z_val, weights)
            test_scores = predict(Z_test, weights)
            threshold = best_f1_threshold(y_val, val_scores)
            metrics = evaluate_predictions(y_test, test_scores, threshold)
            metrics.update({
                "seed": seed,
                "method": method,
                "best validation AUPRC": float(history["validation AUPRC"].max()),
                "best epoch": int(history.loc[history["validation AUPRC"].idxmax(), "epoch"]),
                "test fraud count": int(y_test.sum()),
                "test legitimate count": int((y_test == 0).sum()),
            })
            rows.append(metrics)
            print(
                f"Seed {seed} | {method} | "
                f"AUPRC {metrics['AUPRC']:.4f} | "
                f"F1 {metrics['F1']:.4f}"
            )

    results = pd.DataFrame(rows)
    metric_columns = [
        "AUPRC",
        "AUROC",
        "F1",
        "MCC",
        "Precision",
        "Recall",
        "Specificity",
        "Balanced accuracy",
        "FPR",
        "FNR",
        "best validation AUPRC",
        "best epoch",
    ]
    summaries = {}
    for method, method_results in results.groupby("method"):
        summaries[method] = summarize_seed_metrics(method_results, metric_columns)
        print(f"\n--- {method}: multi-seed summary ---")
        print(summaries[method].round(4))
    return results, summaries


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
    print("\n--- Comparație pe Setul de Test ---")
    print(df_comp.round(4).to_string())
    return df_comp, vqc_val_scores, vqc_test_scores, vqc_thresh


def run_multi_seed_evaluation(
    df: pd.DataFrame,
    seeds: list = SEEDS,
    n_qubits: int = N_QUBITS,
    model=None,
    init=None,
    epochs: int = EPOCHS,
    undersample_ratio: float = 1.0,
):
    """Rulează antrenarea și evaluarea pe mai multe seed-uri (undersampling + inițializare) pentru statistici robuste."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df, seed=SEED)
    rows = []

    for s in seeds:
        X_b, y_b = undersample(
            X_train,
            y_train,
            seed=s,
            ratio=undersample_ratio,
        )
        enc = AngleEncoder(n_qubits, s).fit(X_train)
        Z_b, Z_v, Z_t = enc.transform(X_b), enc.transform(X_val), enc.transform(X_test)

        w, _ = train_vqc(Z_b, y_b, Z_v, y_val, seed=s, model=model, init=init, epochs=epochs, verbose=False)
        val_scores = predict(Z_v, w, model=model)
        test_scores = predict(Z_t, w, model=model)
        thresh = best_f1_threshold(y_val, val_scores)

        metrics = evaluate_predictions(y_test, test_scores, thresh)
        metrics["seed"] = s
        rows.append(metrics)
        print(f"Seed {s} -> Test AUPRC: {metrics['AUPRC']:.4f} | F1: {metrics['F1']:.4f} | MCC: {metrics['MCC']:.4f}")

    df_seeds = pd.DataFrame(rows).set_index("seed")
    print("\nMedia și deviația standard pe seed-uri:")
    print(df_seeds[["AUPRC", "AUROC", "F1", "MCC", "Precision", "Recall"]].agg(["mean", "std"]).round(4))
    return df_seeds


def compare_undersampling_ratios(
    df: pd.DataFrame,
    ratios: list = UNDERSAMPLE_RATIOS,
    seeds: list = SEEDS,
    n_qubits: int = N_QUBITS,
    epochs: int = EPOCHS,
):
    """Compară mai multe rapoarte de undersampling folosind aceleași seed-uri."""
    if not ratios:
        raise ValueError("ratios trebuie să conțină cel puțin un raport.")

    summaries = []
    for ratio in ratios:
        results = run_multi_seed_evaluation(
            df,
            seeds=seeds,
            n_qubits=n_qubits,
            epochs=epochs,
            undersample_ratio=ratio,
        )
        summary = results[
            ["AUPRC", "AUROC", "F1", "MCC", "Precision", "Recall"]
        ].agg(["mean", "std"])
        summary["undersample_ratio"] = ratio
        summary = summary.reset_index().rename(columns={"index": "metric"})
        summaries.append(summary)

    return pd.concat(summaries, ignore_index=True)


# ==============================================================================
# 6. COSTUL PE HARDWARE CUANTIC REAL & SIMULAREA ZGOMOTULUI
# ==============================================================================
def compute_hardware_cost_ledger(
    n_train_examples: int,
    n_val_examples: int,
    n_params: int = (ANSATZ_REPS + 1) * N_QUBITS * 2,
    epochs: int = EPOCHS,
    shots_per_exec: int = SHOTS_PER_EXECUTION,
    ga_population_size: int = 0,
    ga_generations: int = 0,
    ga_fitness_samples: int | None = None,
    ga_validation_samples: int | None = None,
    validation_samples: int | None = None,
    validation_interval: int = 1,
    runs: int = 1,
):
    """Calculează execuțiile planificate, inclusiv GA și numărul de rulări."""
    execs_per_train_example = 1 + 2 * n_params
    train_execs_per_epoch = n_train_examples * execs_per_train_example
    val_samples = n_val_examples if validation_samples is None else min(
        validation_samples,
        n_val_examples,
    )
    val_execs_per_epoch = val_samples
    validation_evaluations = (
        (epochs + validation_interval - 1) // validation_interval
        if validation_interval > 1
        else epochs
    )
    adam_execs = epochs * train_execs_per_epoch + validation_evaluations * val_execs_per_epoch
    ga_samples = n_train_examples if ga_fitness_samples is None else min(
        ga_fitness_samples,
        n_train_examples,
    )
    ga_val_samples = 0 if ga_validation_samples is None else min(
        ga_validation_samples,
        n_val_examples,
    )
    ga_evaluations = (
        ga_population_size * (ga_generations + 1) + 1
        if ga_population_size and ga_generations
        else 0
    )
    ga_execs = ga_evaluations * (ga_samples + ga_val_samples)
    total_execs = runs * adam_execs + ga_execs
    total_shots = total_execs * shots_per_exec

    ledger = {
        "trainable_parameters": n_params,
        "execs_per_train_example": execs_per_train_example,
        "train_execs_per_epoch": train_execs_per_epoch,
        "val_execs_per_epoch": val_execs_per_epoch,
        "validation_evaluations": validation_evaluations,
        "validation_interval": validation_interval,
        "planned_adam_execs_per_run": adam_execs,
        "ga_execs": ga_execs,
        "ga_fitness_samples": ga_samples,
        "ga_validation_samples": ga_val_samples,
        "training_runs": runs,
        "total_execs": total_execs,
        "total_shots": total_shots,
    }
    print("\n--- Buget de Execuție Hardware ---")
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
    noisy_fn = qml.noise.insert(decomp_fn, qml.DepolarizingChannel, p_depol, position="all")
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
    print("\n--- Studiu de Robustețe la Zgomot ---")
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


def run_noise_seed_grid(
    df: pd.DataFrame,
    seeds: list = SEEDS,
    noise_levels: list = NOISE_LEVELS,
    history_path: Path = HISTORY_FILE,
    max_eval_samples: int = MAX_VALIDATION_SAMPLES,
):
    """Compară Adam baseline cu Adam light-cone pe aceleași seed-uri și date."""
    if not seeds:
        raise ValueError("seeds trebuie să conțină cel puțin un seed.")
    if any(level < 0 or level > 1 for level in noise_levels):
        raise ValueError("noise_levels trebuie să fie în intervalul [0, 1].")

    architectures = [
        ("Adam baseline", fraud_probability, init_weights, vqc),
    ]
    if RUN_ARCHITECTURE_COMPARISON:
        architectures.append(
            ("Adam light cone", light_cone_fraud_probability,
             init_light_cone_weights, light_cone_vqc)
        )

    rows = []
    with history_path.open("a", encoding="utf-8") as history_file:
        history_file.write("\n\n")
        history_file.write("Adam architecture/noise comparison\n")
        history_file.write(f"Seeds: {list(seeds)}\n")
        history_file.write(f"Noise levels: {list(noise_levels)}\n\n")
        history_file.write(
            f"Undersample ratio: {TRAIN_UNDERSAMPLE_RATIO}\n"
            f"Fraud loss weight: {FRAUD_LOSS_WEIGHT}\n\n"
        )
        for architecture, _, init, circuit_body in architectures:
            resource_weights = init(SEED)
            resource_counts = gate_counts(
                circuit_body,
                torch.zeros(N_QUBITS, dtype=torch.float64),
                resource_weights,
                n_qubits=N_QUBITS,
            )
            history_file.write(
                f"{architecture} resources: "
                f"parameters={resource_weights.numel()}, "
                f"gates={sum(resource_counts.values())}, "
                f"gate_types={dict(resource_counts)}\n"
            )
        history_file.write("\n")

        for seed in seeds:
            with redirect_stdout(StringIO()):
                data = prepare_data(
                    df,
                    n_qubits=N_QUBITS,
                    seed=seed,
                    undersample_ratio=TRAIN_UNDERSAMPLE_RATIO,
                )
            history_file.write(f"=== seed={seed} ===\n")
            for architecture, model, init, circuit_body in architectures:
                print(f"Seed {seed}/{len(seeds)}: training {architecture}...")
                with redirect_stdout(StringIO()):
                    weights, history = train_vqc(
                        data["Z_bal"], data["y_bal"],
                        data["Z_val"], data["y_val"],
                        seed=seed,
                        model=model,
                        init=init,
                        epochs=EPOCHS,
                        lr=LEARNING_RATE,
                        patience=EARLY_STOPPING_PATIENCE,
                        optimizer_name="adam",
                        fraud_loss_weight=FRAUD_LOSS_WEIGHT,
                        noise_levels=TRAIN_NOISE_LEVELS if ROBUST_TRAINING else None,
                        circuit_body_fn=circuit_body,
                        verbose=False,
                    )

                history_file.write(f"-- {architecture} training history --\n")
                history_file.write(history.to_string(index=False))
                history_file.write("\n")

                clean_val_scores = predict(data["Z_val"], weights, model=model)
                clean_threshold = best_f1_threshold(data["y_val"], clean_val_scores)
                history_for_best = history.dropna(subset=["validation AUPRC"])
                best_validation_ap = float(history_for_best["validation AUPRC"].max())

                for noise_level in noise_levels:
                    Z_val_eval, y_val_eval = stratified_subset(
                        data["Z_val"], data["y_val"], max_eval_samples, seed
                    )
                    Z_test_eval, y_test_eval = stratified_subset(
                        data["Z_test"], data["y_test"], max_eval_samples, seed
                    )
                    if noise_level == 0:
                        noisy_val_scores = predict(Z_val_eval, weights, model=model)
                        noisy_test_scores = predict(Z_test_eval, weights, model=model)
                    else:
                        noisy_model = make_noisy_model(
                            noise_level,
                            circuit_body_fn=circuit_body,
                        )
                        noisy_val_scores = predict(
                            Z_val_eval, weights, model=noisy_model, chunk=1000
                        )
                        noisy_test_scores = predict(
                            Z_test_eval, weights, model=noisy_model, chunk=1000
                        )

                    noisy_threshold = best_f1_threshold(y_val_eval, noisy_val_scores)
                    metrics = evaluate_predictions(
                        y_test_eval, noisy_test_scores, noisy_threshold
                    )
                    metrics.update({
                        "seed": seed,
                        "architecture": architecture,
                        "optimizer": "Adam",
                        "noise_p": noise_level,
                        "undersample_ratio": TRAIN_UNDERSAMPLE_RATIO,
                        "fraud_loss_weight": FRAUD_LOSS_WEIGHT,
                        "Clean threshold": clean_threshold,
                        "best_validation_AUPRC": best_validation_ap,
                    })
                    rows.append(metrics)
                    history_file.write(
                        f"{architecture} p={noise_level} metrics: "
                        f"{pd.Series(metrics).to_dict()}\n"
                    )

            print(f"Seed {seed}/{len(seeds)}: complete")

    results = pd.DataFrame(rows)
    summary_columns = ["AUPRC", "AUROC", "F1", "MCC", "Precision", "Recall", "FNR"]
    summary = (
        results.groupby(["noise_p", "architecture"])[summary_columns]
        .agg(["mean", "std"])
        .round(4)
    )
    with history_path.open("a", encoding="utf-8") as history_file:
        history_file.write("\n=== Summary mean/std ===\n")
        history_file.write(summary.to_string())
        history_file.write("\n")

    print(f"\nHistory saved to: {history_path.resolve()}")
    print("\n--- Multi-seed summary ---")
    print(summary.to_string())
    return results, summary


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


def print_training_history(history: pd.DataFrame):
    """Afișează evoluția pe epoci și diferența față de epoca precedentă."""
    configure_console_encoding()
    required_columns = {"epoch", "train loss", "validation AUPRC"}
    missing = required_columns.difference(history.columns)
    if missing:
        raise ValueError(
            f"Istoricul nu conține coloanele necesare: {sorted(missing)}"
        )

    display_columns = ["epoch", "train loss", "validation AUPRC"]
    if "learning rate" in history.columns:
        display_columns.append("learning rate")
    table = history[display_columns].copy()
    table["loss change"] = table["train loss"].diff()
    table["AUPRC change"] = table["validation AUPRC"].diff()
    table = table.rename(
        columns={
            "epoch": "Epoch",
            "train loss": "Train loss",
            "validation AUPRC": "Validation AUPRC",
            "loss change": "Loss change",
            "AUPRC change": "AUPRC change",
            "learning rate": "Learning rate",
        }
    )

    print("\n--- Istoric antrenare ---")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    best_row = history.loc[history["validation AUPRC"].idxmax()]
    print(
        f"\nCea mai bună epocă după validation AUPRC: "
        f"{int(best_row['epoch'])} "
        f"({best_row['validation AUPRC']:.6f})"
    )
    return table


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
    configure_console_encoding()
    set_seed(SEED)
    print(f"Mediu: pennylane {qml.__version__} | torch {torch.__version__}")

    # 1. Încărcare și preprocesare date
    df = load_dataset(sample_fraction=SAMPLE_FRACTION)
    if RUN_NOISE_SEED_GRID:
        run_noise_seed_grid(
            df,
            seeds=SEEDS,
            noise_levels=NOISE_LEVELS,
            history_path=HISTORY_FILE,
            max_eval_samples=MAX_VALIDATION_SAMPLES,
        )
        return
    data = prepare_data(
        df,
        n_qubits=N_QUBITS,
        seed=SEED,
        undersample_ratio=TRAIN_UNDERSAMPLE_RATIO,
    )

    # 2. Calculul costului pe hardware pentru arhitectura de bază
    compute_hardware_cost_ledger(
        n_train_examples=len(data["y_bal"]),
        n_val_examples=len(data["y_val"]),
        validation_samples=MAX_VALIDATION_SAMPLES,
        validation_interval=VALIDATION_INTERVAL,
        ga_population_size=GA_POPULATION_SIZE if USE_GENETIC_INITIALIZATION else 0,
        ga_generations=GA_GENERATIONS if USE_GENETIC_INITIALIZATION else 0,
        ga_fitness_samples=2000,
        runs=1,
    )

    # 3. Genetic initialization followed by Adam fine-tuning
    initial_weights = None
    if USE_GENETIC_INITIALIZATION:
        print("\n--- Genetic initialization enabled: GA + Adam ---")
        initial_weights = genetic_initialize_vqc(
            data["Z_bal"],
            data["y_bal"],
            seed=SEED,
            population_size=GA_POPULATION_SIZE,
            generations=GA_GENERATIONS,
            mutation_std=GA_MUTATION_STD,
            elite_count=GA_ELITE_COUNT,
            verbose=True,
        )
    else:
        print("\n--- Genetic initialization disabled: Adam only ---")

    best_weights, history = train_vqc(
        data["Z_bal"],
        data["y_bal"],
        data["Z_val"],
        data["y_val"],
        seed=SEED,
        epochs=EPOCHS,
        patience=EARLY_STOPPING_PATIENCE,
        optimizer_name="adam",
        fraud_loss_weight=FRAUD_LOSS_WEIGHT,
        noise_levels=TRAIN_NOISE_LEVELS if ROBUST_TRAINING else None,
        initial_weights=initial_weights,
        verbose=True,
    )
    print_training_history(history)

    # 4. Evaluare pe setul de test și comparație cu Regresia Logistică
    df_comp, val_scores, test_scores, best_thresh = compare_with_classical_baseline(data, best_weights)

    if RUN_MULTI_SEED_COMPARISON:
        compare_initializations_across_seeds(
            df,
            seeds=SEEDS,
            n_qubits=N_QUBITS,
            epochs=EPOCHS,
            patience=EARLY_STOPPING_PATIENCE,
        )

    # 5. Opțiuni suplimentare pentru experimente (decomentează după nevoie):
    # plot_training_history(history)
    # evaluate_noise_robustness(data, best_weights, test_scores, best_thresh, max_eval_samples=2000)
    # run_multi_seed_evaluation(df, seeds=SEEDS)

    # Exemplu de rulare a unui experiment Task 2:
    # exp = CustomVQCExperiment(n_qubits=N_QUBITS, encoding_type="angle", ansatz_type="strongly", ansatz_reps=2)
    # exp.run(data, verbose=True)


if __name__ == "__main__":
    main()
