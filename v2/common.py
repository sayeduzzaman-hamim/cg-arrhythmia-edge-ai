"""Shared code for the V2 pipeline, locked by v2/PREREG_V2.md (commit 141e98e).

Every v2 script imports from this file, so the locked metric and the locked
model are each defined exactly once.

Run `python v2/common.py` to check the environment, the data file hash,
the data counts and the metric self-test.
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Paths and locked constants (PREREG Sections 2, 3, 6, 9)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "mitbih_aami_rr_v2_recordwise.npz"
ARTIFACT_DIR = REPO_ROOT / "v2_artifacts"  # not committed; add to .gitignore
DATA_SHA256 = "3D97B3ECD0603DE03E53F78AAC28374E74E0E812663D5BA73B30A3DAAA79457E"

N_CLASSES = 5
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
Q_CLASS = 4
PRIMARY_LABELS = [0, 1, 2, 3]  # N, S, V, F
BEAT_LEN = 256
RR_DIM = 4

SEEDS = [42, 123, 456, 789, 2024]
MAX_EPOCHS = 30
PATIENCE = 7
TRAIN_BATCH = 256
EVAL_BATCH = 512

EXPERIMENTS = [
    {"name": "A_ECG_CE", "use_rr": False, "use_se": False, "gamma": 0.0},
    {"name": "B_ECG_RR_CE", "use_rr": True, "use_se": False, "gamma": 0.0},
    {"name": "C_ECG_Focal", "use_rr": False, "use_se": False, "gamma": 2.0},
    {"name": "D_ECG_RR_Focal", "use_rr": True, "use_se": False, "gamma": 2.0},
    {"name": "E_SE_RR_Focal", "use_rr": True, "use_se": True, "gamma": 2.0},
]

# Counts from the locked data audit. A different file stops the run.
EXPECTED = {
    "train": {"n": 40180, "counts": [35908, 730, 3154, 380, 8], "records": 17},
    "val": {"n": 10797, "counts": [9916, 213, 634, 34, 0], "records": 5},
    "test": {"n": 49668, "counts": [44218, 1836, 3219, 388, 7], "records": 22},
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Reproducibility and provenance
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def current_git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment_info() -> dict:
    import scipy
    import sklearn

    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "git_commit": current_git_commit(),
    }


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ---------------------------------------------------------------------------
# Data (PREREG Section 2)
# ---------------------------------------------------------------------------
def load_dataset(path: Path = DATA_PATH, check_hash: bool = True) -> dict:
    """Load the locked V2 dataset and scale RR features with DS1-Train statistics only."""
    if check_hash:
        digest = sha256_file(path)
        if digest != DATA_SHA256:
            raise RuntimeError(f"Data hash mismatch: got {digest}, locked {DATA_SHA256}")

    d = np.load(path, allow_pickle=True)
    splits, records = {}, {}
    for name in ("train", "val", "test"):
        X = d[f"X_{name}"].astype(np.float32)
        RR = d[f"RR_{name}"].astype(np.float32)
        y = d[f"y_{name}"].astype(np.int64)
        records[name] = {str(r) for r in d[f"rec_{name}"]}
        exp = EXPECTED[name]

        if X.shape[1] != BEAT_LEN or RR.shape[1] != RR_DIM:
            raise RuntimeError(f"{name}: unexpected shapes {X.shape}, {RR.shape}")
        counts = np.bincount(y, minlength=N_CLASSES).tolist()
        if len(y) != exp["n"] or counts != exp["counts"]:
            raise RuntimeError(f"{name}: counts {counts} do not match the lock")
        if len(records[name]) != exp["records"]:
            raise RuntimeError(f"{name}: {len(records[name])} records, expected {exp['records']}")
        if not (np.isfinite(X).all() and np.isfinite(RR).all()):
            raise RuntimeError(f"{name}: non-finite values found")
        splits[name] = {"X": X, "RR": RR, "y": y}

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if records[a] & records[b]:
            raise RuntimeError(f"Record overlap between {a} and {b}")

    # Same formula as v2_02: mean and std from DS1 Train, plus 1e-8 on the std.
    tr_rr = splits["train"]["RR"]
    rr_mean = tr_rr.mean(axis=0).astype(np.float32)
    rr_std = (tr_rr.std(axis=0) + 1e-8).astype(np.float32)
    for name in splits:
        splits[name]["RR"] = ((splits[name]["RR"] - rr_mean) / rr_std).astype(np.float32)

    return {"splits": splits, "rr_mean": rr_mean, "rr_std": rr_std}


def class_weights_from_counts(counts) -> np.ndarray:
    """Clipped inverse-frequency weights (v2_02): clip(N / (5 * n_c), 1, 15)."""
    counts = np.asarray(counts, dtype=np.float32)
    total = float(counts.sum())
    return np.clip(total / (5.0 * np.maximum(counts, 1.0)), 1.0, 15.0).astype(np.float32)


def make_dataset(X, RR, y) -> TensorDataset:
    return TensorDataset(
        torch.tensor(X[:, None, :], dtype=torch.float32),
        torch.tensor(RR, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )


def make_train_loader(X, RR, y, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(make_dataset(X, RR, y), batch_size=TRAIN_BATCH, shuffle=True, generator=g)


def make_eval_loader(X, RR, y) -> DataLoader:
    return DataLoader(make_dataset(X, RR, y), batch_size=EVAL_BATCH, shuffle=False)


# ---------------------------------------------------------------------------
# Model (copied from v2_02, lines 59-142)
# ---------------------------------------------------------------------------
class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        w = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(w)))).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=2, use_se=False):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch) if use_se else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = F.relu(out + self.shortcut(x))
        return out


class ControlledECGNet(nn.Module):
    def __init__(self, use_rr=True, use_se=False, num_classes=N_CLASSES):
        super().__init__()
        self.use_rr = use_rr
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.block1 = ResBlock1D(32, 32, kernel_size=5, stride=2, use_se=use_se)
        self.block2 = ResBlock1D(32, 64, kernel_size=5, stride=2, use_se=use_se)
        self.block3 = ResBlock1D(64, 128, kernel_size=3, stride=2, use_se=use_se)
        self.pool = nn.AdaptiveAvgPool1d(1)

        if use_rr:
            self.rr_branch = nn.Sequential(
                nn.Linear(RR_DIM, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
            )
            feat_dim = 128 + 32
        else:
            self.rr_branch = None
            feat_dim = 128

        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_ecg, x_rr):
        h = self.stem(x_ecg)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        h = self.pool(h).squeeze(-1)
        if self.use_rr:
            r = self.rr_branch(x_rr)
            h = torch.cat([h, r], dim=1)
        return self.head(h)


def build_model(use_rr: bool, use_se: bool) -> ControlledECGNet:
    return ControlledECGNet(use_rr=use_rr, use_se=use_se).to(DEVICE)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Loss (copied from v2_02, lines 145-159)
# ---------------------------------------------------------------------------
class NormalizedFocalLoss(nn.Module):
    def __init__(self, weight, gamma=0.0):
        super().__init__()
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        alpha_t = self.weight[targets]
        if self.gamma > 0.0:
            pt = torch.exp(-ce)
            loss = alpha_t * ((1.0 - pt) ** self.gamma) * ce
        else:
            loss = alpha_t * ce
        return loss.sum() / (alpha_t.sum() + 1e-8)


# ---------------------------------------------------------------------------
# Prediction (PREREG Section 7.3)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader):
    model.eval()
    logits, labels = [], []
    for xb, rrb, yb in loader:
        logits.append(model(xb.to(DEVICE), rrb.to(DEVICE)).cpu().numpy())
        labels.append(yb.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def predict_labels(logits: np.ndarray, T: float = 1.0, bias=None) -> np.ndarray:
    """label = argmax((logits / T) + b). With b = 0 and T > 0 this is argmax(logits)."""
    scaled = logits / T
    if bias is not None:
        scaled = scaled + np.asarray(bias, dtype=np.float32)
    return scaled.argmax(axis=1)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Metrics (PREREG Sections 4 and 5)
# ---------------------------------------------------------------------------
def primary_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Locked primary metric.

    Samples whose true label is Q are removed. Predicted Q for a true N/S/V/F
    beat stays in and counts as a false negative for that class. Macro-F1 is
    computed over labels [0, 1, 2, 3].
    """
    keep = y_true != Q_CLASS
    yt, yp = y_true[keep], y_pred[keep]
    p, r, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=PRIMARY_LABELS, average=None, zero_division=0    )
    return {
        "n_eval": int(keep.sum()),
        "macro_f1_4": float(np.mean(f1)),
        "precision_4": p.tolist(),
        "recall_4": r.tolist(),
        "f1_4": f1.tolist(),
        "S_recall": float(r[1]),
        "V_recall": float(r[2]),
        "acc_4class_masked": float(accuracy_score(yt, yp)),
    }


def full_metrics(logits: np.ndarray, y_true: np.ndarray, T: float = 1.0, bias=None) -> dict:
    """Primary metric plus the secondary metrics from Section 5.

    PR-AUC uses softmax(logits / T) with no bias, on all samples including Q.
    Q has no validation samples, so the 5-class numbers are only meaningful on test.
    """
    y_pred = predict_labels(logits, T, bias)
    out = primary_scores(y_true, y_pred)

    labels5 = list(range(N_CLASSES))
    p5, r5, f5, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels5, average=None, zero_division=0    )
    probs = softmax_np(logits / T)
    pr_auc = {}
    for c, name in enumerate(CLASS_NAMES):
        y_bin = (y_true == c).astype(np.int32)
        pr_auc[name] = float(average_precision_score(y_bin, probs[:, c])) if y_bin.any() else None

    out.update({
        "macro_f1_5": float(np.mean(f5)),
        "precision_5": p5.tolist(),
        "recall_5": r5.tolist(),
        "f1_5": f5.tolist(),
        "acc_5class": float(accuracy_score(y_true, y_pred)),
        "confusion_5x5": confusion_matrix(y_true, y_pred, labels=labels5).tolist(),
        "q_predicted_for_nonq": int(((y_pred == Q_CLASS) & (y_true != Q_CLASS)).sum()),
        "pr_auc": pr_auc,
    })
    return out


# ---------------------------------------------------------------------------
# Self-test and environment check
# ---------------------------------------------------------------------------
def _self_test_primary_metric() -> None:
    # Hand-checked: kept samples are idx 0,1,2,3,5,6.
    # N F1 = 0.5, S F1 = 0.6667, V F1 = 1.0, F F1 = 0.0 -> macro = 0.541667.
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 4])
    y_pred = np.array([0, 1, 2, 4, 4, 4, 0, 0])
    s = primary_scores(y_true, y_pred)
    assert s["n_eval"] == 6, s["n_eval"]
    assert abs(s["macro_f1_4"] - 0.5416667) < 1e-6, s["macro_f1_4"]
    assert abs(s["S_recall"] - 0.5) < 1e-9, s["S_recall"]
    assert abs(s["V_recall"] - 1.0) < 1e-9, s["V_recall"]
    print("primary metric self-test: OK")


def _main() -> None:
    print("Environment:")
    for k, v in environment_info().items():
        print(f"  {k}: {v}")

    digest = sha256_file(DATA_PATH)
    status = "OK" if digest == DATA_SHA256 else "MISMATCH"
    print(f"Data file SHA-256: {digest} ({status})")

    ds = load_dataset(check_hash=False)
    for name, sp in ds["splits"].items():
        counts = np.bincount(sp["y"], minlength=N_CLASSES).tolist()
        print(f"  {name}: n={len(sp['y'])} counts={counts}")
    print(f"  RR mean: {ds['rr_mean'].round(4).tolist()}")
    print(f"  RR std:  {ds['rr_std'].round(4).tolist()}")

    _self_test_primary_metric()


if __name__ == "__main__":
    _main()