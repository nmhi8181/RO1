from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(r"D:\codex\mythesis")
DATA_PATH = ROOT / "dataset.csv"
EXP_DIR = ROOT / "experiments" / "section_3_7_hybrid_suite_2026-04-06"
OUT_DIR = EXP_DIR / "outputs"
TABLE_DIR = EXP_DIR / "tables"
LOG_DIR = EXP_DIR / "logs"

OUTER_FOLDS = 5
OUTER_RANDOM_STATE = 42
VAL_SIZE = 0.10
RARE_CLASS_THRESHOLD = 15
DEEP_SEEDS = [42, 52, 62]
MAX_EPOCHS = 30
PATIENCE = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DIRTY_ZERO_COLS = ["STRATUM", "SISBEN", "REVENUE", "JOB"]
LEAKAGE_COLS = [
    "Cod_SPro",
    "UNIVERSITY",
    "QR_PRO",
    "CR_PRO",
    "CC_PRO",
    "ENG_PRO",
    "WC_PRO",
    "FEP_PRO",
    "G_SC",
    "PERCENTILE",
    "2ND_DECILE",
    "QUARTILE",
    "SEL",
    "SEL_IHE",
]
DROP_ALWAYS = ["Unnamed: 9", "COD_S11"]
TARGET_COL = "ACADEMIC_PROGRAM"

STATIC_FEATURES = [
    "GENDER",
    "EDU_FATHER",
    "EDU_MOTHER",
    "OCC_FATHER",
    "OCC_MOTHER",
    "STRATUM",
    "SISBEN",
    "PEOPLE_HOUSE",
    "INTERNET",
    "TV",
    "COMPUTER",
    "WASHING_MCH",
    "MIC_OVEN",
    "CAR",
    "DVD",
    "FRESH",
    "PHONE",
    "MOBILE",
    "REVENUE",
    "JOB",
    "SCHOOL_NAT",
    "SCHOOL_TYPE",
]
ACADEMIC_FEATURES = ["MAT_S11", "CR_S11", "CC_S11", "BIO_S11", "ENG_S11"]

PROPOSED_MODEL = "proposed_hybrid"
DEEP_MODEL_ORDER = [
    "proposed_hybrid",
    "wide_deep_hybrid",
    "mlp_1dcnn_hybrid",
    "tabtransformer_mlp_hybrid",
]
ALL_MODEL_ORDER = DEEP_MODEL_ORDER + ["neural_gb_hybrid_ensemble"]
MODEL_LABELS = {
    "proposed_hybrid": "Proposed Hybrid",
    "wide_deep_hybrid": "Wide & Deep Hybrid",
    "mlp_1dcnn_hybrid": "MLP + 1D-CNN Hybrid",
    "tabtransformer_mlp_hybrid": "TabTransformer + MLP Hybrid",
    "neural_gb_hybrid_ensemble": "Neural + Gradient Boosting Ensemble",
}

for path in [OUT_DIR, TABLE_DIR, LOG_DIR]:
    path.mkdir(parents=True, exist_ok=True)


@dataclass
class FoldBundle:
    x_static_train: np.ndarray
    x_static_val: np.ndarray
    x_static_test: np.ndarray
    x_acad_train: np.ndarray
    x_acad_val: np.ndarray
    x_acad_test: np.ndarray
    x_all_train: np.ndarray
    x_all_val: np.ndarray
    x_all_test: np.ndarray
    x_cat_train: np.ndarray
    x_cat_val: np.ndarray
    x_cat_test: np.ndarray
    x_num_train: np.ndarray
    x_num_val: np.ndarray
    x_num_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    class_weights: np.ndarray
    sample_weights_train: np.ndarray
    cat_cardinalities: list[int]
    n_classes: int


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bootstrap_ci(values: list[float], n_boot: int = 5000, alpha: float = 0.05, seed: int = 123) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        means[i] = rng.choice(arr, size=arr.size, replace=True).mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def load_dataset() -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(DATA_PATH, encoding="latin1")
    original_rows = int(df.shape[0])
    original_classes = int(df[TARGET_COL].nunique())

    for col in DIRTY_ZERO_COLS:
        if col in df.columns:
            df[col] = df[col].replace("0", np.nan).fillna("Unknown")

    drop_cols = [c for c in DROP_ALWAYS + LEAKAGE_COLS if c in df.columns]
    df = df.drop(columns=drop_cols)
    df = df[STATIC_FEATURES + ACADEMIC_FEATURES + [TARGET_COL]].copy()

    for col in STATIC_FEATURES:
        df[col] = df[col].astype(str).fillna("Unknown")
    for col in ACADEMIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=ACADEMIC_FEATURES + [TARGET_COL]).reset_index(drop=True)
    raw_counts = df[TARGET_COL].value_counts()
    rare_classes = raw_counts[raw_counts < RARE_CLASS_THRESHOLD].index.tolist()
    df["target_clean"] = df[TARGET_COL].where(~df[TARGET_COL].isin(rare_classes), "OTHER_RARE")

    info = {
        "original_rows": original_rows,
        "analysis_rows": int(df.shape[0]),
        "original_classes": original_classes,
        "analysis_classes": int(df["target_clean"].nunique()),
        "rare_classes_merged": rare_classes,
        "feature_count_static": len(STATIC_FEATURES),
        "feature_count_academic": len(ACADEMIC_FEATURES),
        "feature_count_total": len(STATIC_FEATURES) + len(ACADEMIC_FEATURES),
    }
    return df, info


def make_dense_preprocessor() -> ColumnTransformer:
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipe, STATIC_FEATURES),
            ("num", numeric_pipe, ACADEMIC_FEATURES),
        ],
        remainder="drop",
    )


def fit_category_mappings(train_df: pd.DataFrame) -> tuple[list[dict[str, int]], list[int]]:
    mappings = []
    cardinalities = []
    for col in STATIC_FEATURES:
        levels = list(pd.Series(train_df[col].astype(str)).dropna().unique())
        mapping = {level: idx + 1 for idx, level in enumerate(levels)}
        mappings.append(mapping)
        cardinalities.append(len(mapping) + 1)
    return mappings, cardinalities


def transform_categories(df: pd.DataFrame, mappings: list[dict[str, int]]) -> np.ndarray:
    encoded_cols = []
    for col, mapping in zip(STATIC_FEATURES, mappings):
        encoded = df[col].astype(str).map(mapping).fillna(0).astype(np.int64).to_numpy()
        encoded_cols.append(encoded)
    return np.stack(encoded_cols, axis=1)


def prepare_fold_bundle(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int, label_encoder: LabelEncoder) -> FoldBundle:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=seed)
    train_idx, val_idx = next(splitter.split(train_df, train_df["target_clean"]))
    train_sub = train_df.iloc[train_idx].reset_index(drop=True)
    val_sub = train_df.iloc[val_idx].reset_index(drop=True)

    dense_preprocessor = make_dense_preprocessor()
    x_all_train = dense_preprocessor.fit_transform(train_sub[STATIC_FEATURES + ACADEMIC_FEATURES]).astype(np.float32)
    x_all_val = dense_preprocessor.transform(val_sub[STATIC_FEATURES + ACADEMIC_FEATURES]).astype(np.float32)
    x_all_test = dense_preprocessor.transform(test_df[STATIC_FEATURES + ACADEMIC_FEATURES]).astype(np.float32)

    static_dim = x_all_train.shape[1] - len(ACADEMIC_FEATURES)
    x_static_train = x_all_train[:, :static_dim]
    x_static_val = x_all_val[:, :static_dim]
    x_static_test = x_all_test[:, :static_dim]

    x_num_train = x_all_train[:, static_dim:]
    x_num_val = x_all_val[:, static_dim:]
    x_num_test = x_all_test[:, static_dim:]
    x_acad_train = x_num_train.reshape(-1, len(ACADEMIC_FEATURES), 1).astype(np.float32)
    x_acad_val = x_num_val.reshape(-1, len(ACADEMIC_FEATURES), 1).astype(np.float32)
    x_acad_test = x_num_test.reshape(-1, len(ACADEMIC_FEATURES), 1).astype(np.float32)

    cat_mappings, cat_cardinalities = fit_category_mappings(train_sub)
    x_cat_train = transform_categories(train_sub, cat_mappings)
    x_cat_val = transform_categories(val_sub, cat_mappings)
    x_cat_test = transform_categories(test_df, cat_mappings)

    y_train = label_encoder.transform(train_sub["target_clean"]).astype(np.int64)
    y_val = label_encoder.transform(val_sub["target_clean"]).astype(np.int64)
    y_test = label_encoder.transform(test_df["target_clean"]).astype(np.int64)

    class_counts = np.bincount(y_train, minlength=len(label_encoder.classes_)).astype(np.float32)
    class_weights = class_counts.sum() / np.clip(class_counts, a_min=1.0, a_max=None)
    class_weights = class_weights / class_weights.mean()
    sample_weights_train = class_weights[y_train].astype(np.float32)

    return FoldBundle(
        x_static_train=x_static_train.astype(np.float32),
        x_static_val=x_static_val.astype(np.float32),
        x_static_test=x_static_test.astype(np.float32),
        x_acad_train=x_acad_train,
        x_acad_val=x_acad_val,
        x_acad_test=x_acad_test,
        x_all_train=x_all_train,
        x_all_val=x_all_val,
        x_all_test=x_all_test,
        x_cat_train=x_cat_train.astype(np.int64),
        x_cat_val=x_cat_val.astype(np.int64),
        x_cat_test=x_cat_test.astype(np.int64),
        x_num_train=x_num_train.astype(np.float32),
        x_num_val=x_num_val.astype(np.float32),
        x_num_test=x_num_test.astype(np.float32),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        class_weights=class_weights.astype(np.float32),
        sample_weights_train=sample_weights_train,
        cat_cardinalities=cat_cardinalities,
        n_classes=len(label_encoder.classes_),
    )


class StaticEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.padding,
        )
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return self.dropout(self.activation(out))


class AcademicTCNLSTMEncoder(nn.Module):
    def __init__(self, seq_input_dim: int = 1, tcn_channels: int = 32, lstm_hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.tcn1 = CausalConv1d(seq_input_dim, 16, kernel_size=2, dilation=1, dropout=dropout)
        self.tcn2 = CausalConv1d(16, tcn_channels, kernel_size=2, dilation=2, dropout=dropout)
        self.lstm = nn.LSTM(input_size=tcn_channels, hidden_size=lstm_hidden, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.tcn1(x)
        x = self.tcn2(x)
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        return out[:, -1, :]


class AcademicCNNEncoder(nn.Module):
    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveMaxPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.net(x)
        return x.squeeze(-1)


class ProposedHybridNet(nn.Module):
    def __init__(self, static_input_dim: int, n_classes: int):
        super().__init__()
        self.static_encoder = StaticEncoder(static_input_dim, latent_dim=64, dropout=0.3)
        self.academic_encoder = AcademicTCNLSTMEncoder(seq_input_dim=1, tcn_channels=32, lstm_hidden=32, dropout=0.2)
        self.fusion = nn.Sequential(
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x_static, x_acad, x_all, x_cat, x_num):
        z_static = self.static_encoder(x_static)
        z_acad = self.academic_encoder(x_acad)
        return self.classifier(self.fusion(torch.cat([z_static, z_acad], dim=1)))


class WideDeepHybridNet(nn.Module):
    def __init__(self, all_input_dim: int, n_classes: int):
        super().__init__()
        self.wide = nn.Linear(all_input_dim, n_classes)
        self.deep = nn.Sequential(
            nn.Linear(all_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x_static, x_acad, x_all, x_cat, x_num):
        return self.wide(x_all) + self.deep(x_all)


class MLP1DCNNHybridNet(nn.Module):
    def __init__(self, static_input_dim: int, n_classes: int):
        super().__init__()
        self.static_encoder = StaticEncoder(static_input_dim, latent_dim=64, dropout=0.3)
        self.academic_encoder = AcademicCNNEncoder(dropout=0.2)
        self.fusion = nn.Sequential(
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x_static, x_acad, x_all, x_cat, x_num):
        z_static = self.static_encoder(x_static)
        z_acad = self.academic_encoder(x_acad)
        return self.classifier(self.fusion(torch.cat([z_static, z_acad], dim=1)))


class TabTransformerMLPHybridNet(nn.Module):
    def __init__(self, cat_cardinalities: list[int], num_numeric: int, n_classes: int, embed_dim: int = 16):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(cardinality, embed_dim) for cardinality in cat_cardinalities])
        self.column_embedding = nn.Parameter(torch.randn(1, len(cat_cardinalities), embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=64,
            dropout=0.2,
            activation="relu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.num_branch = nn.Sequential(
            nn.Linear(num_numeric, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x_static, x_acad, x_all, x_cat, x_num):
        token_embeddings = [emb(x_cat[:, idx]) for idx, emb in enumerate(self.embeddings)]
        tokens = torch.stack(token_embeddings, dim=1) + self.column_embedding
        transformed = self.transformer(tokens)
        categorical_repr = transformed.mean(dim=1)
        numeric_repr = self.num_branch(x_num)
        return self.classifier(self.fusion(torch.cat([categorical_repr, numeric_repr], dim=1)))


def make_deep_model(model_name: str, bundle: FoldBundle) -> nn.Module:
    if model_name == "proposed_hybrid":
        return ProposedHybridNet(static_input_dim=bundle.x_static_train.shape[1], n_classes=bundle.n_classes)
    if model_name == "wide_deep_hybrid":
        return WideDeepHybridNet(all_input_dim=bundle.x_all_train.shape[1], n_classes=bundle.n_classes)
    if model_name == "mlp_1dcnn_hybrid":
        return MLP1DCNNHybridNet(static_input_dim=bundle.x_static_train.shape[1], n_classes=bundle.n_classes)
    if model_name == "tabtransformer_mlp_hybrid":
        return TabTransformerMLPHybridNet(
            cat_cardinalities=bundle.cat_cardinalities,
            num_numeric=bundle.x_num_train.shape[1],
            n_classes=bundle.n_classes,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def make_loader(
    x_static: np.ndarray,
    x_acad: np.ndarray,
    x_all: np.ndarray,
    x_cat: np.ndarray,
    x_num: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    train_mode: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(x_static),
        torch.from_numpy(x_acad),
        torch.from_numpy(x_all),
        torch.from_numpy(x_cat),
        torch.from_numpy(x_num),
        torch.from_numpy(y),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=train_mode)


def evaluate_torch_model(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    logits_list = []
    y_list = []
    total_loss = 0.0
    total_n = 0
    criterion = getattr(model, "_criterion")
    with torch.no_grad():
        for x_static, x_acad, x_all, x_cat, x_num, y in loader:
            x_static = x_static.to(DEVICE)
            x_acad = x_acad.to(DEVICE)
            x_all = x_all.to(DEVICE)
            x_cat = x_cat.to(DEVICE)
            x_num = x_num.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x_static, x_acad, x_all, x_cat, x_num)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            total_n += y.size(0)
            logits_list.append(logits.cpu().numpy())
            y_list.append(y.cpu().numpy())
    logits_all = np.concatenate(logits_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    probs_all = torch.softmax(torch.from_numpy(logits_all), dim=1).numpy()
    return probs_all, y_all, total_loss / max(total_n, 1)


def train_deep_model(model_name: str, bundle: FoldBundle, seed: int) -> dict[str, object]:
    set_global_seed(seed)
    model = make_deep_model(model_name=model_name, bundle=bundle).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(bundle.class_weights, dtype=torch.float32, device=DEVICE))
    model._criterion = criterion

    lr = 8e-4 if model_name == "tabtransformer_mlp_hybrid" else 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_loader = make_loader(
        bundle.x_static_train,
        bundle.x_acad_train,
        bundle.x_all_train,
        bundle.x_cat_train,
        bundle.x_num_train,
        bundle.y_train,
        batch_size=128,
        train_mode=True,
    )
    val_loader = make_loader(
        bundle.x_static_val,
        bundle.x_acad_val,
        bundle.x_all_val,
        bundle.x_cat_val,
        bundle.x_num_val,
        bundle.y_val,
        batch_size=256,
        train_mode=False,
    )
    test_loader = make_loader(
        bundle.x_static_test,
        bundle.x_acad_test,
        bundle.x_all_test,
        bundle.x_cat_test,
        bundle.x_num_test,
        bundle.y_test,
        batch_size=256,
        train_mode=False,
    )

    best_state = None
    best_val_f1 = -math.inf
    best_val_loss = math.inf
    no_improve = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_losses = []
        for x_static, x_acad, x_all, x_cat, x_num, y in train_loader:
            x_static = x_static.to(DEVICE)
            x_acad = x_acad.to(DEVICE)
            x_all = x_all.to(DEVICE)
            x_cat = x_cat.to(DEVICE)
            x_num = x_num.to(DEVICE)
            y = y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x_static, x_acad, x_all, x_cat, x_num)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val_probs, val_true, val_loss = evaluate_torch_model(model, val_loader)
        val_pred = val_probs.argmax(axis=1)
        val_macro_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": float(val_loss),
                "val_macro_f1": float(val_macro_f1),
            }
        )

        improved = (val_macro_f1 > best_val_f1 + 1e-6) or (
            abs(val_macro_f1 - best_val_f1) <= 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = float(val_macro_f1)
            best_val_loss = float(val_loss)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            break

    elapsed = time.perf_counter() - started
    assert best_state is not None
    model.load_state_dict(best_state)

    val_probs, val_true, val_loss = evaluate_torch_model(model, val_loader)
    test_probs, test_true, test_loss = evaluate_torch_model(model, test_loader)
    test_pred = test_probs.argmax(axis=1)

    return {
        "val_probs": val_probs,
        "val_true": val_true,
        "test_probs": test_probs,
        "test_true": test_true,
        "test_pred": test_pred,
        "test_loss": float(test_loss),
        "metrics": classification_metrics(test_true, test_pred),
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "history": history,
        "elapsed_seconds": elapsed,
    }


def train_gb_branch(bundle: FoldBundle, seed: int) -> dict[str, object]:
    started = time.perf_counter()
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=6,
        max_iter=250,
        min_samples_leaf=20,
        l2_regularization=1e-3,
        random_state=seed,
        early_stopping=False,
    )
    sample_weight = compute_sample_weight(class_weight="balanced", y=bundle.y_train)
    model.fit(bundle.x_all_train, bundle.y_train, sample_weight=sample_weight)
    elapsed = time.perf_counter() - started
    return {
        "val_probs": model.predict_proba(bundle.x_all_val),
        "test_probs": model.predict_proba(bundle.x_all_test),
        "elapsed_seconds": elapsed,
    }


def tune_soft_voting(
    hybrid_val_probs: np.ndarray,
    gb_val_probs: np.ndarray,
    y_val: np.ndarray,
    hybrid_test_probs: np.ndarray,
    gb_test_probs: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    best_alpha = 0.5
    best_score = -math.inf
    for alpha in np.linspace(0.1, 0.9, 9):
        blended = alpha * hybrid_val_probs + (1.0 - alpha) * gb_val_probs
        pred = blended.argmax(axis=1)
        score = f1_score(y_val, pred, average="macro", zero_division=0)
        if score > best_score + 1e-9:
            best_alpha = float(alpha)
            best_score = float(score)
    return best_alpha, best_score, best_alpha * hybrid_test_probs + (1.0 - best_alpha) * gb_test_probs


def summarize_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric_cols = ["macro_f1", "balanced_accuracy", "macro_recall", "macro_precision", "weighted_f1", "accuracy"]
    for model_name, g in fold_results.groupby("model"):
        row = {"model": model_name, "n_folds": int(g.shape[0])}
        for metric in metric_cols:
            values = g[metric].tolist()
            lo, hi = bootstrap_ci(values)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        row["train_time_sec_mean"] = float(g["train_time_sec"].mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["model_label"] = summary["model"].map(MODEL_LABELS)
    return summary.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def build_oof_reports(oof: dict[str, dict[str, np.ndarray]], label_encoder: LabelEncoder) -> dict[str, dict[str, object]]:
    reports = {}
    label_ids = np.arange(len(label_encoder.classes_))
    label_names = label_encoder.classes_.tolist()
    for model_name, payload in oof.items():
        cm = confusion_matrix(payload["true"], payload["pred"], labels=label_ids)
        report = classification_report(
            payload["true"],
            payload["pred"],
            labels=label_ids,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )
        reports[model_name] = {
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }
    return reports


def compare_against_proposed(fold_results: pd.DataFrame) -> pd.DataFrame:
    proposed = fold_results[fold_results["model"] == PROPOSED_MODEL].sort_values("fold")["macro_f1"].to_numpy()
    rows = []
    seen = set()
    for model_name in [m for m in ALL_MODEL_ORDER if m != PROPOSED_MODEL]:
        scores = fold_results[fold_results["model"] == model_name].sort_values("fold")["macro_f1"].to_numpy()
        stat, pval = wilcoxon(scores, proposed, alternative="greater", zero_method="pratt")
        key = (model_name, PROPOSED_MODEL)
        if key not in seen:
            seen.add(key)
            rows.append(
                {
                    "comparison": f"{model_name} > {PROPOSED_MODEL}",
                    "model": model_name,
                    "reference_model": PROPOSED_MODEL,
                    "model_macro_f1_mean": float(scores.mean()),
                    "reference_macro_f1_mean": float(proposed.mean()),
                    "mean_difference": float((scores - proposed).mean()),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(pval),
                }
            )

    best_model = fold_results.groupby("model")["macro_f1"].mean().sort_values(ascending=False).index[0]
    best_scores = fold_results[fold_results["model"] == best_model].sort_values("fold")["macro_f1"].to_numpy()
    for model_name in [m for m in ALL_MODEL_ORDER if m != best_model]:
        scores = fold_results[fold_results["model"] == model_name].sort_values("fold")["macro_f1"].to_numpy()
        stat, pval = wilcoxon(best_scores, scores, alternative="greater", zero_method="pratt")
        key = (best_model, model_name)
        if key not in seen:
            seen.add(key)
            rows.append(
                {
                    "comparison": f"{best_model} > {model_name}",
                    "model": best_model,
                    "reference_model": model_name,
                    "model_macro_f1_mean": float(best_scores.mean()),
                    "reference_macro_f1_mean": float(scores.mean()),
                    "mean_difference": float((best_scores - scores).mean()),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(pval),
                }
            )
    return pd.DataFrame(rows)


def save_histories(histories: dict[str, list[dict[str, object]]]) -> None:
    for model_name, payload in histories.items():
        (LOG_DIR / f"{model_name}_training_history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_oof_table(oof: dict[str, dict[str, np.ndarray]], label_encoder: LabelEncoder) -> pd.DataFrame:
    reference_true = oof[PROPOSED_MODEL]["true"]
    df = pd.DataFrame(
        {
            "row_id": np.arange(reference_true.shape[0]),
            "true_id": reference_true,
            "true_label": label_encoder.inverse_transform(reference_true),
        }
    )
    for model_name in ALL_MODEL_ORDER:
        pred_ids = oof[model_name]["pred"]
        df[f"pred_id_{model_name}"] = pred_ids
        df[f"pred_{model_name}"] = label_encoder.inverse_transform(pred_ids)
    return df


def main() -> None:
    started = time.perf_counter()
    print(f"Running on device: {DEVICE}")
    print(f"PyTorch version: {torch.__version__}")

    df, info = load_dataset()
    label_encoder = LabelEncoder()
    label_encoder.fit(df["target_clean"])

    histories: dict[str, list[dict[str, object]]] = {name: [] for name in DEEP_MODEL_ORDER}
    oof = {name: {"true": np.zeros(len(df), dtype=int), "pred": np.zeros(len(df), dtype=int)} for name in ALL_MODEL_ORDER}
    rows = []
    alpha_logs = []

    splitter = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=OUTER_RANDOM_STATE)
    y = df["target_clean"].to_numpy()

    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(df, y), start=1):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        y_test_encoded = label_encoder.transform(test_df["target_clean"])

        for model_name in DEEP_MODEL_ORDER:
            seed_probs = []
            seed_times = []
            seed_histories = []
            ensemble_seed_probs = []
            ensemble_seed_times = []

            for seed in DEEP_SEEDS:
                seed_value = seed + fold_id
                bundle = prepare_fold_bundle(train_df, test_df, seed=seed_value, label_encoder=label_encoder)
                result = train_deep_model(model_name=model_name, bundle=bundle, seed=seed_value)

                seed_probs.append(result["test_probs"])
                seed_times.append(result["elapsed_seconds"])
                seed_histories.append(
                    {
                        "fold": fold_id,
                        "seed": seed,
                        "best_val_macro_f1": result["best_val_macro_f1"],
                        "best_val_loss": result["best_val_loss"],
                        "elapsed_seconds": result["elapsed_seconds"],
                        "history": result["history"],
                    }
                )

                if model_name == PROPOSED_MODEL:
                    gb_result = train_gb_branch(bundle=bundle, seed=1000 + seed_value)
                    alpha, val_macro_f1, ensemble_test_probs = tune_soft_voting(
                        hybrid_val_probs=result["val_probs"],
                        gb_val_probs=gb_result["val_probs"],
                        y_val=result["val_true"],
                        hybrid_test_probs=result["test_probs"],
                        gb_test_probs=gb_result["test_probs"],
                    )
                    ensemble_seed_probs.append(ensemble_test_probs)
                    ensemble_seed_times.append(result["elapsed_seconds"] + gb_result["elapsed_seconds"])
                    alpha_logs.append(
                        {
                            "fold": fold_id,
                            "seed": seed,
                            "alpha": alpha,
                            "val_macro_f1": val_macro_f1,
                            "hybrid_elapsed_seconds": result["elapsed_seconds"],
                            "gb_elapsed_seconds": gb_result["elapsed_seconds"],
                            "ensemble_elapsed_seconds": result["elapsed_seconds"] + gb_result["elapsed_seconds"],
                        }
                    )

            mean_probs = np.mean(np.stack(seed_probs, axis=0), axis=0)
            mean_pred = mean_probs.argmax(axis=1)
            rows.append(
                {
                    "model": model_name,
                    "fold": fold_id,
                    **classification_metrics(y_test_encoded, mean_pred),
                    "train_time_sec": float(np.mean(seed_times)),
                }
            )
            oof[model_name]["true"][test_idx] = y_test_encoded
            oof[model_name]["pred"][test_idx] = mean_pred
            histories[model_name].extend(seed_histories)

            if model_name == PROPOSED_MODEL:
                ensemble_mean_probs = np.mean(np.stack(ensemble_seed_probs, axis=0), axis=0)
                ensemble_mean_pred = ensemble_mean_probs.argmax(axis=1)
                rows.append(
                    {
                        "model": "neural_gb_hybrid_ensemble",
                        "fold": fold_id,
                        **classification_metrics(y_test_encoded, ensemble_mean_pred),
                        "train_time_sec": float(np.mean(ensemble_seed_times)),
                    }
                )
                oof["neural_gb_hybrid_ensemble"]["true"][test_idx] = y_test_encoded
                oof["neural_gb_hybrid_ensemble"]["pred"][test_idx] = ensemble_mean_pred

        print(f"Completed fold {fold_id}/{OUTER_FOLDS}")

    fold_results = pd.DataFrame(rows)
    combined_summary = summarize_results(fold_results)
    comparisons = compare_against_proposed(fold_results)
    oof_reports = build_oof_reports(oof, label_encoder)
    oof_table = build_oof_table(oof, label_encoder)
    alpha_df = pd.DataFrame(alpha_logs)

    dataset_summary = pd.DataFrame(
        [
            {
                "original_rows": info["original_rows"],
                "analysis_rows": info["analysis_rows"],
                "original_classes": info["original_classes"],
                "analysis_classes": info["analysis_classes"],
                "static_features": info["feature_count_static"],
                "academic_features": info["feature_count_academic"],
                "total_features": info["feature_count_total"],
                "rare_classes_merged": ", ".join(info["rare_classes_merged"]),
            }
        ]
    )

    save_histories(histories)
    dataset_summary.to_csv(TABLE_DIR / "dataset_summary.csv", index=False)
    fold_results.to_csv(OUT_DIR / "hybrid_fold_results.csv", index=False)
    combined_summary.to_csv(TABLE_DIR / "combined_summary.csv", index=False)
    comparisons.to_csv(TABLE_DIR / "pairwise_comparisons.csv", index=False)
    alpha_df.to_csv(TABLE_DIR / "alpha_by_fold.csv", index=False)
    oof_table.to_csv(OUT_DIR / "oof_predictions_hybrid_models.csv", index=False)

    (OUT_DIR / "oof_reports.json").write_text(json.dumps(oof_reports, indent=2), encoding="utf-8")
    (OUT_DIR / "label_classes.json").write_text(json.dumps(label_encoder.classes_.tolist(), indent=2), encoding="utf-8")
    (OUT_DIR / "experiment_info.json").write_text(
        json.dumps(
            {
                **info,
                "outer_folds": OUTER_FOLDS,
                "outer_random_state": OUTER_RANDOM_STATE,
                "deep_seeds": DEEP_SEEDS,
                "device": str(DEVICE),
                "torch_version": torch.__version__,
                "elapsed_seconds_total": time.perf_counter() - started,
                "model_order": ALL_MODEL_ORDER,
                "model_labels": MODEL_LABELS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nCombined summary")
    print(
        combined_summary[
            ["model", "macro_f1_mean", "balanced_accuracy_mean", "macro_recall_mean", "macro_precision_mean", "train_time_sec_mean"]
        ].to_string(index=False)
    )
    print("\nPairwise comparisons")
    print(comparisons.to_string(index=False))
    print(f"\nArtifacts written to: {EXP_DIR}")


if __name__ == "__main__":
    main()
