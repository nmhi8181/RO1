from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


ROOT = Path(r"D:\codex\mythesis\experiments\section_3_7_hybrid_suite_2026-04-06")
OUT_DIR = ROOT / "outputs"
TABLE_DIR = ROOT / "tables"
LOG_DIR = ROOT / "logs"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "proposed_hybrid",
    "wide_deep_hybrid",
    "mlp_1dcnn_hybrid",
    "tabtransformer_mlp_hybrid",
    "neural_gb_hybrid_ensemble",
]
MODEL_LABELS = {
    "proposed_hybrid": "Proposed Hybrid",
    "wide_deep_hybrid": "Wide & Deep",
    "mlp_1dcnn_hybrid": "MLP + 1D-CNN",
    "tabtransformer_mlp_hybrid": "TabTransformer + MLP",
    "neural_gb_hybrid_ensemble": "Neural + GB Ensemble",
}
DEEP_ONLY = [m for m in MODEL_ORDER if m != "neural_gb_hybrid_ensemble"]


def wrap_labels(labels: list[str], width: int = 16) -> list[str]:
    return [textwrap.fill(label.title(), width=width) for label in labels]


def abbreviate_label(label: str) -> str:
    mapping = {
        "INDUSTRIAL ENGINEERING": "Industrial Eng.",
        "CIVIL ENGINEERING": "Civil Eng.",
        "MECHANICAL ENGINEERING": "Mechanical Eng.",
        "CHEMICAL ENGINEERING": "Chemical Eng.",
        "ELECTRONIC ENGINEERING": "Electronic Eng.",
        "ELECTRIC ENGINEERING": "Electric Eng.",
        "MECHATRONICS ENGINEERING": "Mechatronics Eng.",
        "CATASTRAL ENGINEERING AND GEODESY": "Catastral Eng.",
        "PRODUCTION ENGINEERING": "Production Eng.",
        "ELECTRIC ENGINEERING AND TELECOMMUNICATIONS": "Electric + Telecom",
        "AERONAUTICAL ENGINEERING": "Aeronautical Eng.",
        "CONTROL ENGINEERING": "Control Eng.",
        "INDUSTRIAL AUTOMATIC ENGINEERING": "Industrial Auto Eng.",
        "PRODUCTIVITY AND QUALITY ENGINEERING": "Prod. + Quality",
        "TRANSPORTATION AND ROAD ENGINEERING": "Transport + Road",
        "TOPOGRAPHIC ENGINEERY": "Topographic Eng.",
        "OTHER_RARE": "Other Rare",
        "OTHER_CLASSES": "Other Classes",
    }
    return mapping.get(label, textwrap.shorten(label.title(), width=18, placeholder="..."))


def load_history_frame(model_name: str) -> pd.DataFrame:
    history = json.loads((LOG_DIR / f"{model_name}_training_history.json").read_text(encoding="utf-8"))
    rows = []
    for run in history:
        for point in run["history"]:
            rows.append(
                {
                    "fold": int(run["fold"]),
                    "seed": int(run["seed"]),
                    "epoch": int(point["epoch"]),
                    "train_loss": float(point["train_loss"]),
                    "val_loss": float(point["val_loss"]),
                    "val_macro_f1": float(point["val_macro_f1"]),
                }
            )
    return pd.DataFrame(rows)


def plot_performance_overview(summary: pd.DataFrame) -> None:
    ordered = summary.set_index("model").loc[MODEL_ORDER].reset_index()
    labels = [MODEL_LABELS[m] for m in ordered["model"]]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=300)
    metrics = [
        ("macro_f1", "Macro-F1", "#2D7FF9"),
        ("balanced_accuracy", "Balanced Accuracy", "#39A96B"),
    ]
    for ax, (metric, title, color) in zip(axes, metrics):
        means = ordered[f"{metric}_mean"].to_numpy()
        lows = ordered[f"{metric}_ci_low"].to_numpy()
        highs = ordered[f"{metric}_ci_high"].to_numpy()
        yerr = np.vstack([means - lows, highs - means])
        ax.bar(x, means, color=color, alpha=0.85)
        ax.errorbar(x, means, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.2, capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel(title, fontsize=10)
        ax.set_title(f"{title} Comparison Across Hybrid Models", fontsize=12)
        ax.grid(axis="y", alpha=0.2)
        for idx, value in enumerate(means):
            ax.text(idx, value + 0.002, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Section 3.7 Hybrid Model Suite: Performance Overview", fontsize=14, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "hybrid_models_performance_overview_highres.png", bbox_inches="tight")
    plt.close(fig)


def plot_training_curves() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=300)
    axes = axes.flatten()
    for ax, model_name in zip(axes, DEEP_ONLY):
        df = load_history_frame(model_name)
        grouped = (
            df.groupby("epoch", as_index=False)
            .agg(train_loss_mean=("train_loss", "mean"), val_loss_mean=("val_loss", "mean"), val_macro_f1_mean=("val_macro_f1", "mean"))
            .sort_values("epoch")
        )
        ax.plot(grouped["epoch"], grouped["train_loss_mean"], label="Training Loss", color="#4f8bd6", linewidth=1.7)
        ax.plot(grouped["epoch"], grouped["val_loss_mean"], label="Validation Loss", color="#f0a14a", linewidth=1.7)
        ax2 = ax.twinx()
        ax2.plot(grouped["epoch"], grouped["val_macro_f1_mean"], label="Validation Macro-F1", color="#39A96B", linewidth=1.5, linestyle="--")
        ax.set_title(MODEL_LABELS[model_name], fontsize=11)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Loss", fontsize=9)
        ax2.set_ylabel("Val Macro-F1", fontsize=9, color="#39A96B")
        ax.tick_params(axis="both", labelsize=8)
        ax2.tick_params(axis="y", labelsize=8, colors="#39A96B")
        ax.grid(alpha=0.2)
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Training Curves for Deep Hybrid Models", fontsize=14, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_DIR / "deep_hybrid_training_curves_comparison_highres.png", bbox_inches="tight")
    plt.close(fig)


def plot_alpha_tuning(alpha_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    for fold_id, g in alpha_df.groupby("fold"):
        ax.plot(g["seed"], g["alpha"], marker="o", linewidth=1.5, label=f"Fold {fold_id}")
    ax.set_xlabel("Seed", fontsize=10)
    ax.set_ylabel("Selected Alpha", fontsize=10)
    ax.set_title("Soft-Voting Alpha Selected for the Neural + Gradient Boosting Ensemble", fontsize=12)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8, ncols=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ensemble_alpha_tuning_by_fold_highres.png", bbox_inches="tight")
    plt.close(fig)


def save_matrix_csv(matrix: np.ndarray, labels: list[str], path: Path) -> None:
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(path)


def plot_single_matrix(matrix: np.ndarray, labels: list[str], title: str, cmap: str, out_path: Path) -> None:
    labels_wrapped = wrap_labels(labels)
    fig, ax = plt.subplots(figsize=(15, 13), dpi=300)
    im = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(labels_wrapped)))
    ax.set_yticks(np.arange(len(labels_wrapped)))
    ax.set_xticklabels(labels_wrapped, fontsize=7, rotation=90)
    ax.set_yticklabels(labels_wrapped, fontsize=7)
    ax.set_xlabel("Predicted class", fontsize=10)
    ax.set_ylabel("True class", fontsize=10)
    ax.set_title(title, fontsize=12, pad=14)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_outputs(oof_df: pd.DataFrame, labels: list[str], summary: pd.DataFrame) -> None:
    counts_by_model = {}
    norm_by_model = {}
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    y_true = oof_df["true_label"].map(label_to_id).to_numpy()
    wrapped = wrap_labels(labels)

    for model_name in MODEL_ORDER:
        y_pred = oof_df[f"pred_{model_name}"].map(label_to_id).to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)))
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        counts_by_model[model_name] = cm
        norm_by_model[model_name] = cm_norm
        save_matrix_csv(cm, labels, FIG_DIR / f"{model_name}_confusion_matrix_counts.csv")
        save_matrix_csv(cm_norm, labels, FIG_DIR / f"{model_name}_confusion_matrix_row_normalized.csv")
        metrics = summary.set_index("model").loc[model_name]
        plot_single_matrix(
            cm,
            labels,
            f"{MODEL_LABELS[model_name]} Confusion Matrix (Counts)\nMacro-F1 = {metrics['macro_f1_mean']:.4f}, Balanced Accuracy = {metrics['balanced_accuracy_mean']:.4f}",
            "Blues",
            FIG_DIR / f"{model_name}_confusion_matrix_counts_highres.png",
        )
        plot_single_matrix(
            cm_norm,
            labels,
            f"{MODEL_LABELS[model_name]} Heat Map (Row-Normalized)\nMacro-F1 = {metrics['macro_f1_mean']:.4f}, Balanced Accuracy = {metrics['balanced_accuracy_mean']:.4f}",
            "YlOrRd",
            FIG_DIR / f"{model_name}_confusion_heatmap_row_normalized_highres.png",
        )

    fig, axes = plt.subplots(len(MODEL_ORDER), 2, figsize=(22, 34), dpi=300)
    for row_idx, model_name in enumerate(MODEL_ORDER):
        ax_counts = axes[row_idx, 0]
        ax_norm = axes[row_idx, 1]
        im1 = ax_counts.imshow(counts_by_model[model_name], cmap="Blues", aspect="auto")
        im2 = ax_norm.imshow(norm_by_model[model_name], cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
        for ax, title in [(ax_counts, "Counts"), (ax_norm, "Row-Normalized")]:
            ax.set_xticks(np.arange(len(wrapped)))
            ax.set_yticks(np.arange(len(wrapped)))
            ax.set_xticklabels(wrapped, fontsize=6, rotation=90)
            ax.set_yticklabels(wrapped, fontsize=6)
            ax.set_xlabel("Predicted class", fontsize=8)
            ax.set_ylabel("True class", fontsize=8)
            ax.set_title(f"{MODEL_LABELS[model_name]} {title}", fontsize=10)
        fig.colorbar(im1, ax=ax_counts, fraction=0.03, pad=0.02)
        fig.colorbar(im2, ax=ax_norm, fraction=0.03, pad=0.02)
    fig.suptitle("Confusion Matrices and Heat Maps Across Hybrid Models", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(FIG_DIR / "hybrid_models_confusion_matrix_heatmap_comparison_highres.png", bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(oof_df: pd.DataFrame) -> None:
    support = oof_df["true_label"].value_counts()
    top_classes = support.head(8).index.tolist()
    order = top_classes + ["OTHER_CLASSES"]

    def mapper(label: str) -> str:
        return label if label in top_classes else "OTHER_CLASSES"

    fig, axes = plt.subplots(len(MODEL_ORDER), 1, figsize=(15, 20), dpi=300)
    for ax, model_name in zip(axes, MODEL_ORDER):
        actual = oof_df["true_label"].map(mapper).value_counts().reindex(order, fill_value=0)
        pred = oof_df[f"pred_{model_name}"].map(mapper).value_counts().reindex(order, fill_value=0)
        x = np.arange(len(order))
        ax.plot(x, actual / actual.sum(), marker="o", color="#4f8bd6", linewidth=1.5, label="Actual")
        ax.plot(x, pred / pred.sum(), marker="o", color="#f0a14a", linewidth=1.5, label="Predicted")
        ax.set_title(MODEL_LABELS[model_name], fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([abbreviate_label(x_) for x_ in order], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Relative frequency", fontsize=9)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Support-ranked pathway groups", fontsize=9)
    fig.suptitle("Actual vs. Predicted Distribution Comparison Across Hybrid Models", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(FIG_DIR / "hybrid_models_actual_vs_predicted_distribution_highres.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary = pd.read_csv(TABLE_DIR / "combined_summary.csv")
    oof_df = pd.read_csv(OUT_DIR / "oof_predictions_hybrid_models.csv")
    labels = json.loads((OUT_DIR / "label_classes.json").read_text(encoding="utf-8"))
    alpha_df = pd.read_csv(TABLE_DIR / "alpha_by_fold.csv")

    plot_performance_overview(summary)
    plot_training_curves()
    plot_alpha_tuning(alpha_df)
    plot_confusion_outputs(oof_df, labels, summary)
    plot_actual_vs_predicted(oof_df)

    print(f"Figures written to: {FIG_DIR}")


if __name__ == "__main__":
    main()
