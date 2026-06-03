"""
src/evaluate.py
───────────────
Post-training evaluation utilities:
  - classification report
  - confusion matrix plot
  - training history curves
  - per-class accuracy bar chart
  - wrong-prediction visualizer

Usage
-----
    python src/evaluate.py --model cnn
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report,
                             confusion_matrix,
                             accuracy_score)
import tensorflow as tf

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    MODEL_DIR, RESULTS_DIR, CLASS_NAMES, NUM_CLASSES
)
from src.data_loader import get_datasets


# ─────────────────────────────────────────────────────────────
# 1. Load model & generate predictions
# ─────────────────────────────────────────────────────────────

def load_model(model_name: str = "cnn") -> tf.keras.Model:
    path = os.path.join(MODEL_DIR, f"{model_name}_best.h5")
    if not os.path.exists(path):
        path = os.path.join(MODEL_DIR, f"{model_name}_final.h5")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found for '{model_name}' in {MODEL_DIR}")
    print(f"[evaluate] Loading model from {path}")
    return tf.keras.models.load_model(path)


def predict(model, X_test: np.ndarray):
    """Returns y_pred (argmax) and y_proba."""
    y_proba = model.predict(X_test, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)
    return y_pred, y_proba


# ─────────────────────────────────────────────────────────────
# 2. Classification report
# ─────────────────────────────────────────────────────────────

def print_report(y_true, y_pred, class_names=CLASS_NAMES):
    """Print sklearn classification report."""
    print("\n── Classification Report ──\n")
    print(classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=4
    ))
    acc = accuracy_score(y_true, y_pred)
    print(f"Overall Accuracy: {acc:.4f}")
    return acc


# ─────────────────────────────────────────────────────────────
# 3. Confusion matrix
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred,
                          class_names=CLASS_NAMES,
                          save_dir=RESULTS_DIR,
                          model_name="cnn"):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2f"],
        ["Counts", "Normalized"]
    ):
        sns.heatmap(
            data, ax=ax,
            annot=True, fmt=fmt,
            xticklabels=class_names,
            yticklabels=class_names,
            cmap="Blues",
            linewidths=0.5
        )
        ax.set_title(f"Confusion Matrix ({title})", fontsize=13, pad=10)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True",      fontsize=11)
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Confusion matrix saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────
# 4. Training history curves
# ─────────────────────────────────────────────────────────────

def plot_history(model_name: str = "cnn", save_dir=RESULTS_DIR):
    history_path = os.path.join(RESULTS_DIR, f"{model_name}_history.json")
    if not os.path.exists(history_path):
        print(f"[evaluate] No history file found at {history_path}. Skipping.")
        return

    with open(history_path) as f:
        history = json.load(f)

    epochs_ran = range(1, len(history["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(epochs_ran, history["accuracy"],     label="Train Acc", linewidth=2)
    ax1.plot(epochs_ran, history["val_accuracy"], label="Val Acc",   linewidth=2, linestyle="--")
    ax1.set_title("Accuracy over Epochs", fontsize=13)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(alpha=0.3)

    # Loss
    ax2.plot(epochs_ran, history["loss"],     label="Train Loss", linewidth=2)
    ax2.plot(epochs_ran, history["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
    ax2.set_title("Loss over Epochs", fontsize=13)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle(f"Training History – {model_name.upper()}", fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Training curves saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────
# 5. Per-class accuracy bar chart
# ─────────────────────────────────────────────────────────────

def plot_per_class_accuracy(y_true, y_pred,
                            class_names=CLASS_NAMES,
                            save_dir=RESULTS_DIR,
                            model_name="cnn"):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    colors = ["#4CAF50" if a >= 0.9 else "#FF9800" if a >= 0.75 else "#F44336"
              for a in per_class_acc]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(class_names, per_class_acc * 100, color=colors, edgecolor="white")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Gesture Class", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title(f"Per-Class Accuracy – {model_name.upper()}", fontsize=13)
    ax.axhline(y=90, color="gray", linestyle="--", alpha=0.5, label="90% threshold")
    ax.legend()
    for bar, val in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val*100:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_per_class_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Per-class accuracy saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────
# 6. Visualize wrong predictions
# ─────────────────────────────────────────────────────────────

def plot_wrong_predictions(X_test, y_true, y_pred,
                           class_names=CLASS_NAMES,
                           n_samples: int = 16,
                           save_dir=RESULTS_DIR,
                           model_name="cnn"):
    os.makedirs(save_dir, exist_ok=True)
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) == 0:
        print("[evaluate] No wrong predictions to visualize!")
        return

    n = min(n_samples, len(wrong_idx))
    chosen = np.random.choice(wrong_idx, n, replace=False)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    for ax, idx in zip(axes, chosen):
        img = X_test[idx].squeeze()
        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"True: {class_names[y_true[idx]]}\nPred: {class_names[y_pred[idx]]}",
            fontsize=8, color="red"
        )
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    plt.suptitle(f"Wrong Predictions – {model_name.upper()}", fontsize=12)
    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_wrong_predictions.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Wrong predictions saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────
# 7. Run all evaluations
# ─────────────────────────────────────────────────────────────

def full_evaluation(model_name: str = "cnn", data_dir=None):
    print(f"\n{'='*55}")
    print(f"  Evaluation – {model_name.upper()}")
    print(f"{'='*55}\n")

    # Load data
    kwargs = {}
    if data_dir:
        kwargs["data_dir"] = data_dir
    _, _, test_ds, (X_test, y_true) = get_datasets(**kwargs)

    # Load model and predict
    model  = load_model(model_name)
    y_pred, _ = predict(model, X_test)

    # Reports and plots
    acc = print_report(y_true, y_pred)
    plot_confusion_matrix(y_true, y_pred,  model_name=model_name)
    plot_per_class_accuracy(y_true, y_pred, model_name=model_name)
    plot_history(model_name)
    plot_wrong_predictions(X_test, y_true, y_pred, model_name=model_name)

    return acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="cnn")
    parser.add_argument("--data_dir", type=str, default=None)
    args = parser.parse_args()
    full_evaluation(model_name=args.model, data_dir=args.data_dir)
