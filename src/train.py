"""
src/train.py
────────────
Entry-point for training the hand gesture recognition model.

Usage
-----
    python src/train.py                        # default CNN, 30 epochs
    python src/train.py --model mobilenet      # MobileNetV2
    python src/train.py --model cnn --epochs 50
"""

import os
import json
import argparse
import numpy as np
import tensorflow as tf

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    MODEL_DIR, RESULTS_DIR, LOGS_DIR,
    EPOCHS, BATCH_SIZE, LEARNING_RATE,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE,
    BEST_MODEL_PATH, HISTORY_PATH, MODEL_NAME
)
from src.data_loader import get_datasets
from src.model import get_model


# ─────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train Hand Gesture Recognizer")
    parser.add_argument("--model",   type=str, default="cnn",
                        choices=["cnn", "mobilenet", "vgg16"],
                        help="Model architecture to use")
    parser.add_argument("--epochs",  type=int, default=EPOCHS)
    parser.add_argument("--batch",   type=int, default=BATCH_SIZE)
    parser.add_argument("--lr",      type=float, default=LEARNING_RATE)
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Override DATA_DIR from config")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────

def build_callbacks(model_name: str) -> list:
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR,  exist_ok=True)

    best_path = os.path.join(MODEL_DIR, f"{model_name}_best.h5")

    callbacks = [
        # Save best weights
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        # Stop if no improvement
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce LR on plateau
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            verbose=1
        ),
        # TensorBoard logs
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(LOGS_DIR, model_name),
            histogram_freq=1
        ),
        # CSV logger
        tf.keras.callbacks.CSVLogger(
            os.path.join(LOGS_DIR, f"{model_name}_training.csv")
        ),
    ]
    return callbacks, best_path


# ─────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────

def train(model_name: str = "cnn",
          epochs: int = EPOCHS,
          batch_size: int = BATCH_SIZE,
          data_dir=None):

    print(f"\n{'='*55}")
    print(f"  Hand Gesture Recognition – Training [{model_name.upper()}]")
    print(f"{'='*55}\n")

    # GPU memory growth (prevents OOM)
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"[train] GPUs available: {len(gpus)}")

    # ── Data ────────────────────────────────────────────────
    kwargs = {"batch_size": batch_size}
    if data_dir:
        kwargs["data_dir"] = data_dir
    train_ds, val_ds, test_ds, (X_test, y_test) = get_datasets(**kwargs)

    # ── Model ───────────────────────────────────────────────
    model = get_model(model_name)

    # ── Callbacks ───────────────────────────────────────────
    callbacks, best_path = build_callbacks(model_name)

    # ── Fit ─────────────────────────────────────────────────
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # ── Save history ────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    history_path = os.path.join(RESULTS_DIR, f"{model_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)
    print(f"\n[train] History saved → {history_path}")

    # ── Final eval on test set ───────────────────────────────
    print("\n── Test set evaluation ──")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"  Test accuracy : {test_acc:.4f}")
    print(f"  Test loss     : {test_loss:.4f}")

    # ── Save final model ────────────────────────────────────
    final_path = os.path.join(MODEL_DIR, f"{model_name}_final.h5")
    model.save(final_path)
    print(f"[train] Final model saved → {final_path}")

    return model, history, (X_test, y_test)


# ─────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    train(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        data_dir=args.data_dir
    )
