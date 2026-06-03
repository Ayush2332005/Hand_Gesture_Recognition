"""
src/data_loader.py  –  Updated for flat numbered folder structure

    train/train/0/  train/train/1/  ... train/train/19/
    test/test/0/    test/test/1/    ... test/test/19/
"""

import os
import numpy as np
import cv2
from pathlib import Path
import tensorflow as tf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    TRAIN_DIR, TEST_DIR,
    IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS,
    GESTURE_CLASSES, NUM_CLASSES, CLASS_NAMES,
    BATCH_SIZE, AUGMENT, VALIDATION_SPLIT, RANDOM_SEED
)


# ─────────────────────────────────────────────────────────────
# 1. Collect files from a flat numbered-folder directory
# ─────────────────────────────────────────────────────────────

def collect_files(data_dir: str):
    """
    Reads:  data_dir/0/*.png, data_dir/1/*.png, ... data_dir/19/*.png
    Returns: (image_paths, labels)
    """
    image_paths, labels = [], []
    data_path = Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Directory not found: '{data_dir}'\n"
            "Check that TRAIN_DIR / TEST_DIR in config.py point to the right folders."
        )

    for class_folder in sorted(data_path.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
        if not class_folder.is_dir():
            continue
        label = GESTURE_CLASSES.get(class_folder.name)
        if label is None:
            continue
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            for img_file in class_folder.glob(ext):
                image_paths.append(str(img_file))
                labels.append(label)

    print(f"[data_loader] {data_dir}")
    print(f"              Found {len(image_paths)} images | {len(set(labels))} classes")
    return image_paths, labels


# ─────────────────────────────────────────────────────────────
# 2. Preprocessing
# ─────────────────────────────────────────────────────────────

def preprocess_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read: {path}")
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=-1)          # (H, W, 1)


# ─────────────────────────────────────────────────────────────
# 3. Load into numpy arrays
# ─────────────────────────────────────────────────────────────

def load_split(data_dir: str):
    paths, labels = collect_files(data_dir)
    X = np.array([preprocess_image(p) for p in paths], dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    return X, y


# ─────────────────────────────────────────────────────────────
# 4. Augmentation
# ─────────────────────────────────────────────────────────────

def _augment_fn(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    return image, label


# ─────────────────────────────────────────────────────────────
# 5. tf.data pipelines
# ─────────────────────────────────────────────────────────────

def make_tf_dataset(X, y, training=False, batch_size=BATCH_SIZE):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(buffer_size=len(X), seed=RANDOM_SEED)
        if AUGMENT:
            ds = ds.map(_augment_fn, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ─────────────────────────────────────────────────────────────
# 6. Main entry – uses pre-split train/test folders
# ─────────────────────────────────────────────────────────────

def get_datasets(batch_size=BATCH_SIZE, **kwargs):
    """
    Loads train/ and test/ directly from disk (no manual splitting needed).
    Carves a validation set from train using VALIDATION_SPLIT.
    
    Returns: train_ds, val_ds, test_ds, (X_test, y_test)
    """
    from sklearn.model_selection import train_test_split

    X_train_full, y_train_full = load_split(TRAIN_DIR)
    X_test,       y_test       = load_split(TEST_DIR)

    # Carve validation from train
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VALIDATION_SPLIT,
        stratify=y_train_full,
        random_state=RANDOM_SEED
    )

    print(f"\n[data_loader] Final splits:")
    print(f"  Train : {len(X_train)}")
    print(f"  Val   : {len(X_val)}")
    print(f"  Test  : {len(X_test)}")

    train_ds = make_tf_dataset(X_train, y_train, training=True,  batch_size=batch_size)
    val_ds   = make_tf_dataset(X_val,   y_val,   training=False, batch_size=batch_size)
    test_ds  = make_tf_dataset(X_test,  y_test,  training=False, batch_size=batch_size)

    return train_ds, val_ds, test_ds, (X_test, y_test)


if __name__ == "__main__":
    train_ds, val_ds, test_ds, (X_test, y_test) = get_datasets()
    print("Datasets ready.")