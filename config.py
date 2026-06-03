# ============================================================
#  config.py  –  Central configuration for Hand Gesture Recognition
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR   = os.path.join(BASE_DIR, "train", "train")
TEST_DIR    = os.path.join(BASE_DIR, "test", "test")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR    = os.path.join(BASE_DIR, "logs")

# ── Dataset ──────────────────────────────────────────────────
# 10 gesture classes in the LeapGestRecog dataset
GESTURE_CLASSES = {
    "01_palm"        : 0,
    "02_l"           : 1,
    "03_fist"        : 2,
    "04_fist_moved"  : 3,
    "05_thumb"       : 4,
    "06_index"       : 5,
    "07_ok"          : 6,
    "08_palm_moved"  : 7,
    "09_c"           : 8,
    "10_down"        : 9,
}
NUM_CLASSES  = 20
CLASS_NAMES  = [str(i) for i in range(NUM_CLASSES)]
GESTURE_CLASSES = {str(i): i for i in range(NUM_CLASSES)}

# ── Image ────────────────────────────────────────────────────
IMG_HEIGHT = 64
IMG_WIDTH  = 64
IMG_CHANNELS = 1          # grayscale (near-infrared)
INPUT_SHAPE  = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# ── Training ─────────────────────────────────────────────────
BATCH_SIZE      = 32
EPOCHS          = 30
LEARNING_RATE   = 1e-3
VALIDATION_SPLIT = 0.15
TEST_SPLIT       = 0.15
RANDOM_SEED      = 42

# ── Augmentation ─────────────────────────────────────────────
AUGMENT = True
ROTATION_RANGE    = 15
WIDTH_SHIFT_RANGE  = 0.1
HEIGHT_SHIFT_RANGE = 0.1
ZOOM_RANGE         = 0.1
HORIZONTAL_FLIP    = True

# ── Model ────────────────────────────────────────────────────
MODEL_NAME       = "cnn_gesture"          # or "mobilenet", "vgg16"
DROPOUT_RATE     = 0.4
EARLY_STOPPING_PATIENCE = 7
REDUCE_LR_PATIENCE      = 3

# ── Output files ─────────────────────────────────────────────
BEST_MODEL_PATH  = os.path.join(MODEL_DIR, f"{MODEL_NAME}_best.h5")
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, f"{MODEL_NAME}_final.h5")
HISTORY_PATH     = os.path.join(RESULTS_DIR, "training_history.json")
