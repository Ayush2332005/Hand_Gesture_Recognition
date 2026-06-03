"""
src/model.py
────────────
Defines three model options for hand gesture recognition:

  1. build_cnn()        – custom lightweight CNN (default)
  2. build_mobilenet()  – MobileNetV2 transfer learning
  3. build_vgg16()      – VGG16 transfer learning (heavier)

All models output softmax probabilities over NUM_CLASSES.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2, VGG16

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import INPUT_SHAPE, NUM_CLASSES, LEARNING_RATE, DROPOUT_RATE


# ─────────────────────────────────────────────────────────────
# 1. Custom CNN  (fast, works well on grayscale 64×64)
# ─────────────────────────────────────────────────────────────

def build_cnn(input_shape=INPUT_SHAPE,
              num_classes=NUM_CLASSES,
              dropout_rate=DROPOUT_RATE,
              learning_rate=LEARNING_RATE) -> tf.keras.Model:
    """
    3-block CNN:
        Conv → BN → ReLU → MaxPool → Dropout  (×3)
        Flatten → Dense → BN → ReLU → Dropout
        Dense(softmax)
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", name="conv1_1")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", name="conv1_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", name="conv2_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", name="conv2_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", name="conv3_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", name="conv3_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout_rate)(x)

    # Classifier head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256,
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="fc1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="GestureCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ─────────────────────────────────────────────────────────────
# 2. MobileNetV2 – transfer learning (grayscale → 3-ch adapter)
# ─────────────────────────────────────────────────────────────

def build_mobilenet(input_shape=INPUT_SHAPE,
                    num_classes=NUM_CLASSES,
                    learning_rate=LEARNING_RATE,
                    fine_tune_from: int = 100) -> tf.keras.Model:
    """
    MobileNetV2 backbone with a custom head.
    Grayscale images are replicated to 3 channels via a Lambda layer.

    Parameters
    ----------
    fine_tune_from : unfreeze layers from this index onward (None = all frozen).
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Grayscale → RGB (replicate channel)
    x = layers.Lambda(lambda img: tf.repeat(img, 3, axis=-1),
                      name="gray_to_rgb")(inputs)
    # Resize to MobileNet minimum
    x = layers.Resizing(96, 96)(x)
    x = layers.Lambda(
        tf.keras.applications.mobilenet_v2.preprocess_input,
        name="mobilenet_preprocess"
    )(x)

    base = MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    if fine_tune_from is not None:
        for layer in base.layers[fine_tune_from:]:
            layer.trainable = True

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="GestureMobileNet")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ─────────────────────────────────────────────────────────────
# 3. VGG16 – transfer learning
# ─────────────────────────────────────────────────────────────

def build_vgg16(input_shape=INPUT_SHAPE,
                num_classes=NUM_CLASSES,
                learning_rate=LEARNING_RATE) -> tf.keras.Model:
    """
    VGG16 backbone (frozen) with a lightweight head.
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    x = layers.Lambda(lambda img: tf.repeat(img, 3, axis=-1),
                      name="gray_to_rgb")(inputs)
    x = layers.Resizing(64, 64)(x)
    x = layers.Lambda(
        tf.keras.applications.vgg16.preprocess_input,
        name="vgg_preprocess"
    )(x)

    base = VGG16(input_shape=(64, 64, 3), include_top=False, weights="imagenet")
    base.trainable = False

    x = base(x, training=False)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="GestureVGG16")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ─────────────────────────────────────────────────────────────
# 4. Factory function
# ─────────────────────────────────────────────────────────────

def get_model(name: str = "cnn") -> tf.keras.Model:
    """
    Returns the requested model.

    Parameters
    ----------
    name : "cnn" | "mobilenet" | "vgg16"
    """
    name = name.lower()
    if name == "cnn":
        model = build_cnn()
    elif name == "mobilenet":
        model = build_mobilenet()
    elif name == "vgg16":
        model = build_vgg16()
    else:
        raise ValueError(f"Unknown model '{name}'. Choose: cnn, mobilenet, vgg16")

    model.summary()
    return model


if __name__ == "__main__":
    model = get_model("cnn")
    print(f"\nTotal parameters: {model.count_params():,}")
