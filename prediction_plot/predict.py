"""
src/predict.py
──────────────
Inference utilities for hand gesture recognition.

  • predict_image(path)        – single image → label + confidence
  • predict_batch(paths)       – list of images → results
  • predict_realtime()         – live webcam (OpenCV)
  • GesturePredictor class     – reusable, loads model once

Usage
-----
    # Single image
    python src/predict.py --image path/to/image.png

    # Real-time webcam
    python src/predict.py --webcam
"""

import os
import argparse
import time
import numpy as np
import cv2
import tensorflow as tf

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    MODEL_DIR, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS,
    CLASS_NAMES, NUM_CLASSES
)


# ─────────────────────────────────────────────────────────────
# Helper: preprocess a single OpenCV BGR/Gray frame
# ─────────────────────────────────────────────────────────────

def _preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """BGR/Gray ndarray → (1, H, W, 1) float32 tensor."""
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    resized = cv2.resize(gray, (IMG_WIDTH, IMG_HEIGHT))
    normalized = resized.astype(np.float32) / 255.0
    return normalized[np.newaxis, :, :, np.newaxis]      # (1, H, W, 1)


# ─────────────────────────────────────────────────────────────
# GesturePredictor  (load model once, reuse for many calls)
# ─────────────────────────────────────────────────────────────

class GesturePredictor:
    """
    Wraps a saved Keras model for easy inference.

    Parameters
    ----------
    model_name : "cnn" | "mobilenet" | "vgg16"
    prefer_best : load *_best.h5 over *_final.h5 if available
    """

    def __init__(self, model_name: str = "cnn", prefer_best: bool = True):
        self.model_name = model_name
        self.class_names = CLASS_NAMES
        self.model = self._load(model_name, prefer_best)
        print(f"[predict] Model '{model_name}' ready. "
              f"Classes: {self.class_names}")

    # ── internal ────────────────────────────────────────────

    @staticmethod
    def _load(name: str, prefer_best: bool) -> tf.keras.Model:
        suffixes = ["_best.h5", "_final.h5"] if prefer_best else ["_final.h5", "_best.h5"]
        for suf in suffixes:
            path = os.path.join(MODEL_DIR, f"{name}{suf}")
            if os.path.exists(path):
                print(f"[predict] Loading from {path}")
                return tf.keras.models.load_model(path)
        raise FileNotFoundError(
            f"No model file for '{name}' found in {MODEL_DIR}.\n"
            "Run train.py first."
        )

    # ── Public API ──────────────────────────────────────────

    def predict_frame(self, frame: np.ndarray) -> dict:
        """
        Predict from a single OpenCV frame (BGR or grayscale).

        Returns
        -------
        {
          "label"      : str,
          "class_id"   : int,
          "confidence" : float,
          "probabilities": list[float]   # one per class
        }
        """
        tensor = _preprocess_frame(frame)
        probs  = self.model.predict(tensor, verbose=0)[0]
        class_id = int(np.argmax(probs))
        return {
            "label"        : self.class_names[class_id],
            "class_id"     : class_id,
            "confidence"   : float(probs[class_id]),
            "probabilities": probs.tolist()
        }

    def predict_image(self, image_path: str) -> dict:
        """Load an image file and predict."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        frame = cv2.imread(image_path)
        result = self.predict_frame(frame)
        result["image_path"] = image_path
        return result

    def predict_batch(self, image_paths: list) -> list:
        """Predict for a list of image paths. Returns list of result dicts."""
        results = []
        for path in image_paths:
            try:
                results.append(self.predict_image(path))
            except Exception as e:
                results.append({"image_path": path, "error": str(e)})
        return results

    def predict_realtime(self,
                         camera_id: int = 0,
                         roi: tuple = None,
                         display: bool = True):
        """
        Live webcam prediction loop.

        Parameters
        ----------
        camera_id : OpenCV device index (default 0)
        roi       : (x, y, w, h) region of interest inside frame; None = full frame
        display   : show annotated window (requires display)
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")

        print("[predict] Starting real-time prediction. Press 'q' to quit.")
        fps_list = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.time()

            # Crop ROI if specified
            if roi:
                x, y, w, h = roi
                crop = frame[y:y+h, x:x+w]
            else:
                crop = frame

            result = self.predict_frame(crop)
            fps = 1.0 / (time.time() - t0 + 1e-9)
            fps_list.append(fps)

            if display:
                label_text = (f"{result['label']}  "
                              f"({result['confidence']*100:.1f}%)")
                cv2.putText(frame, label_text,
                            (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, f"FPS: {fps:.1f}",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2)

                if roi:
                    cv2.rectangle(frame,
                                  (roi[0], roi[1]),
                                  (roi[0]+roi[2], roi[1]+roi[3]),
                                  (0, 255, 0), 2)

                cv2.imshow("Hand Gesture Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        if display:
            cv2.destroyAllWindows()

        avg_fps = np.mean(fps_list) if fps_list else 0
        print(f"[predict] Stopped. Average FPS: {avg_fps:.1f}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Hand Gesture Predictor")
    parser.add_argument("--model",  type=str, default="cnn")
    parser.add_argument("--image",  type=str, default=None,
                        help="Path to a single image to classify")
    parser.add_argument("--webcam", action="store_true",
                        help="Run live webcam prediction")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index (default: 0)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predictor = GesturePredictor(model_name=args.model)

    if args.webcam:
        predictor.predict_realtime(camera_id=args.camera)

    elif args.image:
        result = predictor.predict_image(args.image)
        print(f"\nImage     : {result['image_path']}")
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        print("\nAll class probabilities:")
        for name, prob in zip(CLASS_NAMES, result["probabilities"]):
            bar = "█" * int(prob * 30)
            print(f"  {name:20s}  {prob*100:5.1f}%  {bar}")

    else:
        print("Specify --image <path> or --webcam. Run with --help for options.")
