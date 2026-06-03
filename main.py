"""
main.py
───────
One-stop entry-point that runs the full ML pipeline:
    1. Load & split data
    2. Train the model
    3. Evaluate on test set
    4. Save all plots and reports

Usage
-----
    python main.py                        # default CNN
    python main.py --model mobilenet
    python main.py --model cnn --skip_train   # eval only
"""

import os
import argparse
import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hand Gesture Recognition – Full Pipeline"
    )
    parser.add_argument("--model",      type=str, default="cnn",
                        choices=["cnn", "mobilenet", "vgg16"])
    parser.add_argument("--epochs",     type=int, default=None)
    parser.add_argument("--batch",      type=int, default=None)
    parser.add_argument("--data_dir",   type=str, default=None)
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training, run evaluation only")
    return parser.parse_args()


def main():
    args = parse_args()

    # Lazy imports (TF import is slow)
    from config import EPOCHS, BATCH_SIZE
    from src.train    import train
    from src.evaluate import full_evaluation

    epochs     = args.epochs   or EPOCHS
    batch_size = args.batch    or BATCH_SIZE
    data_dir   = args.data_dir

    banner = f"""
╔══════════════════════════════════════════════════════╗
║      Hand Gesture Recognition — ML Pipeline          ║
║      Model  : {args.model:<38}║
║      Epochs : {epochs:<38}║
╚══════════════════════════════════════════════════════╝
    """
    print(banner)

    t_start = time.time()

    # ── Training ─────────────────────────────────────────────
    if not args.skip_train:
        model, history, _ = train(
            model_name=args.model,
            epochs=epochs,
            batch_size=batch_size,
            data_dir=data_dir
        )
    else:
        print("[main] Skipping training (--skip_train flag set).")

    # ── Evaluation ───────────────────────────────────────────
    acc = full_evaluation(model_name=args.model, data_dir=data_dir)

    elapsed = time.time() - t_start
    print(f"\n{'='*55}")
    print(f"  Pipeline complete in {elapsed/60:.1f} min")
    print(f"  Final test accuracy : {acc:.4f}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
