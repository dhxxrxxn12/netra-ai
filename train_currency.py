"""Train the Indian currency classifier (YOLOv8n-cls, transfer learning).

Data: ViratGarg/currency on Hugging Face (7 classes x 90 images:
10, 20, 50, 100, 200, 500, 2000). Well start from the pretrained
yolov8n-cls weights and fine-tune. Output goes to
outputs/currency_train/ - the app loads the best checkpoint from there
if it exists, otherwise it falls back to the OCR+colour heuristic.

Usage:
    python train_currency.py                 # prepare split + train 25 epochs
    python train_currency.py --epochs 40 --imgsz 320
"""

import argparse
import random
import shutil
from pathlib import Path

RAW_DIR = Path(__file__).parent / "datasets" / "indian_currency_raw" / "dataset2"
SPLIT_DIR = Path(__file__).parent / "outputs" / "currency_dataset"
RUN_DIR = Path(__file__).parent / "outputs" / "currency_train"
CLASSES = ["10", "20", "50", "100", "200", "2000", "500"]


def prepare_split(val_per_class=18, seed=42):
    rng = random.Random(seed)
    for cls in CLASSES:
        src = sorted((RAW_DIR / cls).glob("*.jpeg")) + sorted((RAW_DIR / cls).glob("*.jpg")) \
            + sorted((RAW_DIR / cls).glob("*.png"))
        rng.shuffle(src)
        for split, files in (("val", src[:val_per_class]), ("train", src[val_per_class:])):
            dst = SPLIT_DIR / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                link = dst / f.name
                if not link.exists():
                    shutil.copy2(f, link)
        print(f"class {cls}: train={len(src) - val_per_class} val={val_per_class}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    if not RAW_DIR.exists():
        raise SystemExit(f"Dataset not found at {RAW_DIR}. "
                         "Download ViratGarg/currency from Hugging Face into datasets/indian_currency_raw first.")
    prepare_split()

    import torch
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training on device: {device}")
    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=str(SPLIT_DIR),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(RUN_DIR.parent),
        name=RUN_DIR.name,
        exist_ok=True,
        plots=False,
        verbose=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Done. Best weights: {best}")


if __name__ == "__main__":
    main()
