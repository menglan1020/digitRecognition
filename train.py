"""Improved experiment: two-stage fine-tuning with late mosaic shutdown.

Improvement over the 40-epoch baseline:
1. Warm-start from the baseline's best checkpoint and train 30 more epochs
   (70 epochs total of effective training) with a lower initial learning rate.
2. Disable mosaic in the last 10 epochs (close_mosaic=10), so the final part of
   optimization sees un-mosaicked images and can refine tight boxes.

The split, 640 input size, batch size, augmentation otherwise, model and
optimizer family are shared with the baseline. Test data is only used later by
val.py after this training has finished.
"""
import os
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("YOLO_CONFIG_DIR", "../.ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "../.matplotlib")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/train/YOLOv5_baseline/weights/best.pt")
    model.train(
        data="configs/data_num1to6.yaml",
        cache=False,
        imgsz=640,
        epochs=30,
        batch=32,
        close_mosaic=10,
        workers=4,
        optimizer="SGD",
        lr0=0.005,
        device=0,
        seed=42,
        project="runs/train",
        name="YOLOv5",
        exist_ok=True,
        plots=True,
        verbose=True,
    )
