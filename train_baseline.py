"""Baseline experiment: original YOLOv5n config, controlled training budget.

Compared with the course template train.py, this uses the generated, leakage-free
training/holdout lists, workers=4 for Windows stability, fixes the random seed,
and uses 40 epochs (the README template used 100). Model architecture, input
size, batch size, optimizer and default augmentation are left unchanged.
"""
import os
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("YOLO_CONFIG_DIR", "../.ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "../.matplotlib")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("ultralytics/cfg/models/v5/yolov5.yaml")
    model.train(
        data="configs/data_num1to6.yaml",
        cache=False,
        imgsz=640,
        epochs=40,
        batch=32,
        close_mosaic=0,
        workers=4,
        optimizer="SGD",
        device=0,
        seed=42,
        project="runs/train",
        name="YOLOv5_baseline",
        exist_ok=True,
        plots=True,
        verbose=True,
    )
