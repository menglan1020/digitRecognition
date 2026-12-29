"""Run final model predictions on the clean test set and save reproducible details.

The script is intentionally separate from training.  It supports the operating
point analysis in report.md: class-aware greedy matching at conf=0.25, IoU=0.5,
centre-coordinate errors for matched boxes, and examples for qualitative plots.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[1]
WORK = REPO.parent / "work"
SPLIT = WORK / "num1to6_split"


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(stem: str, w: int, h: int) -> list[dict]:
    rows = []
    path = SPLIT / "labels/test" / (stem + ".txt")
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = line.split()
        c = int(c); cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        rows.append({"cls": c, "xyxy": [(cx - bw / 2) * w, (cy - bh / 2) * h,
                                        (cx + bw / 2) * w, (cy + bh / 2) * h]})
    return rows


def analyse(preds: list[dict], gts: list[dict], conf_threshold: float) -> dict:
    remaining_gt = set(range(len(gts)))
    used_pred = set()
    tp, misclass, localisation, background = [], [], [], []
    for pi in sorted(range(len(preds)), key=lambda i: preds[i]["conf"], reverse=True):
        p = preds[pi]
        if p["conf"] < conf_threshold or pi in used_pred:
            continue
        candidates = [(iou(p["xyxy"], gts[gi]["xyxy"]), gi) for gi in remaining_gt if gts[gi]["cls"] == p["cls"]]
        best_iou, gi = max(candidates, default=(0.0, -1))
        if gi >= 0 and best_iou >= 0.5:
            tp.append({"pred": pi, "gt": gi, "iou": best_iou})
            used_pred.add(pi); remaining_gt.remove(gi)
    for pi in sorted(range(len(preds)), key=lambda i: preds[i]["conf"], reverse=True):
        p = preds[pi]
        if p["conf"] < conf_threshold or pi in used_pred:
            continue
        candidates = [(iou(p["xyxy"], gts[gi]["xyxy"]), gi) for gi in remaining_gt]
        best_iou, gi = max(candidates, default=(0.0, -1))
        if gi >= 0 and best_iou >= 0.5:
            misclass.append({"pred": pi, "gt": gi, "iou": best_iou})
            used_pred.add(pi); remaining_gt.remove(gi)
    for pi in sorted(range(len(preds)), key=lambda i: preds[i]["conf"], reverse=True):
        p = preds[pi]
        if p["conf"] < conf_threshold or pi in used_pred:
            continue
        same_cls = [(iou(p["xyxy"], gts[gi]["xyxy"]), gi) for gi in remaining_gt if gts[gi]["cls"] == p["cls"]]
        if same_cls:
            best_iou, gi = max(same_cls)
            if best_iou >= 0.1:
                localisation.append({"pred": pi, "gt": gi, "iou": best_iou})
                used_pred.add(pi); remaining_gt.remove(gi)
                continue
        background.append({"pred": pi})
        used_pred.add(pi)
    # Remaining GT objects in the remaining_gt set are true misses.
    missed = [{"gt": gi} for gi in sorted(remaining_gt)]
    return {
        "conf_threshold": conf_threshold,
        "tp": tp, "misclassified": misclass, "localisation": localisation,
        "background_fp": background, "missed": missed,
        "counts": {"gt": len(gts), "predictions": len(preds), "tp": len(tp),
                   "misclassified": len(misclass), "localisation": len(localisation),
                   "background_fp": len(background), "missed": len(missed),
                   "duplicate_or_background_fp": len(background)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    stems = [x.strip() for x in (REPO / "configs/splits/test_clean_stems.txt").read_text().splitlines() if x.strip()]
    paths = [str(SPLIT / "images/test" / (s + ".jpg")) for s in stems]
    model = YOLO(args.weights)
    results = model.predict(paths, imgsz=args.imgsz, conf=0.001, iou=0.7, device=args.device,
                            batch=32, half=True, max_det=50, verbose=False)
    out = WORK / "evaluation"
    out.mkdir(exist_ok=True)
    payload = {}
    for stem, r in zip(stems, results):
        h, w = r.orig_shape
        preds = []
        for xyxy, conf, cls in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()):
            preds.append({"cls": int(cls), "conf": float(conf), "xyxy": [float(v) for v in xyxy]})
        gts = load_gt(stem, w, h)
        payload[stem] = {"width": w, "height": h, "gt": gts, "pred": preds}
    (out / f"{args.tag}_raw.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for conf in (0.25, 0.01):
        all_stats = {}
        for stem, rec in payload.items():
            all_stats[stem] = analyse(rec["pred"], rec["gt"], conf)
        total = {k: sum(v["counts"][k] for v in all_stats.values())
                 for k in ("gt", "predictions", "tp", "misclassified", "localisation", "background_fp", "missed")}
        all_stats["_total"] = total
        (out / f"{args.tag}_conf{str(conf).replace('.', '')}.json").write_text(
            json.dumps(all_stats, indent=1), encoding="utf-8")
        print(args.tag, "conf", conf, total)
    tp_ious = [tp["iou"] for rec in payload.values() for tp in analyse(rec["pred"], rec["gt"], 0.25)["tp"]]
    print(args.tag, "mean IoU of true positives", float(np.mean(tp_ious)), "median", float(np.median(tp_ious)))


if __name__ == "__main__":
    main()
