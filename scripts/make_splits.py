"""从 num1to6dataset 训练集做固定种子的分层留出，并生成干净测试清单。

用法（在 digitRecognition 目录）:
    python scripts/make_splits.py

随机种子固定为 42，留出比例 15%。清单中采用相对路径，使仓库只依赖
README 约定的“digitRecognition 与 num1to6dataset 为兄弟目录”的结构。
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import shutil


REPO = Path(__file__).resolve().parents[1]
DATASET = REPO.parent / "num1to6dataset"
OUT = REPO / "configs" / "splits"
OUT.mkdir(parents=True, exist_ok=True)


def read_classes(label_path: Path) -> list[int]:
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(int(float(line.split()[0])))
    return rows


def relative_image(path: Path) -> str:
    # 清单保存在数据集根目录；'./' 前缀由 Ultralytics 按清单所在目录展开。
    return "./" + path.relative_to(DATASET).as_posix()


def main() -> None:
    train_images = sorted((DATASET / "images" / "train").glob("*.jpg"))
    groups: dict[tuple[int, ...], list[Path]] = defaultdict(list)
    for image in train_images:
        label = DATASET / "labels" / "train" / (image.stem + ".txt")
        if not label.exists():
            raise FileNotFoundError(label)
        groups[tuple(sorted(read_classes(label)))].append(image)

    rng = random.Random(42)
    val, fit = [], []
    for signature, images in sorted(groups.items()):
        images = images[:]
        rng.shuffle(images)
        n_val = max(1, round(len(images) * 0.15))
        # 只有一个样本的稀有模式不单独留在验证集，避免无法学习
        if len(images) == 1:
            n_val = 0
        val.extend(images[:n_val])
        fit.extend(images[n_val:])
    rng.shuffle(fit)
    rng.shuffle(val)
    assert len(fit) + len(val) == len(train_images)
    assert not (set(fit) & set(val))
    for name, images in (("fit", fit), ("holdout", val)):
        (DATASET / f"{name}.txt").write_text(
            "\n".join(relative_image(p) for p in images) + "\n", encoding="utf-8"
        )

    # 最终测试清单：只纳入标签格式完全规范且类别为 0..5 的原始测试图。
    # 其他标签的审计结果写到 audit，不用于最终评价。
    test_images = sorted((DATASET / "images" / "test").glob("*.jpg"))
    clean, audit = [], []
    for image in test_images:
        label = DATASET / "labels" / "test" / (image.stem + ".txt")
        status = "unknown"
        if not label.exists():
            status = "missing_label"
        else:
            lines = [line.split() for line in label.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
            try:
                rows = [(int(float(x[0])), [float(v) for v in x[1:]]) for x in lines if len(x) == 5]
                classes = tuple(sorted(r[0] for r in rows))
                valid_geometry = all(len(r[1]) == 4 and all(0 <= v <= 1 for v in r[1]) for r in rows)
                if len(rows) == len(lines) == 6 and classes == tuple(range(6)) and valid_geometry:
                    status = "canonical"
                elif len(rows) == len(lines) == 6 and classes == tuple(range(15, 21)):
                    status = "offset_15_20"
                elif any(tag in label.read_text(errors="replace") for tag in ("<<<<<<<", "=======", ">>>>>>>")):
                    status = "merge_conflict"
                else:
                    status = "other_invalid"
            except Exception:
                status = "other_invalid"
        if status == "canonical":
            clean.append(image)
        audit.append({"file": image.name, "status": status})
    (DATASET / "test_clean.txt").write_text(
        "\n".join(relative_image(p) for p in clean) + "\n", encoding="utf-8"
    )
    # 代码仓库中另存可读的清单（stem），便于审阅与复现实验。
    (OUT / "fit_stems.txt").write_text("\n".join(p.stem for p in fit) + "\n", encoding="utf-8")
    (OUT / "holdout_stems.txt").write_text("\n".join(p.stem for p in val) + "\n", encoding="utf-8")
    (OUT / "test_clean_stems.txt").write_text("\n".join(p.stem for p in clean) + "\n", encoding="utf-8")

    # Ultralytics 按 images/<split> 与 labels/<split> 成对推断标签路径，且其
    # cache 文件名按 split 目录区分。用硬链接构造独立 split 目录，避免清单缓存
    # 冲突；NTFS 同卷硬链接不额外占用图片存储。
    split_dir = REPO.parent / "work" / "num1to6_split"
    if split_dir.exists():
        shutil.rmtree(split_dir)
    for kind, images in (("train", fit), ("val", val), ("test", clean)):
        for sub in ("images", "labels"):
            (split_dir / sub / kind).mkdir(parents=True, exist_ok=True)
        for image in images:
            os.link(image, split_dir / "images" / kind / image.name)
            label = DATASET / "labels" / "train" / (image.stem + ".txt") if kind != "test" else DATASET / "labels" / "test" / (image.stem + ".txt")
            os.link(label, split_dir / "labels" / kind / label.name)
    report = {
        "seed": 42,
        "holdout_fraction": 0.15,
        "train_images": len(fit),
        "val_images": len(val),
        "test_total": len(test_images),
        "test_clean": len(clean),
        "test_status_counts": dict(Counter(x["status"] for x in audit)),
        "materialized_split_dir": str(split_dir),
        "test_audit": audit,
        "class_boxes": {
            "train": dict(sorted(Counter(c for p in train_images for c in read_classes(DATASET / "labels" / "train" / (p.stem + ".txt"))).items()))
        },
    }
    (OUT / "split_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "test_audit"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
