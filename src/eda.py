"""Dataset statistics and sample figures for the report."""
import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.common import CLASSES, IMG_EXTS, ROOT

SPLITS = ("train", "val", "test")
COLORS = ("#2e7d32", "#c62828")


def read_boxes(data: Path) -> pd.DataFrame:
    """One row per ground-truth box of a prepared YOLO dataset."""
    rows = []
    for split in SPLITS:
        for txt in sorted((data / "labels" / split).glob("*.txt")):
            for line in txt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c, cx, cy, w, h = line.split()
                    rows.append((split, txt.stem, CLASSES[int(c)], float(cx), float(cy), float(w), float(h)))
    boxes = pd.DataFrame(rows, columns=["split", "image", "cls", "cx", "cy", "w", "h"])
    boxes["area"] = boxes.w * boxes.h
    return boxes


def plot_class_counts(boxes: pd.DataFrame, path: Path) -> None:
    table = boxes.groupby(["split", "cls"]).size().unstack(fill_value=0)
    table = table.reindex(index=SPLITS, columns=CLASSES, fill_value=0)
    ax = table.plot.bar(color=COLORS, rot=0, figsize=(7, 4))
    for bars in ax.containers:
        ax.bar_label(bars)
    ax.set(xlabel="", ylabel="Số box", title="Số box mỗi lớp theo tập")
    ax.legend(title="")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


def plot_box_sizes(boxes: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.logspace(np.log10(boxes.area.min()), 0, 30)
    for name, color in zip(CLASSES, COLORS):
        ax.hist(boxes.area[boxes.cls == name], bins=bins, alpha=0.6, label=name, color=color)
    ax.set_xscale("log")
    ax.set(xlabel="Diện tích box / diện tích ảnh (thang log)", ylabel="Số box", title="Kích thước box")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_samples(data: Path, boxes: pd.DataFrame, path: Path) -> None:
    images = {p.stem: p for p in (data / "images" / "train").iterdir() if p.suffix.lower() in IMG_EXTS}
    train = boxes[boxes.split == "train"]
    names = sorted(train.image.unique())
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, random.Random(42).sample(names, min(12, len(names)))):
        img = Image.open(images[name]).convert("RGB")
        draw = ImageDraw.Draw(img)
        width, height = img.size
        for b in train[train.image == name].itertuples():
            draw.rectangle(
                [(b.cx - b.w / 2) * width, (b.cy - b.h / 2) * height,
                 (b.cx + b.w / 2) * width, (b.cy + b.h / 2) * height],
                outline=COLORS[CLASSES.index(b.cls)],
                width=max(2, width // 150),
            )
        ax.imshow(img)
    fig.suptitle("Ảnh mẫu tập train (xanh: with_mask, đỏ: without_mask)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "yolo")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    boxes = read_boxes(args.data)
    if boxes.empty:
        raise SystemExit(f"No labels found under {args.data}. Run src.prepare_data first.")

    summary = (
        boxes.groupby(["split", "cls"], sort=False)
        .agg(images=("image", "nunique"), boxes=("image", "size"), median_box_area=("area", "median"))
        .reset_index()
        .rename(columns={"cls": "class"})
    )
    summary.to_csv(args.out / "eda_summary.csv", index=False)
    plot_class_counts(boxes, args.out / "class_counts.png")
    plot_box_sizes(boxes, args.out / "box_size_hist.png")
    plot_samples(args.data, boxes, args.out / "samples.png")

    print(summary.to_string(index=False))
    print("Total boxes per class:", boxes.cls.value_counts().to_dict())
    print("Boxes under 1% of image area:", f"{(boxes.area < 0.01).mean():.1%}")


if __name__ == "__main__":
    main()
