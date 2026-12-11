"""Find false positives, misses and class mix-ups on the test split."""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
from torch import tensor
from torchvision.ops import box_iou

from src.common import CLASSES, IMG_EXTS, ROOT
from src.predict import DEFAULT_WEIGHTS, load_model

Box = list[float]  # x1, y1, x2, y2 in pixels


def match_errors(
    truths: list[tuple[str, Box]], preds: list[tuple[str, float, Box]], iou_thr: float = 0.5
) -> list[dict]:
    """Greedy matching, most confident prediction first. Correct detections are not returned."""
    errors = []
    free = set(range(len(truths)))
    ious = None
    if truths and preds:
        ious = box_iou(tensor([p[2] for p in preds]), tensor([t[1] for t in truths]))
    for i in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        cls, conf, box = preds[i]
        best = max(free, key=lambda j: ious[i, j], default=None) if ious is not None else None
        if best is None or ious[i, best] < iou_thr:
            errors.append({"type": "FP", "class": cls, "conf": conf, "box": box, "truth": None})
            continue
        free.remove(best)
        true_cls, true_box = truths[best]
        if true_cls != cls:
            errors.append({"type": "class_swap", "class": true_cls, "conf": conf, "box": box, "truth": true_box})
    for j in sorted(free):
        cls, box = truths[j]
        errors.append({"type": "FN", "class": cls, "conf": None, "box": box, "truth": box})
    return errors


def read_truths(label: Path, width: int, height: int) -> list[tuple[str, Box]]:
    truths = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c, cx, cy, w, h = line.split()
            cx, w = float(cx) * width, float(w) * width
            cy, h = float(cy) * height, float(h) * height
            truths.append((CLASSES[int(c)], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    return truths


def area_fraction(box: Box, width: int, height: int) -> float:
    return (box[2] - box[0]) * (box[3] - box[1]) / (width * height)


def save_example(row: dict, path: Path) -> None:
    """Draw the ground truth in blue and the wrong prediction (or miss) in red."""
    image = Image.open(row["path"]).convert("RGB")
    draw = ImageDraw.Draw(image)
    line = max(2, image.width // 150)
    if row["type"] == "FN":
        draw.rectangle(row["box"], outline="red", width=line)
        text = f"missed {row['class']}"
    else:
        if row["truth"]:
            draw.rectangle(row["truth"], outline="blue", width=line * 2)
        draw.rectangle(row["box"], outline="red", width=line)
        predicted = CLASSES[1 - CLASSES.index(row["class"])] if row["type"] == "class_swap" else row["class"]
        text = f"{row['type']}: predicted {predicted} {row['conf']:.2f}"
    draw.text((row["box"][0], max(0, row["box"][1] - 12)), text, fill="red")
    image.save(path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "yolo")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "figures" / "errors")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.weights)
    rows, all_areas = [], []
    for path in sorted((args.data / "images" / "test").iterdir()):
        if path.suffix.lower() not in IMG_EXTS:
            continue
        result = model.predict(str(path), conf=args.conf, verbose=False)[0]
        height, width = result.orig_shape
        truths = read_truths(args.data / "labels" / "test" / f"{path.stem}.txt", width, height)
        preds = [(result.names[int(b.cls)], float(b.conf), b.xyxy[0].tolist()) for b in result.boxes]
        all_areas += [area_fraction(box, width, height) for _, box in truths]
        for error in match_errors(truths, preds):
            rows.append({**error, "image": path.name, "path": path,
                         "box_area_fraction": area_fraction(error["box"], width, height)})

    if not rows:
        print("No errors found.")
        return
    errors = pd.DataFrame(rows)
    errors[["image", "type", "class", "conf", "box_area_fraction"]].to_csv(args.out / "errors.csv", index=False)

    print("Ground-truth boxes:", len(all_areas), "median area:", f"{pd.Series(all_areas).median():.4f}")
    for kind in ("FN", "FP", "class_swap"):
        group = [r for r in rows if r["type"] == kind]
        if not group:
            print(f"{kind}: 0")
            continue
        median = pd.Series([r["box_area_fraction"] for r in group]).median()
        by_class = pd.Series([r["class"] for r in group]).value_counts().to_dict()
        print(f"{kind}: {len(group)} {by_class} median area: {median:.4f}")
        # worst = biggest faces missed, or most confident wrong predictions
        key = "box_area_fraction" if kind == "FN" else "conf"
        for n, row in enumerate(sorted(group, key=lambda r: -r[key])[:6], 1):
            save_example(row, args.out / f"{kind}_{n}.jpg")


if __name__ == "__main__":
    main()
