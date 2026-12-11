"""Evaluate trained weights and export the metrics used in the report."""
import argparse
import shutil
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from src.common import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(ROOT / "runs" / "yolo26n" / "weights" / "best.pt"))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    common = dict(
        data=str(ROOT / "configs" / "data.yaml"),
        split=args.split,
        plots=True,
        workers=2,
        project=str(ROOT / "runs"),
        exist_ok=True,
    )
    results = model.val(name=f"eval_{args.split}", **common)
    # val() counts the confusion matrix at conf=0.001; redo it at the threshold used for predictions
    at_conf = model.val(name=f"eval_{args.split}_conf25", conf=0.25, **common)
    box = results.box
    rows = [
        {"class": results.names[int(c)], "precision": box.p[i], "recall": box.r[i],
         "mAP50": box.ap50[i], "mAP50-95": box.ap[i]}
        for i, c in enumerate(box.ap_class_index)
    ]
    rows.append({"class": "all", "precision": box.mp, "recall": box.mr,
                 "mAP50": box.map50, "mAP50-95": box.map})
    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(args.out / "metrics.csv", index=False)

    save_dir = Path(results.save_dir)
    shutil.copy2(Path(at_conf.save_dir) / "confusion_matrix_normalized.png",
                 args.out / "confusion_matrix_normalized.png")
    pr_curve = next(save_dir.glob("*PR_curve.png"))  # file name differs between Ultralytics versions
    shutil.copy2(pr_curve, args.out / "PR_curve.png")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
