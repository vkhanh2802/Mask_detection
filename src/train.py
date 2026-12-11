"""Fine-tune a pretrained YOLO26 model on the mask dataset."""
import argparse
import shutil

from ultralytics import YOLO

from src.common import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="lower to 8 or 4 on CUDA out-of-memory")
    parser.add_argument("--workers", type=int, default=2, help="set 0 if the Windows dataloader fails")
    parser.add_argument("--fraction", type=float, default=1.0, help="share of train set, for smoke runs")
    parser.add_argument("--name", default="yolo26n")
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=str(ROOT / "configs" / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        fraction=args.fraction,
        project=str(ROOT / "runs"),  # absolute, else Ultralytics nests it under runs/detect
        name=args.name,
        seed=42,
    )

    save_dir = model.trainer.save_dir
    figures = ROOT / "report" / "figures"
    if args.fraction == 1.0:
        figures.mkdir(parents=True, exist_ok=True)
        shutil.copy2(save_dir / "results.png", figures / "training_curves.png")
    print(f"Best weights: {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
