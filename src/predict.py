"""Detect masks in new images and save annotated copies."""
import argparse
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

from src.common import IMG_EXTS, ROOT

DEFAULT_WEIGHTS = ROOT / "runs" / "yolo26n" / "weights" / "best.pt"


def load_model(weights: str) -> YOLO:
    if not Path(weights).is_file():
        raise FileNotFoundError(f"Weights not found: {weights}. Train first with: python -m src.train")
    return YOLO(weights)


def predict_image(model: YOLO, image: Image.Image, conf: float = 0.25) -> tuple[Image.Image, list[dict]]:
    """Return the annotated RGB image and one dict per detection."""
    # phone photos store rotation in EXIF; PNG uploads may be RGBA or grayscale
    image = ImageOps.exif_transpose(image).convert("RGB")
    result = model.predict(image, conf=conf, verbose=False)[0]
    detections = [
        {
            "class": result.names[int(b.cls)],
            "conf": round(float(b.conf), 3),
            "box": [round(v, 1) for v in b.xyxy[0].tolist()],
        }
        for b in result.boxes
    ]
    annotated = Image.fromarray(result.plot()[..., ::-1])  # plot() returns BGR
    return annotated, detections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source", type=Path, required=True, help="image file or folder")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "figures" / "predictions")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    if args.source.is_dir():
        paths = sorted(p for p in args.source.iterdir() if p.suffix.lower() in IMG_EXTS)
    else:
        paths = [args.source]
    if not paths or not paths[0].exists():
        raise SystemExit(f"No images found at {args.source}")

    model = load_model(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        try:
            image = Image.open(path)
            image.load()
        except OSError as error:
            print(f"Skipping unreadable file {path.name}: {error}")
            continue
        annotated, detections = predict_image(model, image, args.conf)
        annotated.save(args.out / f"{path.stem}.jpg", quality=90)
        found = ", ".join(f"{d['class']} {d['conf']:.2f}" for d in detections) or "nothing"
        print(f"{path.name}: {found}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
