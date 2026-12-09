import pathlib

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
CLASSES: list[str] = ["with_mask", "without_mask"]
IMG_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
