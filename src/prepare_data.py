import argparse
from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET

import yaml

from src.common import CLASSES, IMG_EXTS, ROOT

SPLIT_RATIOS: tuple[float, float, float] = (0.7, 0.15, 0.15)
SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "test": "test",
}


def voc_xml_to_yolo(
    xml_path: Path, class_map: dict[str, int], drop: set[str]
) -> tuple[list[str], dict[str, int]]:
    """Convert a Pascal VOC XML file to YOLO label lines without clamping boxes."""
    root = ET.parse(xml_path).getroot()
    size_el = root.find("size")
    if size_el is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = float(size_el.findtext("width", default="0"))
    height = float(size_el.findtext("height", default="0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions ({width}x{height}) in {xml_path}")

    lines: list[str] = []
    stats = {"skipped_invalid": 0, "dropped": 0}

    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name in drop:
            stats["dropped"] += 1
            continue
        if name not in class_map:
            raise ValueError(f"Unknown label {name!r} in {xml_path}")

        box = obj.find("bndbox")
        if box is None:
            stats["skipped_invalid"] += 1
            continue
        xmin = float(box.findtext("xmin", default="nan"))
        ymin = float(box.findtext("ymin", default="nan"))
        xmax = float(box.findtext("xmax", default="nan"))
        ymax = float(box.findtext("ymax", default="nan"))

        if not (0 <= xmin < xmax <= width) or not (0 <= ymin < ymax <= height):
            stats["skipped_invalid"] += 1
            continue

        cx = ((xmin + xmax) / 2.0) / width
        cy = ((ymin + ymax) / 2.0) / height
        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height
        lines.append(f"{class_map[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines, stats


def split_items(
    items: list[str], ratios: tuple[float, float, float], seed: int
) -> dict[str, list[str]]:
    """Split item keys deterministically into disjoint train/val/test lists."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or sum(ratios) <= 0:
        raise ValueError(f"Invalid split ratios: {ratios}")

    total = sum(ratios)
    r_train = ratios[0] / total
    r_val = ratios[1] / total

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    n_train = min(n, round(n * r_train))
    n_val = min(n - n_train, round(n * r_val))
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def _collect_by_stem(directory: Path, exts: set[str]) -> dict[str, Path]:
    """Map sorted file stems in directory (matching lowercase suffixes) to paths."""
    if not directory.is_dir():
        return {}
    by_stem: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in exts:
            if path.stem in by_stem:
                raise ValueError(f"Duplicate stem {path.stem!r} in {directory}")
            by_stem[path.stem] = path
    return by_stem


def _match_stems(
    images: dict[str, Path], labels: dict[str, Path]
) -> tuple[list[str], list[str], list[str]]:
    """Return (matched_stems, images_without_label, labels_without_image)."""
    img_keys = set(images)
    lbl_keys = set(labels)
    return (
        sorted(img_keys & lbl_keys),
        sorted(img_keys - lbl_keys),
        sorted(lbl_keys - img_keys),
    )


def _ensure_split_dirs(out_dir: Path) -> None:
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def _count_classes(lines: list[str], class_counts: dict[str, int]) -> None:
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        cls_idx = int(stripped.split()[0])
        if cls_idx < 0 or cls_idx >= len(CLASSES):
            raise ValueError(f"Unknown class index {cls_idx} (expected 0..{len(CLASSES) - 1})")
        class_counts[CLASSES[cls_idx]] += 1


def _copy_yolo_pairs(
    stems: list[str],
    images: dict[str, Path],
    labels: dict[str, Path],
    out_dir: Path,
    split: str,
    class_counts: dict[str, int],
) -> None:
    for stem in stems:
        src_img = images[stem]
        src_lbl = labels[stem]
        shutil.copy2(src_img, out_dir / "images" / split / src_img.name)
        shutil.copy2(src_lbl, out_dir / "labels" / split / src_lbl.name)
        _count_classes(src_lbl.read_text(encoding="utf-8").splitlines(), class_counts)


def _write_data_yaml(out_dir: Path, data_yaml: Path) -> None:
    data_yaml.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": out_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _prepare_voc(
    raw_dir: Path,
    out_dir: Path,
    drop: set[str],
    seed: int,
) -> dict:
    images = _collect_by_stem(raw_dir / "images", IMG_EXTS)
    xmls = _collect_by_stem(raw_dir / "annotations", {".xml"})
    matched, missing_labels, missing_images = _match_stems(images, xmls)

    class_map = {name: i for i, name in enumerate(CLASSES)}
    stats_totals = {"skipped_invalid": 0, "dropped": 0}
    class_counts = {name: 0 for name in CLASSES}
    converted: dict[str, list[str]] = {}

    for stem in matched:
        lines, file_stats = voc_xml_to_yolo(xmls[stem], class_map, drop)
        stats_totals["skipped_invalid"] += file_stats["skipped_invalid"]
        stats_totals["dropped"] += file_stats["dropped"]
        _count_classes(lines, class_counts)
        converted[stem] = lines

    splits = split_items(matched, SPLIT_RATIOS, seed)
    _ensure_split_dirs(out_dir)
    for split, stems in splits.items():
        for stem in stems:
            src_img = images[stem]
            shutil.copy2(src_img, out_dir / "images" / split / src_img.name)
            label_text = "\n".join(converted[stem])
            if label_text:
                label_text += "\n"
            (out_dir / "labels" / split / f"{stem}.txt").write_text(
                label_text, encoding="utf-8"
            )

    return {
        "layout": "voc",
        "missing_labels": missing_labels,
        "missing_images": missing_images,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "class_counts": class_counts,
        "stats": stats_totals,
    }


def _prepare_yolo(raw_dir: Path, out_dir: Path, seed: int) -> dict:
    images_root = raw_dir / "images"
    labels_root = raw_dir / "labels"
    split_subdirs = [
        d for d in sorted(images_root.iterdir()) if d.is_dir() and d.name in SPLIT_ALIASES
    ]

    _ensure_split_dirs(out_dir)
    split_counts = {"train": 0, "val": 0, "test": 0}
    class_counts = {name: 0 for name in CLASSES}
    missing_labels: list[str] = []
    missing_images: list[str] = []

    if split_subdirs:
        for src_split_dir in split_subdirs:
            norm_split = SPLIT_ALIASES[src_split_dir.name]
            lbl_split_dir = labels_root / src_split_dir.name
            if not lbl_split_dir.is_dir() and norm_split != src_split_dir.name:
                lbl_split_dir = labels_root / norm_split

            images = _collect_by_stem(src_split_dir, IMG_EXTS)
            labels = _collect_by_stem(lbl_split_dir, {".txt"})
            matched, no_lbl, no_img = _match_stems(images, labels)
            missing_labels.extend(f"{src_split_dir.name}/{s}" for s in no_lbl)
            missing_images.extend(f"{src_split_dir.name}/{s}" for s in no_img)

            _copy_yolo_pairs(matched, images, labels, out_dir, norm_split, class_counts)
            split_counts[norm_split] += len(matched)
    else:
        images = _collect_by_stem(images_root, IMG_EXTS)
        labels = _collect_by_stem(labels_root, {".txt"})
        matched, missing_labels, missing_images = _match_stems(images, labels)
        splits = split_items(matched, SPLIT_RATIOS, seed)
        for split, stems in splits.items():
            _copy_yolo_pairs(stems, images, labels, out_dir, split, class_counts)
            split_counts[split] = len(stems)

    return {
        "layout": "yolo",
        "missing_labels": missing_labels,
        "missing_images": missing_images,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "stats": {"skipped_invalid": 0, "dropped": 0},
    }


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    drop: set[str] | None = None,
    seed: int = 42,
    data_yaml: Path = ROOT / "configs" / "data.yaml",
) -> dict:
    """Detect raw layout (VOC or YOLO), prepare train/val/test data, and write data.yaml."""
    if not (raw_dir / "images").is_dir():
        raise FileNotFoundError(f"Expected images/ directory in {raw_dir}")

    drop_set = set(drop or set())
    if (raw_dir / "annotations").is_dir():
        summary = _prepare_voc(raw_dir, out_dir, drop_set, seed)
    elif (raw_dir / "labels").is_dir():
        summary = _prepare_yolo(raw_dir, out_dir, seed)
    else:
        raise FileNotFoundError(
            f"Expected annotations/ (VOC) or labels/ (YOLO) directory in {raw_dir}"
        )

    _write_data_yaml(out_dir, data_yaml)
    summary["data_yaml"] = str(data_yaml)
    return summary


def _print_report(summary: dict) -> None:
    label_kind = "XML" if summary["layout"] == "voc" else "label txt"
    print(f"Layout: {summary['layout']}")
    print(f"Images without {label_kind} ({len(summary['missing_labels'])}): {summary['missing_labels']}")
    print(f"{label_kind}s without image ({len(summary['missing_images'])}): {summary['missing_images']}")
    print(f"Per-split image counts: {summary['split_counts']}")
    print(f"Per-class box counts: {summary['class_counts']}")
    print(f"Stats totals: {summary['stats']}")
    print(f"Wrote data config: {summary['data_yaml']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert and split mask detection dataset.")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "yolo")
    parser.add_argument("--drop", action="extend", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-yaml", type=Path, default=ROOT / "configs" / "data.yaml")
    args = parser.parse_args(argv)

    summary = prepare_dataset(
        raw_dir=args.raw,
        out_dir=args.out,
        drop=set(args.drop),
        seed=args.seed,
        data_yaml=args.data_yaml,
    )
    _print_report(summary)


if __name__ == "__main__":
    main()
