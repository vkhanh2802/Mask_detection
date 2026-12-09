import subprocess
import sys

import pytest
import yaml

from src.common import CLASSES
from src.prepare_data import main, split_items, voc_xml_to_yolo


def _write_voc_xml(path, width: int, height: int, objects: list[tuple[str, int, int, int, int]]) -> None:
    obj_xml = "\n".join(
        f"""    <object>
        <name>{name}</name>
        <bndbox>
            <xmin>{xmin}</xmin>
            <ymin>{ymin}</ymin>
            <xmax>{xmax}</xmax>
            <ymax>{ymax}</ymax>
        </bndbox>
    </object>"""
        for name, xmin, ymin, xmax, ymax in objects
    )
    path.write_text(
        f"""<annotation>
    <size>
        <width>{width}</width>
        <height>{height}</height>
    </size>
{obj_xml}
</annotation>
""",
        encoding="utf-8",
    )


def test_voc_box_converted_and_normalized(tmp_path):
    xml_path = tmp_path / "sample.xml"
    _write_voc_xml(xml_path, 100, 200, [("with_mask", 10, 20, 50, 120)])
    class_map = {name: i for i, name in enumerate(CLASSES)}

    lines, stats = voc_xml_to_yolo(xml_path, class_map, drop=set())

    assert lines == ["0 0.300000 0.350000 0.400000 0.500000"]
    assert stats == {"skipped_invalid": 0, "dropped": 0}


def test_unknown_label_raises(tmp_path):
    xml_path = tmp_path / "unknown.xml"
    _write_voc_xml(xml_path, 100, 100, [("mask_weared_incorrect", 10, 10, 50, 50)])
    class_map = {name: i for i, name in enumerate(CLASSES)}

    with pytest.raises(ValueError):
        voc_xml_to_yolo(xml_path, class_map, drop=set())

    lines, stats = voc_xml_to_yolo(xml_path, class_map, drop={"mask_weared_incorrect"})
    assert lines == []
    assert stats["dropped"] == 1


def test_invalid_box_skipped(tmp_path):
    xml_path = tmp_path / "invalid.xml"
    _write_voc_xml(xml_path, 100, 100, [("with_mask", 50, 10, 50, 50)])
    class_map = {name: i for i, name in enumerate(CLASSES)}

    lines, stats = voc_xml_to_yolo(xml_path, class_map, drop=set())

    assert lines == []
    assert stats["skipped_invalid"] == 1


def test_no_objects_gives_empty_lines(tmp_path):
    xml_path = tmp_path / "empty.xml"
    _write_voc_xml(xml_path, 100, 100, [])
    class_map = {name: i for i, name in enumerate(CLASSES)}

    lines, stats = voc_xml_to_yolo(xml_path, class_map, drop=set())

    assert lines == []
    assert stats == {"skipped_invalid": 0, "dropped": 0}


def test_split_deterministic_disjoint_complete():
    items = [f"img_{i:03d}" for i in range(100)]

    split_a = split_items(items, (0.7, 0.15, 0.15), seed=42)
    split_b = split_items(items, (0.7, 0.15, 0.15), seed=42)

    assert split_a == split_b
    train, val, test = set(split_a["train"]), set(split_a["val"]), set(split_a["test"])
    assert len(split_a["train"]) == 70
    assert len(split_a["val"]) == 15
    assert len(split_a["test"]) == 15
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(items)


def test_out_of_bounds_box_skipped_not_clamped(tmp_path):
    xml_path = tmp_path / "oob.xml"
    _write_voc_xml(
        xml_path,
        100,
        100,
        [
            ("with_mask", -1, 10, 50, 50),
            ("with_mask", 10, -2, 50, 50),
            ("with_mask", 10, 10, 101, 50),
            ("with_mask", 10, 10, 50, 105),
            ("without_mask", 10, 50, 50, 50),
        ],
    )
    class_map = {name: i for i, name in enumerate(CLASSES)}

    lines, stats = voc_xml_to_yolo(xml_path, class_map, drop=set())

    assert lines == []
    assert stats == {"skipped_invalid": 5, "dropped": 0}


def test_cli_voc_end_to_end_with_mismatches_and_drop(tmp_path):
    raw = tmp_path / "raw"
    out = tmp_path / "yolo"
    data_yaml = tmp_path / "configs" / "data.yaml"
    (raw / "images").mkdir(parents=True)
    (raw / "annotations").mkdir(parents=True)

    for i in range(10):
        ext = ".PNG" if i == 0 else ".jpg"
        (raw / "images" / f"img_{i:02d}{ext}").write_bytes(b"fake-img")
        objs = [("with_mask", 10, 20, 50, 80)]
        if i == 1:
            objs = []
        elif i == 2:
            objs = [
                ("without_mask", 10, 10, 40, 60),
                ("mask_weared_incorrect", 50, 10, 90, 60),
                ("with_mask", -5, 10, 20, 40),
            ]
        _write_voc_xml(raw / "annotations" / f"img_{i:02d}.xml", 100, 100, objs)

    (raw / "images" / "orphan_img.jpg").write_bytes(b"orphan")
    _write_voc_xml(raw / "annotations" / "orphan_xml.xml", 100, 100, [])

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.prepare_data",
            "--raw",
            str(raw),
            "--out",
            str(out),
            "--drop",
            "mask_weared_incorrect",
            "--data-yaml",
            str(data_yaml),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "orphan_img" in proc.stdout
    assert "orphan_xml" in proc.stdout
    assert "'dropped': 1" in proc.stdout
    assert "'skipped_invalid': 1" in proc.stdout

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg == {
        "path": out.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "with_mask", 1: "without_mask"},
    }

    split_img_counts = {
        s: len(list((out / "images" / s).iterdir())) for s in ("train", "val", "test")
    }
    split_lbl_counts = {
        s: len(list((out / "labels" / s).iterdir())) for s in ("train", "val", "test")
    }
    assert split_img_counts == {"train": 7, "val": 2, "test": 1}
    assert split_lbl_counts == split_img_counts

    empty_lbls = list(out.glob("labels/*/img_01.txt"))
    assert len(empty_lbls) == 1
    assert empty_lbls[0].read_text(encoding="utf-8") == ""


def test_cli_yolo_presplit_normalizes_valid_and_reports_mismatches(tmp_path, capsys):
    raw = tmp_path / "raw_yolo"
    out = tmp_path / "out_yolo"
    data_yaml = tmp_path / "data.yaml"

    for split in ("train", "valid", "test"):
        (raw / "images" / split).mkdir(parents=True)
        (raw / "labels" / split).mkdir(parents=True)

    (raw / "images" / "train" / "a.jpg").write_bytes(b"img")
    (raw / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (raw / "labels" / "train" / "dangling.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    (raw / "images" / "valid" / "b.png").write_bytes(b"img")
    (raw / "labels" / "valid" / "b.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (raw / "images" / "valid" / "unlabeled.png").write_bytes(b"img")

    (raw / "images" / "test" / "c.jpg").write_bytes(b"img")
    (raw / "labels" / "test" / "c.txt").write_text("0 0.4 0.4 0.1 0.1\n", encoding="utf-8")

    main(["--raw", str(raw), "--out", str(out), "--data-yaml", str(data_yaml)])
    captured = capsys.readouterr().out

    assert "valid/unlabeled" in captured
    assert "train/dangling" in captured
    assert (out / "images" / "val" / "b.png").is_file()
    assert (out / "labels" / "val" / "b.txt").is_file()
    assert not (out / "images" / "valid").exists()
    assert not (out / "images" / "val" / "unlabeled.png").exists()
    assert not (out / "labels" / "train" / "dangling.txt").exists()

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["path"] == out.resolve().as_posix()
    assert cfg["names"] == {0: "with_mask", 1: "without_mask"}


def test_cli_yolo_unsplit_splits_and_writes_yaml(tmp_path):
    raw = tmp_path / "raw_unsplit"
    out = tmp_path / "out_unsplit"
    data_yaml = tmp_path / "data.yaml"
    (raw / "images").mkdir(parents=True)
    (raw / "labels").mkdir(parents=True)

    for i in range(20):
        (raw / "images" / f"s_{i:02d}.jpg").write_bytes(b"img")
        (raw / "labels" / f"s_{i:02d}.txt").write_text(
            f"{i % 2} 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8"
        )

    main(["--raw", str(raw), "--out", str(out), "--data-yaml", str(data_yaml)])

    assert len(list((out / "images" / "train").iterdir())) == 14
    assert len(list((out / "images" / "val").iterdir())) == 3
    assert len(list((out / "images" / "test").iterdir())) == 3
    assert data_yaml.is_file()
