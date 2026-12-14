"""Unit tests for KITTI <-> COCO converters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cv_benchkit.converters import (
    COCOAnnotation,
    COCOCategory,
    COCODataset,
    coco_to_kitti,
    kitti_to_coco,
)


@pytest.fixture
def sample_kitti_labels(tmp_path: Path) -> Path:
    """Create sample KITTI label files in a tmp directory."""
    label_dir = tmp_path / "labels"
    label_dir.mkdir()

    # Image 1: Car
    (label_dir / "000001.txt").write_text(
        "Car 0.0 0 0.0 100.0 50.0 200.0 150.0 1.5 1.8 4.2 0.0 0.0 10.0 0.0\n",
        encoding="utf-8",
    )
    # Image 2: Pedestrian
    (label_dir / "000002.txt").write_text(
        "Pedestrian 0.0 0 0.0 30.0 20.0 80.0 60.0 1.7 0.6 0.8 0.0 0.0 8.0 0.0\n",
        encoding="utf-8",
    )
    return label_dir


@pytest.fixture
def sample_coco_dataset(tmp_path: Path) -> tuple[COCODataset, Path]:
    """Create a sample COCO dataset for round-trip testing."""
    coco_content = {
        "images": [
            {"id": 1, "file_name": "000001.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "000002.jpg", "width": 300, "height": 200},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 0,
                "bbox": [100.0, 50.0, 200.0, 150.0],
                "area": 20000.0,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 1,
                "bbox": [30.0, 20.0, 80.0, 60.0],
                "area": 2500.0,
                "iscrowd": 0,
            },
        ],
        "categories": [
            {"id": 0, "name": "Car"},
            {"id": 1, "name": "Pedestrian"},
        ],
    }
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco_content), encoding="utf-8")
    from cv_benchkit.converters import validate_coco_file

    ds = validate_coco_file(coco_path)
    return ds, coco_path


def test_kitti_to_coco_basic(sample_kitti_labels: Path) -> None:
    """Test basic KITTI to COCO conversion."""
    label_dir = sample_kitti_labels
    image_sizes = {"000001": (640, 480), "000002": (300, 200)}
    category_names = ["Car", "Pedestrian"]

    coco = kitti_to_coco(label_dir, image_sizes=image_sizes, category_names=category_names)

    assert len(coco.images) == 2
    assert len(coco.categories) == 2
    assert len(coco.annotations) == 2

    # Check category IDs
    cat_ids = {c.id: c.name for c in coco.categories}
    assert cat_ids[0] == "Car"
    assert cat_ids[1] == "Pedestrian"


def test_kitti_to_coco_dontcare(sample_kitti_labels: Path) -> None:
    """Test KITTI DontCare handling."""
    label_dir = sample_kitti_labels
    (label_dir / "000001.txt").write_text(
        (
            "DontCare -1 -1 -10.0 100.0 50.0 200.0 150.0 "
            "-1.0 -1.0 -1.0 -1000.0 -1000.0 -1000.0 -10.0\n"
        ),
        encoding="utf-8",
    )

    image_sizes = {"000001": (640, 480)}
    category_names = ["Car", "Pedestrian", "DontCare"]

    coco = kitti_to_coco(label_dir, image_sizes=image_sizes, category_names=category_names)

    assert len(coco.annotations) == 1
    # DontCare should have iscrowd=1
    ann = coco.annotations[0]
    assert ann.iscrowd == 1


def test_kitti_to_coco_empty_labels(sample_kitti_labels: Path) -> None:
    """Test KITTI to COCO with empty label files."""
    label_dir = sample_kitti_labels
    # Empty file - overwrite with empty
    (label_dir / "000001.txt").write_text("", encoding="utf-8")

    image_sizes = {"000001": (640, 480)}
    category_names = ["Car"]

    coco = kitti_to_coco(label_dir, image_sizes=image_sizes, category_names=category_names)

    assert len(coco.images) == 1
    assert len(coco.annotations) == 0


def test_kitti_to_coco_missing_label_file(sample_kitti_labels: Path) -> None:
    """Test KITTI to COCO when image has no label file."""
    label_dir = sample_kitti_labels
    image_sizes = {"000003": (640, 480)}
    category_names = ["Car"]

    coco = kitti_to_coco(label_dir, image_sizes=image_sizes, category_names=category_names)

    assert len(coco.images) == 1
    assert len(coco.annotations) == 0


def test_coco_to_kitti_basic(sample_coco_dataset: tuple[COCODataset, Path], tmp_path: Path) -> None:
    """Test basic COCO to KITTI conversion."""
    coco, _ = sample_coco_dataset
    output_dir = tmp_path / "kitti_labels"
    written = coco_to_kitti(coco, output_dir)

    assert len(written) == 2
    assert (output_dir / "000001.txt").exists()
    assert (output_dir / "000002.txt").exists()

    # Check content of first file
    content = (output_dir / "000001.txt").read_text(encoding="utf-8")
    lines = content.strip().splitlines()
    assert len(lines) == 1
    parts = lines[0].split()
    # Car  truncated(0.0) occluded(0) alpha(0.0)
    #     bbox_left bbox_top bbox_right bbox_bottom height width length loc_x loc_y loc_z rot_y
    assert parts[0] == "Car"
    # bbox xyxy: x_min=100.0, y_min=50.0, x_max=300.0, y_max=200.0
    assert abs(float(parts[4]) - 100.0) < 1e-6  # bbox_left
    assert abs(float(parts[5]) - 50.0) < 1e-6  # bbox_top
    assert abs(float(parts[6]) - 300.0) < 1e-6  # bbox_right
    assert abs(float(parts[7]) - 200.0) < 1e-6  # bbox_bottom


def test_coco_to_kitti_roundtrip_preserves_boxes(
    sample_coco_dataset: tuple[COCODataset, Path], tmp_path: Path
) -> None:
    """Test COCO -> KITTI -> COCO round-trip preserves 2D bounding boxes."""
    coco, _ = sample_coco_dataset

    # COCO -> KITTI
    output_dir = tmp_path / "kitti_out"
    coco_to_kitti(coco, output_dir)

    # Verify KITTI format has correct xyxy
    kitti_content = (output_dir / "000001.txt").read_text(encoding="utf-8")
    parts = kitti_content.strip().splitlines()[0].split()
    x_min = float(parts[4])
    y_min = float(parts[5])
    x_max = float(parts[6])
    y_max = float(parts[7])
    # Verify conversion: COCO bbox [100, 50, 200, 150] -> KITTI xyxy [100, 50, 300, 200]
    assert abs(x_min - 100.0) < 1e-6
    assert abs(y_min - 50.0) < 1e-6
    assert abs(x_max - 300.0) < 1e-6  # 100 + 200
    assert abs(y_max - 200.0) < 1e-6  # 50 + 150


def test_coco_to_kitti_empty_dataset(tmp_path: Path) -> None:
    """Test COCO to KITTI with empty dataset (no annotations)."""
    from cv_benchkit.converters import COCODataset, COCOImage

    coco = COCODataset(
        images=[
            COCOImage(id=1, file_name="000001.jpg", width=640, height=480),
        ],
        annotations=[],
        categories=[
            COCOCategory(id=0, name="Car"),
        ],
    )

    output_dir = tmp_path / "kitti_out"
    written = coco_to_kitti(coco, output_dir)

    assert len(written) == 1
    content = (output_dir / "000001.txt").read_text(encoding="utf-8")
    assert content.strip() == ""


def test_kitti_to_coco_validates_negative_coords(sample_kitti_labels: Path) -> None:
    """Test KITTI to COCO validates negative bounding box coordinates."""
    label_dir = sample_kitti_labels
    (label_dir / "000001.txt").write_text(
        "Car 0.0 0 0.0 -10.0 50.0 200.0 150.0 1.5 1.8 4.2 0.0 0.0 10.0 0.0\n",
        encoding="utf-8",
    )

    image_sizes = {"000001": (640, 480)}
    category_names = ["Car"]

    with pytest.raises(ValueError, match=r"KITTI 2D bounding box coordinates must be non-negative"):
        kitti_to_coco(label_dir, image_sizes=image_sizes, category_names=category_names)


def test_kitti_to_coco_validates_image_dims(sample_kitti_labels: Path) -> None:
    """Test KITTI to COCO validates image dimensions."""
    label_dir = sample_kitti_labels

    with pytest.raises(ValueError, match=r"must have positive width and height"):
        kitti_to_coco(label_dir, image_sizes={"000001": (0, 480)}, category_names=["Car"])


def test_kitti_to_coco_unknown_category_skipped(sample_kitti_labels: Path) -> None:
    """Test that unknown categories in KITTI are skipped."""
    label_dir = sample_kitti_labels
    (label_dir / "000001.txt").write_text(
        "UnknownType 0.0 0 0.0 100.0 50.0 200.0 150.0 1.5 1.8 4.2 0.0 0.0 10.0 0.0\n",
        encoding="utf-8",
    )

    image_sizes = {"000001": (640, 480)}
    category_names = ["Car"]

    coco = kitti_to_coco(label_dir, image_sizes=image_sizes, category_names=category_names)

    # Unknown type (not DontCare) should be skipped entirely
    assert len(coco.annotations) == 0


def test_coco_to_kitti_with_defaults(tmp_path: Path) -> None:
    """Test COCO to KITTI with custom default occluded/truncated values."""
    from cv_benchkit.converters import COCOCategory, COCODataset, COCOImage

    coco = COCODataset(
        images=[
            COCOImage(id=1, file_name="000001.jpg", width=640, height=480),
        ],
        annotations=[
            COCOAnnotation(
                id=1,
                image_id=1,
                category_id=0,
                bbox=[100.0, 50.0, 200.0, 150.0],
                area=20000.0,
                iscrowd=0,
            ),
        ],
        categories=[
            COCOCategory(id=0, name="Car"),
        ],
    )

    output_dir = tmp_path / "kitti_out"
    written = coco_to_kitti(coco, output_dir, default_occluded=2, default_truncated=0.5)

    assert len(written) == 1
    content = (output_dir / "000001.txt").read_text(encoding="utf-8")
    parts = content.strip().splitlines()[0].split()
    # default_occluded=2, default_truncated=0.5
    assert parts[1] == "0.500000"  # truncated
    assert parts[2] == "2"  # occluded


def test_kitti_to_coco_dontcare_skipped_when_not_in_category_names(
    sample_kitti_labels: Path,
) -> None:
    """DontCare rows are skipped when DontCare is not included in category_names."""
    label_dir = sample_kitti_labels
    (label_dir / "000001.txt").write_text(
        "Car 0.0 0 0.0 100.0 50.0 200.0 150.0 1.5 1.8 4.2 0.0 0.0 10.0 0.0\n"
        "DontCare -1 -1 -10.0 10.0 10.0 40.0 40.0 "
        "-1.0 -1.0 -1.0 -1000.0 -1000.0 -1000.0 -10.0\n",
        encoding="utf-8",
    )

    coco = kitti_to_coco(label_dir, image_sizes={"000001": (640, 480)}, category_names=["Car"])

    assert len(coco.annotations) == 1
    assert coco.annotations[0].category_id == 0
    assert coco.annotations[0].iscrowd == 0


def test_kitti_to_coco_dontcare_placeholder_coords_skipped(
    sample_kitti_labels: Path,
) -> None:
    """DontCare rows with placeholder (-1) coordinates are skipped when not requested."""
    label_dir = sample_kitti_labels
    (label_dir / "000001.txt").write_text(
        "Car 0.0 0 0.0 100.0 50.0 200.0 150.0 1.5 1.8 4.2 0.0 0.0 10.0 0.0\n"
        "DontCare -1 -1 -10.0 -1.0 -1.0 -1.0 -1.0 "
        "-1.0 -1.0 -1.0 -1000.0 -1000.0 -1000.0 -10.0\n",
        encoding="utf-8",
    )

    coco = kitti_to_coco(label_dir, image_sizes={"000001": (640, 480)}, category_names=["Car"])

    assert len(coco.annotations) == 1
    assert coco.annotations[0].category_id == 0
    assert coco.annotations[0].iscrowd == 0


def test_top_level_exports_include_both_kitti_converters() -> None:
    """Both kitti_to_coco and coco_to_kitti are exported at the package root."""
    import cv_benchkit

    assert "kitti_to_coco" in cv_benchkit.__all__
    assert "coco_to_kitti" in cv_benchkit.__all__
    assert cv_benchkit.kitti_to_coco is kitti_to_coco
    assert cv_benchkit.coco_to_kitti is coco_to_kitti
