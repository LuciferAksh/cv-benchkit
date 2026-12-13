import copy
import json
from pathlib import Path

import pytest

from cv_benchkit.cli import main

SPLIT_COCO = {
    "images": [
        {"id": 1, "file_name": "train1.jpg", "width": 640, "height": 480},
        {"id": 2, "file_name": "train2.jpg", "width": 640, "height": 480},
        {"id": 3, "file_name": "val1.jpg", "width": 640, "height": 480},
        {"id": 4, "file_name": "val2.jpg", "width": 640, "height": 480},
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 0,
            "bbox": [10.0, 10.0, 20.0, 20.0],
            "area": 400.0,
            "iscrowd": 0,
        },
        {
            "id": 2,
            "image_id": 1,
            "category_id": 0,
            "bbox": [30.0, 30.0, 15.0, 15.0],
            "area": 225.0,
            "iscrowd": 0,
        },
        {
            "id": 3,
            "image_id": 2,
            "category_id": 0,
            "bbox": [5.0, 5.0, 25.0, 25.0],
            "area": 625.0,
            "iscrowd": 0,
        },
        {
            "id": 4,
            "image_id": 3,
            "category_id": 1,
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "area": 100.0,
            "iscrowd": 0,
        },
        {
            "id": 5,
            "image_id": 4,
            "category_id": 1,
            "bbox": [5.0, 5.0, 15.0, 15.0],
            "area": 225.0,
            "iscrowd": 0,
        },
    ],
    "categories": [
        {"id": 0, "name": "cat"},
        {"id": 1, "name": "dog"},
    ],
}


def _write_coco_json(tmp_path: Path, data: dict) -> Path:
    file_path = tmp_path / "coco.json"
    file_path.write_text(json.dumps(data), encoding="utf-8")
    return file_path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_split_sums(
    train_path: Path, val_path: Path, total_images: int, total_annotations: int
) -> None:
    train = _read_json(train_path)
    val = _read_json(val_path)
    assert len(train["images"]) + len(val["images"]) == total_images
    expected = len(train["annotations"]) + len(val["annotations"])
    assert expected == total_annotations
    for ann in train["annotations"]:
        assert ann["image_id"] in {img["id"] for img in train["images"]}
    for ann in val["annotations"]:
        assert ann["image_id"] in {img["id"] for img in val["images"]}


class TestSplitCLI:
    """Tests for the ``cv-benchkit split`` subcommand."""

    def test_split_valid_ratio(self, tmp_path: Path) -> None:
        """Split a dataset with a valid ratio."""
        input_file = _write_coco_json(tmp_path, SPLIT_COCO)
        output_dir = tmp_path / "output"
        result = main(
            [
                "split",
                str(input_file),
                "--train-ratio",
                "0.5",
                "--output-dir",
                str(output_dir),
                "--seed",
                "42",
            ]
        )
        assert result == 0
        _check_split_sums(output_dir / "train.json", output_dir / "val.json", 4, 5)

    def test_split_default_train_ratio(self, tmp_path: Path) -> None:
        """Split using the default train_ratio of 0.8."""
        input_file = _write_coco_json(tmp_path, SPLIT_COCO)
        output_dir = tmp_path / "output"
        result = main(["split", str(input_file), "--output-dir", str(output_dir), "--seed", "42"])
        assert result == 0
        _check_split_sums(output_dir / "train.json", output_dir / "val.json", 4, 5)

    def test_split_boundary_lower(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """Reject train_ratio <= 0.0."""
        input_file = _write_coco_json(tmp_path, SPLIT_COCO)
        output_dir = tmp_path / "output"
        result = main(
            [
                "split",
                str(input_file),
                "--train-ratio",
                "0.0",
                "--output-dir",
                str(output_dir),
                "--seed",
                "42",
            ]
        )
        assert result == 1
        captured = capsys.readouterr()
        assert "must be in (0.0, 1.0)" in captured.err

    def test_split_boundary_upper(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """Reject train_ratio >= 1.0."""
        input_file = _write_coco_json(tmp_path, SPLIT_COCO)
        output_dir = tmp_path / "output"
        result = main(
            [
                "split",
                str(input_file),
                "--train-ratio",
                "1.0",
                "--output-dir",
                str(output_dir),
                "--seed",
                "42",
            ]
        )
        assert result == 1
        captured = capsys.readouterr()
        assert "must be in (0.0, 1.0)" in captured.err

    def test_split_boundary_negative(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Reject negative train_ratio."""
        input_file = _write_coco_json(tmp_path, SPLIT_COCO)
        output_dir = tmp_path / "output"
        result = main(
            [
                "split",
                str(input_file),
                "--train-ratio",
                "-0.5",
                "--output-dir",
                str(output_dir),
                "--seed",
                "42",
            ]
        )
        assert result == 1
        captured = capsys.readouterr()
        assert "must be in (0.0, 1.0)" in captured.err

    def test_split_output_files_exist(self, tmp_path: Path) -> None:
        """Verify that train.json and val.json are created."""
        input_file = _write_coco_json(tmp_path, SPLIT_COCO)
        output_dir = tmp_path / "output"
        result = main(["split", str(input_file), "--output-dir", str(output_dir), "--seed", "42"])
        assert result == 0
        assert (output_dir / "train.json").exists()
        assert (output_dir / "val.json").exists()

    def test_split_empty_dataset(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """Handle an empty COCO dataset (no images, no annotations)."""
        empty_data = {"images": [], "annotations": [], "categories": []}
        input_file = tmp_path / "empty.json"
        input_file.write_text(json.dumps(empty_data), encoding="utf-8")
        output_dir = tmp_path / "output"
        result = main(["split", str(input_file), "--output-dir", str(output_dir), "--seed", "42"])
        assert result == 0
        train = _read_json(output_dir / "train.json")
        val = _read_json(output_dir / "val.json")
        assert train["images"] == []
        assert train["annotations"] == []
        assert val["images"] == []
        assert val["annotations"] == []

    def test_split_preserves_unannotated_images(self, tmp_path: Path) -> None:
        """Unannotated images must not be dropped by the split."""
        data = copy.deepcopy(SPLIT_COCO)
        data["images"].append(
            {"id": 5, "file_name": "unannotated.jpg", "width": 640, "height": 480}
        )
        input_file = _write_coco_json(tmp_path, data)
        output_dir = tmp_path / "output"
        result = main(
            [
                "split",
                str(input_file),
                "--train-ratio",
                "0.6",
                "--output-dir",
                str(output_dir),
                "--seed",
                "42",
            ]
        )
        assert result == 0
        train = _read_json(output_dir / "train.json")
        val = _read_json(output_dir / "val.json")
        train_ids = {img["id"] for img in train["images"]}
        val_ids = {img["id"] for img in val["images"]}
        assert len(train["images"]) + len(val["images"]) == len(data["images"]) == 5
        assert train_ids.isdisjoint(val_ids)
        assert train_ids | val_ids == {img["id"] for img in data["images"]}
        assert 5 in train_ids | val_ids
        _check_split_sums(output_dir / "train.json", output_dir / "val.json", 5, 5)

    def test_split_same_seed_is_deterministic(self, tmp_path: Path) -> None:
        """Identical inputs and seed produce identical splits."""
        input_file = _write_coco_json(tmp_path, SPLIT_COCO)
        outputs = []
        for idx in range(2):
            output_dir = tmp_path / f"out{idx}"
            result = main(
                [
                    "split",
                    str(input_file),
                    "--train-ratio",
                    "0.5",
                    "--output-dir",
                    str(output_dir),
                    "--seed",
                    "42",
                ]
            )
            assert result == 0
            outputs.append(
                (
                    _read_json(output_dir / "train.json"),
                    _read_json(output_dir / "val.json"),
                )
            )
        assert outputs[0] == outputs[1]

    def test_split_deterministic_regardless_of_image_order(self, tmp_path: Path) -> None:
        """Seeded split must not depend on input image/set ordering."""
        reordered = copy.deepcopy(SPLIT_COCO)
        reordered["images"] = list(reversed(reordered["images"]))
        splits = []
        for name, data in (("orig", SPLIT_COCO), ("reversed", reordered)):
            input_file = tmp_path / f"{name}.json"
            input_file.write_text(json.dumps(data), encoding="utf-8")
            output_dir = tmp_path / f"out_{name}"
            result = main(
                [
                    "split",
                    str(input_file),
                    "--train-ratio",
                    "0.5",
                    "--output-dir",
                    str(output_dir),
                    "--seed",
                    "42",
                ]
            )
            assert result == 0
            splits.append(
                (
                    {img["id"] for img in _read_json(output_dir / "train.json")["images"]},
                    {img["id"] for img in _read_json(output_dir / "val.json")["images"]},
                )
            )
        assert splits[0] == splits[1]
