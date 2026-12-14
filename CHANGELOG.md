# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.6] - 2026-12-14

### Added
- **KITTI 2D Object Detection Converters (`kitti_to_coco`, `coco_to_kitti`)**: Added bidirectional KITTI 2D label conversion with 15-field formatting/parsing, optional image dimensions (`image_width`/`image_height` or `image_sizes`), truncated/occluded attribute preservation, explicit `DontCare` handling, and top-level exports in `cv_benchkit` ([#105](https://github.com/udayraj1238/cv-benchkit/pull/105) by [@flaviomartil](https://github.com/flaviomartil)).
- **COCO Dataset Split CLI (`cv-benchkit split`)**: Added `cv-benchkit split` (`--ratio`, `--seed`, `--output-train`, `--output-val`) to split COCO datasets into deterministic train/validation subsets while preserving category definitions, unannotated images, and annotation links ([#106](https://github.com/udayraj1238/cv-benchkit/pull/106) by [@flaviomartil](https://github.com/flaviomartil)).

### Documentation
- **`cv-benchkit lint` CLI Reference**: Documented `cv-benchkit lint` options (`--strict`, `--json`), checks, examples, and exit codes in `docs/cli_reference.md` ([#102](https://github.com/udayraj1238/cv-benchkit/pull/102) by [@hyinorbit-code](https://github.com/hyinorbit-code)).
- **Converter & Metric Docstrings**: Expanded `compute_giou` documentation with enclosing-box and penalty definitions, degenerate branch behavior, `[-1, 1]` range, and runnable doctests ([#103](https://github.com/udayraj1238/cv-benchkit/pull/103) by [@AmmarBasha2011](https://github.com/AmmarBasha2011)), and documented `cxcywh_to_xyxy` equations, `float64` casting, 1-D/empty behavior, `ValueError` guards, and doctests ([#104](https://github.com/udayraj1238/cv-benchkit/pull/104) by [@AmmarBasha2011](https://github.com/AmmarBasha2011)).

## [0.2.5] - 2026-12-04

### Added
- **Dataset Quality Audit CLI (`cv-benchkit lint`)**: Added `cv-benchkit lint` (`--strict`, `--json`) to detect out-of-bounds bounding boxes, duplicate annotations, unused categories, unannotated images, and zero-area or inverted boxes in COCO datasets ([#99](https://github.com/udayraj1238/cv-benchkit/pull/99) by [@crx-21](https://github.com/crx-21)).
- **CVAT XML to COCO Converter (`cvat_to_coco`)**: Added `cvat_to_coco` supporting raw CVAT XML 1.1 strings or file paths with alphabetical or explicit category mapping and Pydantic COCO validation, exported from `cv_benchkit` ([#98](https://github.com/udayraj1238/cv-benchkit/pull/98) by [@priyanshiranawat15](https://github.com/priyanshiranawat15)).
- **LabelMe JSON to COCO Converter (`labelme_to_coco`)**: Added `labelme_to_coco` supporting single JSON files or sorted directories, rectangle (including reversed points) and polygon tight-bbox conversion, dimension/path validation, and exported it from `cv_benchkit` ([#100](https://github.com/udayraj1238/cv-benchkit/pull/100) by [@priyanshiranawat15](https://github.com/priyanshiranawat15)).

### Documentation
- **CLI Reference Expansion**: Updated `docs/cli_reference.md` to document `--version`, `convert` input validation guards, `stats`, and `filter` ([#97](https://github.com/udayraj1238/cv-benchkit/pull/97) by [@Sohana-018](https://github.com/Sohana-018)).

## [0.2.4] - 2026-11-30

### Added
- **Soft-NMS (`compute_soft_nms`)**: Implemented Soft-NMS (`method="linear"` and `method="gaussian"`) with `O(N)` greedy score decay following Bodla et al. (ICCV 2017) and exported it from `cv_benchkit` ([#93](https://github.com/udayraj1238/cv-benchkit/pull/93) by [@ritanjay](https://github.com/ritanjay)).
- **CLI Reference Guide**: Added initial `docs/cli_reference.md` covering `cv-benchkit convert`, `cv-benchkit validate`, options, behavior, examples, and exit codes ([#19](https://github.com/udayraj1238/cv-benchkit/pull/19) by [@agenticsymphony-tech](https://github.com/agenticsymphony-tech)).

### Documentation
- **`xyxy_to_xywh` NumPy Docstrings & Doctests**: Added a `Notes` section and 8 runnable `Examples` doctests covering list, 1D/2D NumPy array, PyTorch tensor, and empty inputs ([#94](https://github.com/udayraj1238/cv-benchkit/pull/94) by [@crx-21](https://github.com/crx-21)).
- **`compute_confusion_matrix` Background Layout Docs**: Documented that background uses index `num_classes` with false negatives in the last column, false positives in the last row, and a `3 × 3` two-class example ([#95](https://github.com/udayraj1238/cv-benchkit/pull/95) by [@SandeshKumar1](https://github.com/SandeshKumar1)).

## [0.2.3] - 2026-11-26

### Added
- **COCO Dataset Filter CLI (`cv-benchkit filter`)**: Added `filter` subcommand supporting category name/ID filtering (`--categories`), bounding-box area bounds (`--min-area`, `--max-area`), and `--drop-empty-images` while preserving COCO metadata and annotation IDs ([#91](https://github.com/udayraj1238/cv-benchkit/pull/91) by [@BhushanSonar10](https://github.com/BhushanSonar10)).
- **Greedy Non-Maximum Suppression (`compute_nms`)**: Implemented `compute_nms(boxes, scores, iou_threshold=0.5, class_ids=None)` with `O(N)` per-step `compute_iou` evaluation, stable score ordering, and optional class-aware mode ([#90](https://github.com/udayraj1238/cv-benchkit/pull/90) by [@ritanjay](https://github.com/ritanjay)).

### Fixed
- **Convert CLI Input Path Validation**: Validated input path types (`file` vs `directory`) across `coco`/`yolo`/`voc` conversion sources with explicit error messages ([#89](https://github.com/udayraj1238/cv-benchkit/pull/89) by [@pratuyshswain](https://github.com/pratuyshswain)).
- **Confusion Matrix Input Validation**: Reordered `num_classes <= 0` check before label-range validation and rejected multidimensional label arrays (`ndim > 1`) in `compute_confusion_matrix()` ([#92](https://github.com/udayraj1238/cv-benchkit/pull/92) by [@DevByPurva](https://github.com/DevByPurva)).

## [0.2.2] - 2026-11-24

### Added
- **Average Precision Calculation**: Implemented `compute_average_precision(precision, recall, method="all_points")` supporting both COCO / PASCAL VOC 2010+ all-point interpolation and PASCAL VOC 2007 11-point interpolation with monotonic precision envelopes ([#88](https://github.com/udayraj1238/cv-benchkit/pull/88) by [@Malaika-Abid](https://github.com/Malaika-Abid)).

### Fixed
- **COCO `iscrowd` Binary Validation**: Enforced strict `0` or `1` binary integer constraint on `iscrowd` field in `COCOAnnotation` using Pydantic validation ([#87](https://github.com/udayraj1238/cv-benchkit/pull/87) by [@haseemajaz](https://github.com/haseemajaz)).
- **COCO Polygon Segmentation Validation**: Added validation and normalization for COCO polygon segmentations, rejecting non-list or odd-length coordinate sequences ([#86](https://github.com/udayraj1238/cv-benchkit/pull/86) by [@LuciferAksh](https://github.com/LuciferAksh)).
- **Metrics Box Array Dimension Rejection**: Reject bounding box arrays with more than two dimensions (e.g. 3D tensors) in IoU computation functions with clear `ValueError` ([#85](https://github.com/udayraj1238/cv-benchkit/pull/85) by [@sharvmahajan](https://github.com/sharvmahajan)).

## [0.2.1] - 2026-11-21

### Added
- Precision-recall curve computation (`compute_precision_recall_curve`) ([#79](https://github.com/udayraj1238/cv-benchkit/pull/79) by [@Malaika-Abid](https://github.com/Malaika-Abid)).
- Comprehensive coordinate format documentation in README ([#82](https://github.com/udayraj1238/cv-benchkit/pull/82) by [@HiZhenyu](https://github.com/HiZhenyu)).

### Fixed
- Reject empty category names in YOLO and VOC converters ([#50](https://github.com/udayraj1238/cv-benchkit/pull/50) by [@sharvmahajan](https://github.com/sharvmahajan)).
- Validate non-negative bounding box dimensions in `BBox` ([#51](https://github.com/udayraj1238/cv-benchkit/pull/51) by [@Rainyyyyyyy111](https://github.com/Rainyyyyyyy111)).

## [0.2.0] - 2026-11-19

### Added
- Complete IoU metrics suite (DIoU, CIoU, confusion matrix).
- Dataset translators between COCO, YOLO, and VOC formats.
- CLI subcommands for dataset conversion and validation.
