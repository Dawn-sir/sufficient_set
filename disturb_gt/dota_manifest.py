from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from disturb_reporting.io_utils import write_csv_rows, write_json, write_jsonl
from disturb_reporting.schema import DOTA_V15_CLASS_NAMES

from .geometry import polygon_area, qbox_to_obb


SUPPORTED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
# DOTA_LABEL_NORMALIZATION = {
#     "plane": "plane",
#     "baseball-diamond": "baseball_diamond",
#     "bridge": "bridge",
#     "ground-track-field": "ground_track_field",
#     "small-vehicle": "small_vehicle",
#     "large-vehicle": "large_vehicle",
#     "ship": "ship",
#     "tennis-court": "tennis_court",
#     "basketball-court": "basketball_court",
#     "storage-tank": "storage_tank",
#     "soccer-ball-field": "soccer_ball_field",
#     "roundabout": "roundabout",
#     "harbor": "harbor",
#     "swimming-pool": "swimming_pool",
#     "helicopter": "helicopter",
#     "container-crane": "container_crane",
# }
DOTA_LABEL_NORMALIZATION = {
    "ship": "ship"
}
DOTA_CATEGORY_TO_ID = {name: index for index, name in enumerate(DOTA_V15_CLASS_NAMES)}


def normalize_dota_category_name(raw_name: str) -> str:
    cleaned = str(raw_name).strip().lower()
    if cleaned in DOTA_LABEL_NORMALIZATION:
        return DOTA_LABEL_NORMALIZATION[cleaned]
    return cleaned.replace("-", "_")


def lookup_dota_category_id(category_name: str) -> int:
    normalized = normalize_dota_category_name(category_name)
    return int(DOTA_CATEGORY_TO_ID.get(normalized, -1))


def _find_image_for_stem(images_dir: Path, stem: str) -> Optional[Path]:
    for suffix in SUPPORTED_IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _iter_valid_dota_lines(label_path: Path) -> list[str]:
    valid_lines: list[str] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("imagesource") or line.startswith("gsd"):
            continue
        if len(line.split()) >= 10:
            valid_lines.append(line)
    return valid_lines


def _parse_dota_line(line: str) -> dict[str, Any]:
    parts = line.split()
    if len(parts) < 10:
        raise ValueError(f"Expected at least 10 columns in DOTA line, got: {line}")

    qbox = [float(parts[idx]) for idx in range(8)]
    raw_category_name = str(parts[8])
    category_name = normalize_dota_category_name(raw_category_name)
    difficult = int(parts[9])
    return {
        "gt_qbox": qbox,
        "category_name": category_name,
        "category_name_raw": raw_category_name,
        "category_id": lookup_dota_category_id(category_name),
        "difficult": difficult,
    }


def _build_gt_record(
    *,
    image_id: str,
    image_path: Optional[Path],
    label_path: Path,
    object_index: int,
    line_payload: dict[str, Any],
) -> dict[str, Any]:
    qbox = list(line_payload["gt_qbox"])
    gt_obb = qbox_to_obb(qbox)
    return {
        "gt_id": f"{image_id}::gt_{object_index:06d}",
        "image_id": image_id,
        "image_path": str(image_path) if image_path is not None else "",
        "image_found": image_path is not None,
        "label_path": str(label_path),
        "category_id": int(line_payload["category_id"]),
        "category_name": str(line_payload["category_name"]),
        "category_name_raw": str(line_payload["category_name_raw"]),
        "gt_qbox": qbox,
        "gt_obb": gt_obb,
        "difficult": int(line_payload["difficult"]),
        "polygon_area": float(polygon_area(qbox)),
        "gt_area": float(gt_obb[2] * gt_obb[3]),
        "record_status": "valid" if int(line_payload["category_id"]) >= 0 else "unknown_category",
    }


def _build_summary(
    records: list[dict[str, Any]],
    *,
    ann_dir: Path,
    img_dir: Path,
    output_dir: Path,
    total_label_files: int,
    scanned_label_files: int,
) -> dict[str, Any]:
    valid_records = [record for record in records if record["record_status"] == "valid"]
    category_counts = Counter(record["category_name"] for record in valid_records)
    difficult_counts = Counter(int(record["difficult"]) for record in records)
    return {
        "ann_dir": str(ann_dir),
        "img_dir": str(img_dir),
        "output_dir": str(output_dir),
        "total_label_files": int(total_label_files),
        "scanned_label_files": int(scanned_label_files),
        "num_records": len(records),
        "num_valid_records": len(valid_records),
        "num_unknown_category_records": len(records) - len(valid_records),
        "num_missing_image_records": sum(not bool(record["image_found"]) for record in records),
        "category_counts": dict(category_counts),
        "difficult_counts": {str(key): int(value) for key, value in difficult_counts.items()},
    }


def build_dota_gt_manifest(
    ann_dir: Union[str, Path],
    img_dir: Union[str, Path],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    limit_files: Optional[int] = None,
) -> dict[str, Any]:
    ann_root = Path(ann_dir)
    img_root = Path(img_dir)
    output_root = Path(output_dir) if output_dir is not None else ann_root.parent / "gt_manifest"

    all_label_paths = sorted(ann_root.glob("*.txt"))
    label_paths = list(all_label_paths)
    if limit_files is not None:
        label_paths = label_paths[: int(limit_files)]

    records: list[dict[str, Any]] = []
    for label_path in label_paths:
        image_id = label_path.stem
        image_path = _find_image_for_stem(img_root, image_id)
        for object_index, line in enumerate(_iter_valid_dota_lines(label_path)):
            line_payload = _parse_dota_line(line)
            records.append(
                _build_gt_record(
                    image_id=image_id,
                    image_path=image_path,
                    label_path=label_path,
                    object_index=object_index,
                    line_payload=line_payload,
                )
            )

    jsonl_path = write_jsonl(records, output_root / "dota_gt_manifest.jsonl")
    csv_path = write_csv_rows(records, output_root / "dota_gt_manifest.csv")
    summary = _build_summary(
        records,
        ann_dir=ann_root,
        img_dir=img_root,
        output_dir=output_root,
        total_label_files=len(all_label_paths),
        scanned_label_files=len(label_paths),
    )
    summary_path = write_json(summary, output_root / "dota_gt_manifest_summary.json")
    return {
        "records": records,
        "jsonl_path": jsonl_path,
        "csv_path": csv_path,
        "summary_path": summary_path,
        "summary": summary,
        "output_dir": output_root,
    }
