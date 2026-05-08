from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np

from disturb_gt.matching import load_jsonl_records, match_gt_to_detections, match_manifest_with_detector


class _FakeDetector:
    def __init__(self, outputs_by_image: dict[str, list[dict[str, object]]]) -> None:
        self.outputs_by_image = outputs_by_image
        self.batch_size = 2

    def infer_batch(self, images: list[str]) -> list[list[dict[str, object]]]:
        return [self.outputs_by_image[str(image)] for image in images]


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


class DisturbGTMatchingTests(unittest.TestCase):
    def test_match_gt_to_detections_marks_unique_best_as_matched(self) -> None:
        gt_records = [
            {
                "gt_id": "img::gt_000000",
                "image_id": "img",
                "image_path": "img.png",
                "category_id": 5,
                "category_name": "large_vehicle",
                "gt_obb": [50.0, 50.0, 30.0, 10.0, 0.0],
            }
        ]
        detections = [
            {"label": 5, "score": 0.95, "obb": np.asarray([50.0, 50.0, 30.0, 10.0, 0.0])},
            {"label": 5, "score": 0.60, "obb": np.asarray([90.0, 90.0, 30.0, 10.0, 0.0])},
        ]

        results = match_gt_to_detections(gt_records, detections, riou_thr=0.3, ambiguous_gap=0.03)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["match_status"], "matched")
        self.assertEqual(results[0]["det_index"], 0)
        self.assertTrue(results[0]["eligible_for_gt_matched"])

    def test_match_gt_to_detections_marks_conflict_as_ambiguous(self) -> None:
        gt_records = [
            {
                "gt_id": "img::gt_000000",
                "image_id": "img",
                "image_path": "img.png",
                "category_id": 5,
                "category_name": "large_vehicle",
                "gt_obb": [50.0, 50.0, 30.0, 10.0, 0.0],
            },
            {
                "gt_id": "img::gt_000001",
                "image_id": "img",
                "image_path": "img.png",
                "category_id": 5,
                "category_name": "large_vehicle",
                "gt_obb": [52.0, 50.0, 30.0, 10.0, 0.0],
            },
        ]
        detections = [
            {"label": 5, "score": 0.95, "obb": np.asarray([51.0, 50.0, 30.0, 10.0, 0.0])},
        ]

        results = match_gt_to_detections(gt_records, detections, riou_thr=0.3, ambiguous_gap=0.10)

        statuses = {record["gt_id"]: record["match_status"] for record in results}
        self.assertIn("ambiguous", set(statuses.values()))
        self.assertFalse(all(record["eligible_for_gt_matched"] for record in results))

    def test_match_manifest_with_detector_writes_outputs(self) -> None:
        root = Path("tests") / f"_tmp_disturb_gt_match_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        manifest_path = root / "manifest.jsonl"
        output_dir = root / "match_outputs"

        try:
            records = [
                {
                    "gt_id": "img1::gt_000000",
                    "image_id": "img1",
                    "image_path": "img1.png",
                    "image_found": True,
                    "category_id": 4,
                    "category_name": "small_vehicle",
                    "gt_obb": [10.0, 10.0, 12.0, 6.0, 0.0],
                },
                {
                    "gt_id": "img2::gt_000000",
                    "image_id": "img2",
                    "image_path": "img2.png",
                    "image_found": True,
                    "category_id": 5,
                    "category_name": "large_vehicle",
                    "gt_obb": [20.0, 20.0, 20.0, 8.0, 0.0],
                },
            ]
            _write_jsonl(manifest_path, records)
            detector = _FakeDetector(
                {
                    "img1.png": [{"label": 4, "score": 0.91, "obb": np.asarray([10.0, 10.0, 12.0, 6.0, 0.0])}],
                    "img2.png": [{"label": 5, "score": 0.88, "obb": np.asarray([20.0, 20.0, 20.0, 8.0, 0.0])}],
                }
            )

            result = match_manifest_with_detector(
                manifest_path,
                detector,
                output_dir=output_dir,
                riou_thr=0.3,
                ambiguous_gap=0.03,
            )

            self.assertEqual(result["summary"]["num_gt_records"], 2)
            self.assertEqual(result["summary"]["status_counts"]["matched"], 2)
            self.assertTrue(result["jsonl_path"].exists())
            self.assertTrue(result["csv_path"].exists())
            self.assertTrue(result["summary_path"].exists())

            saved_records = load_jsonl_records(result["jsonl_path"])
            self.assertEqual(len(saved_records), 2)
            self.assertTrue(all(record["eligible_for_gt_matched"] for record in saved_records))
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
