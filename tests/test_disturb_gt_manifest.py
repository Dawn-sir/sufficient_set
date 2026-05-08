from __future__ import annotations

import json
import math
import shutil
import unittest
import uuid
from pathlib import Path

from disturb_gt.dota_manifest import build_dota_gt_manifest, lookup_dota_category_id, normalize_dota_category_name
from disturb_gt.geometry import canonicalize_qbox, polygon_area, qbox_to_obb


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class DisturbGTManifestTests(unittest.TestCase):
    def test_qbox_to_obb_preserves_center_and_area(self) -> None:
        qbox = [10.0, 10.0, 30.0, 10.0, 30.0, 20.0, 10.0, 20.0]

        obb = qbox_to_obb(qbox)

        self.assertAlmostEqual(obb[0], 20.0)
        self.assertAlmostEqual(obb[1], 15.0)
        self.assertAlmostEqual(obb[2], 20.0)
        self.assertAlmostEqual(obb[3], 10.0)
        self.assertAlmostEqual(obb[4], 0.0)
        self.assertAlmostEqual(obb[2] * obb[3], polygon_area(qbox))

    def test_canonicalize_qbox_handles_unordered_points(self) -> None:
        qbox = [30.0, 20.0, 10.0, 10.0, 10.0, 20.0, 30.0, 10.0]

        ordered = canonicalize_qbox(qbox)
        obb = qbox_to_obb(qbox)

        self.assertEqual(ordered.shape, (4, 2))
        self.assertAlmostEqual(obb[0], 20.0)
        self.assertAlmostEqual(obb[1], 15.0)
        self.assertAlmostEqual(obb[2] * obb[3], polygon_area(qbox))

    def test_category_normalization_matches_dota_v15_mapping(self) -> None:
        self.assertEqual(normalize_dota_category_name("large-vehicle"), "large_vehicle")
        self.assertEqual(lookup_dota_category_id("large_vehicle"), 5)
        self.assertEqual(lookup_dota_category_id("container-crane"), 15)

    def test_build_dota_gt_manifest_writes_jsonl_and_csv(self) -> None:
        root = Path("tests") / f"_tmp_disturb_gt_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        ann_dir = root / "labelTxt"
        img_dir = root / "images"
        output_dir = root / "manifest"
        ann_dir.mkdir(parents=True)
        img_dir.mkdir(parents=True)

        try:
            _write_text(
                ann_dir / "P0001.txt",
                "\n".join(
                    [
                        "imagesource:GoogleEarth",
                        "gsd:0.146343590398",
                        "10 10 30 10 30 20 10 20 large-vehicle 0",
                        "40 40 50 40 50 50 40 50 ship 1",
                    ]
                ),
            )
            (img_dir / "P0001.png").write_bytes(b"fake")

            result = build_dota_gt_manifest(ann_dir, img_dir, output_dir=output_dir)

            self.assertEqual(result["summary"]["num_records"], 2)
            self.assertEqual(result["summary"]["num_valid_records"], 2)
            self.assertEqual(result["summary"]["difficult_counts"]["0"], 1)
            self.assertEqual(result["summary"]["difficult_counts"]["1"], 1)
            self.assertTrue(result["jsonl_path"].exists())
            self.assertTrue(result["csv_path"].exists())
            self.assertTrue(result["summary_path"].exists())

            lines = result["jsonl_path"].read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            first_record = json.loads(lines[0])
            self.assertEqual(first_record["gt_id"], "P0001::gt_000000")
            self.assertEqual(first_record["image_id"], "P0001")
            self.assertEqual(first_record["category_name"], "large_vehicle")
            self.assertEqual(first_record["category_id"], 5)
            self.assertEqual(first_record["difficult"], 0)
            self.assertAlmostEqual(first_record["gt_obb"][0], 20.0)
            self.assertAlmostEqual(first_record["gt_obb"][1], 15.0)
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)

    def test_build_dota_gt_manifest_keeps_missing_image_records(self) -> None:
        root = Path("tests") / f"_tmp_disturb_gt_missing_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        ann_dir = root / "labelTxt"
        img_dir = root / "images"
        output_dir = root / "manifest"
        ann_dir.mkdir(parents=True)
        img_dir.mkdir(parents=True)

        try:
            _write_text(
                ann_dir / "P0002.txt",
                "0 0 10 0 10 10 0 10 plane 0",
            )

            result = build_dota_gt_manifest(ann_dir, img_dir, output_dir=output_dir)
            record = result["records"][0]

            self.assertEqual(result["summary"]["num_records"], 1)
            self.assertEqual(result["summary"]["num_missing_image_records"], 1)
            self.assertFalse(record["image_found"])
            self.assertEqual(record["image_path"], "")
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
