from __future__ import annotations

import unittest
from pathlib import Path
import shutil
import json

import numpy as np

from disturb_config import get_config
from disturb_core_sobol.detector import DetectorDependencyError, DetectorWrapper, normalize_detection_result
from main_disturb_eval import create_detector_from_config, discover_image_paths, load_protocol_targets_from_manifest, run


class DisturbBootstrapTests(unittest.TestCase):
    def test_get_config_returns_detached_copy(self) -> None:
        config = get_config()
        config["batch_size"] = 99
        self.assertNotEqual(config["batch_size"], get_config()["batch_size"])

    def test_create_detector_returns_none_without_runtime_paths(self) -> None:
        detector = create_detector_from_config({"model_cfg": "", "checkpoint": ""})
        self.assertIsNone(detector)

    def test_detector_wrapper_normalizes_pred_instances(self) -> None:
        class DummyInstances:
            labels = np.asarray([1, 3])
            scores = np.asarray([0.8, 0.5])
            bboxes = np.asarray(
                [
                    [10.0, 12.0, 8.0, 6.0, 0.1],
                    [4.0, 5.0, 2.0, 3.0, -0.2],
                ]
            )

        raw_result = {"pred_instances": DummyInstances()}
        detections = normalize_detection_result(raw_result)

        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["label"], 1)
        self.assertAlmostEqual(detections[0]["score"], 0.8)
        self.assertEqual(detections[1]["obb"].shape, (5,))

    def test_detector_wrapper_supports_injected_runtime(self) -> None:
        def fake_inference(_model: object, image: object):
            if isinstance(image, list):
                return [
                    [
                        {"label": 0, "score": 0.9, "obb": np.asarray([1, 2, 3, 4, 0.0]), "extra": {}},
                    ]
                    for _ in image
                ]
            return [{"label": 1, "score": 0.7, "obb": np.asarray([5, 6, 7, 8, 0.1]), "extra": {}}]

        wrapper = DetectorWrapper(
            cfg_path="cfg.py",
            checkpoint="model.pth",
            model=object(),
            inference_fn=fake_inference,
        )

        single = wrapper.infer_one("image.png")
        batch = wrapper.infer_batch(["a.png", "b.png"])

        self.assertEqual(single[0]["label"], 1)
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0][0]["label"], 0)

    def test_detector_wrapper_prefers_batch_inference_fn_for_chunks(self) -> None:
        calls = {"single": 0, "batch": 0}

        def fake_inference(_model: object, image: object):
            calls["single"] += 1
            return [{"label": 1, "score": 0.7, "obb": np.asarray([5, 6, 7, 8, 0.1]), "extra": {}}]

        def fake_batch_inference(_model: object, images: list[object]):
            calls["batch"] += 1
            return [
                [{"label": 2, "score": 0.8, "obb": np.asarray([1, 2, 3, 4, 0.0]), "extra": {}}]
                for _ in images
            ]

        wrapper = DetectorWrapper(
            cfg_path="cfg.py",
            checkpoint="model.pth",
            model=object(),
            inference_fn=fake_inference,
            batch_inference_fn=fake_batch_inference,
        )

        batch = wrapper.infer_batch(["a.png", "b.png"])

        self.assertEqual(calls["batch"], 1)
        self.assertEqual(calls["single"], 0)
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0][0]["label"], 2)
        self.assertEqual(wrapper.get_stats()["true_batch_calls"], 1)
        self.assertEqual(wrapper.get_stats()["true_batch_items"], 2)

    def test_detector_wrapper_falls_back_when_batch_inference_fn_fails(self) -> None:
        calls = {"single": 0, "batch": 0}

        def fake_inference(_model: object, image: object):
            calls["single"] += 1
            if isinstance(image, list):
                return [
                    [{"label": 3, "score": 0.6, "obb": np.asarray([9, 8, 7, 6, 0.0]), "extra": {}}]
                    for _ in image
                ]
            return [{"label": 1, "score": 0.7, "obb": np.asarray([5, 6, 7, 8, 0.1]), "extra": {}}]

        def broken_batch_inference(_model: object, images: list[object]):
            calls["batch"] += 1
            raise RuntimeError("batch path unavailable")

        wrapper = DetectorWrapper(
            cfg_path="cfg.py",
            checkpoint="model.pth",
            model=object(),
            inference_fn=fake_inference,
            batch_inference_fn=broken_batch_inference,
        )

        batch = wrapper.infer_batch(["a.png", "b.png"])

        self.assertEqual(calls["batch"], 1)
        self.assertEqual(calls["single"], 1)
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0][0]["label"], 3)
        self.assertEqual(wrapper.get_stats()["true_batch_failures"], 1)
        self.assertEqual(wrapper.get_stats()["api_list_calls"], 1)

    def test_detector_wrapper_reports_missing_dependencies(self) -> None:
        with self.assertRaises(DetectorDependencyError):
            DetectorWrapper(cfg_path="cfg.py", checkpoint="model.pth")

    def test_discover_image_paths_and_run_summary(self) -> None:
        root = Path("tests") / "_tmp_disturb_bootstrap"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            image_dir = root / "images"
            out_dir = root / "outputs"
            image_dir.mkdir()
            (image_dir / "a.jpg").write_bytes(b"fake")
            (image_dir / "b.png").write_bytes(b"fake")
            (image_dir / "note.txt").write_text("ignore", encoding="utf-8")

            discovered = discover_image_paths(image_dir)
            self.assertEqual([path.name for path in discovered], ["a.jpg", "b.png"])

            summary = run(
                {
                    "image_dir": str(image_dir),
                    "out_dir": str(out_dir),
                    "model_cfg": "",
                    "checkpoint": "",
                }
            )

            self.assertEqual(summary["runtime"]["num_images"], 2)
            self.assertFalse(summary["runtime"]["detector_initialized"])
            self.assertIn("detector_stats", summary["runtime"])
            self.assertIn("timing", summary["runtime"])
            self.assertEqual(summary["runtime"]["protocol"], "prediction_driven")
            self.assertIn("config_snapshot", summary["runtime"])
            self.assertGreaterEqual(float(summary["runtime"]["timing"]["discover_images_seconds"]), 0.0)
            self.assertGreaterEqual(float(summary["runtime"]["timing"]["total_seconds"]), 0.0)
            self.assertTrue((out_dir / "run_summary.json").exists())
            self.assertTrue((out_dir / "a" / "image_result.json").exists())

            runtime_payload = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(runtime_payload["runtime"]["protocol"], "prediction_driven")
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_run_respects_limit_images(self) -> None:
        root = Path("tests") / "_tmp_disturb_limit_images"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            image_dir = root / "images"
            out_dir = root / "outputs"
            image_dir.mkdir()
            (image_dir / "a.jpg").write_bytes(b"fake")
            (image_dir / "b.png").write_bytes(b"fake")

            summary = run(
                {
                    "image_dir": str(image_dir),
                    "out_dir": str(out_dir),
                    "model_cfg": "",
                    "checkpoint": "",
                    "limit_images": 1,
                }
            )

            self.assertEqual(summary["runtime"]["num_images"], 1)
            self.assertTrue((out_dir / "a" / "image_result.json").exists())
            self.assertFalse((out_dir / "b").exists())
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)

    def test_load_protocol_targets_from_manifest_groups_gt_matched_records(self) -> None:
        root = Path("tests") / "_tmp_disturb_manifest_targets"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            manifest_path = root / "dota_gt_det_match.jsonl"
            image_path = (root / "img_a.png").resolve()
            image_path.write_bytes(b"fake")
            records = [
                {
                    "gt_id": "img_a::gt_000000",
                    "image_id": "img_a",
                    "image_path": str(image_path),
                    "det_index": 2,
                    "match_status": "matched",
                    "eligible_for_gt_matched": True,
                },
                {
                    "gt_id": "img_a::gt_000001",
                    "image_id": "img_a",
                    "image_path": str(image_path),
                    "det_index": 3,
                    "match_status": "ambiguous",
                    "eligible_for_gt_matched": False,
                },
            ]
            with manifest_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False))
                    handle.write("\n")

            grouped = load_protocol_targets_from_manifest(
                {
                    "protocol": "gt_matched",
                    "manifest_path": str(manifest_path),
                }
            )

            self.assertEqual(list(grouped.keys()), [str(image_path)])
            self.assertEqual(len(grouped[str(image_path)]), 1)
            self.assertEqual(grouped[str(image_path)][0]["det_index"], 2)
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)

    def test_load_protocol_targets_from_manifest_respects_limit_images(self) -> None:
        root = Path("tests") / "_tmp_disturb_manifest_limit"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            manifest_path = root / "dota_gt_det_match.jsonl"
            image_a = (root / "img_a.png").resolve()
            image_b = (root / "img_b.png").resolve()
            image_a.write_bytes(b"fake")
            image_b.write_bytes(b"fake")
            records = [
                {
                    "gt_id": "img_a::gt_000000",
                    "image_id": "img_a",
                    "image_path": str(image_a),
                    "det_index": 2,
                    "match_status": "matched",
                    "eligible_for_gt_matched": True,
                },
                {
                    "gt_id": "img_b::gt_000000",
                    "image_id": "img_b",
                    "image_path": str(image_b),
                    "det_index": 1,
                    "match_status": "matched",
                    "eligible_for_gt_matched": True,
                },
            ]
            with manifest_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False))
                    handle.write("\n")

            grouped = load_protocol_targets_from_manifest(
                {
                    "protocol": "gt_matched",
                    "manifest_path": str(manifest_path),
                    "limit_images": 1,
                }
            )

            self.assertEqual(len(grouped), 1)
            self.assertIn(str(image_a), grouped)
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)

    def test_run_with_manifest_and_zero_limit_does_not_fallback_to_image_dir(self) -> None:
        root = Path("tests") / "_tmp_disturb_manifest_no_fallback"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            image_dir = root / "images"
            out_dir = root / "outputs"
            image_dir.mkdir()
            (image_dir / "fallback.jpg").write_bytes(b"fake")

            manifest_path = root / "dota_gt_det_match.jsonl"
            image_path = (root / "img_a.png").resolve()
            image_path.write_bytes(b"fake")
            with manifest_path.open("w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "gt_id": "img_a::gt_000000",
                            "image_id": "img_a",
                            "image_path": str(image_path),
                            "det_index": 0,
                            "match_status": "matched",
                            "eligible_for_gt_matched": True,
                        },
                        ensure_ascii=False,
                    )
                )
                handle.write("\n")

            summary = run(
                {
                    "protocol": "gt_matched",
                    "manifest_path": str(manifest_path),
                    "limit_images": 0,
                    "image_dir": str(image_dir),
                    "out_dir": str(out_dir),
                    "model_cfg": "",
                    "checkpoint": "",
                }
            )

            self.assertEqual(summary["runtime"]["num_images"], 0)
            self.assertFalse((out_dir / "fallback").exists())
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
