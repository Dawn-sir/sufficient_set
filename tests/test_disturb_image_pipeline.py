from __future__ import annotations

import shutil
import unittest
import uuid
import json
from pathlib import Path

import numpy as np

from disturb_core_sobol.pipeline import group_non_overlapping_instances, run_image_disturbance_pipeline
from disturb_core_sobol.vis import save_image


class _PipelineFakeDetector:
    def __init__(self) -> None:
        self.base_detections = [
            {"label": 1, "score": 1.0, "obb": np.asarray([16.0, 16.0, 10.0, 10.0, 0.0]), "extra": {}},
            {"label": 1, "score": 0.95, "obb": np.asarray([48.0, 48.0, 10.0, 10.0, 0.0]), "extra": {}},
        ]

    def infer_one(self, image: object) -> list[dict[str, object]]:
        return list(self.base_detections)

    def infer_batch(self, images: list[np.ndarray]) -> list[list[dict[str, object]]]:
        outputs: list[list[dict[str, object]]] = []
        for image in images:
            left_score = float(np.std(image[11:21, 11:21])) / 127.5
            right_score = float(np.std(image[43:53, 43:53])) / 127.5
            outputs.append(
                [
                    {"label": 1, "score": left_score, "obb": np.asarray([16.0, 16.0, 10.0, 10.0, 0.0]), "extra": {}},
                    {"label": 1, "score": right_score, "obb": np.asarray([48.0, 48.0, 10.0, 10.0, 0.0]), "extra": {}},
                ]
            )
        return outputs


class DisturbImagePipelineTests(unittest.TestCase):
    def test_group_non_overlapping_instances_keeps_separated_targets_together(self) -> None:
        instances = [
            {"score": 0.9, "obb": np.asarray([10.0, 10.0, 6.0, 6.0, 0.0]), "det_index": 0},
            {"score": 0.8, "obb": np.asarray([40.0, 40.0, 6.0, 6.0, 0.0]), "det_index": 1},
            {"score": 0.7, "obb": np.asarray([12.0, 10.0, 6.0, 6.0, 0.0]), "det_index": 2},
        ]

        groups = group_non_overlapping_instances(instances, expand_ratio=1.3)

        self.assertEqual(len(groups), 2)
        self.assertEqual(sum(len(group) for group in groups), 3)

    def test_run_image_disturbance_pipeline_saves_case_outputs(self) -> None:
        root = Path("tests") / f"_tmp_image_pipeline_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            tile = np.indices((10, 10)).sum(axis=0) % 2
            checker = (tile * 255).astype(np.uint8)
            image[11:21, 11:21] = checker[..., None]
            image[43:53, 43:53] = checker[..., None]
            image_path = root / "toy.png"
            save_image(image, image_path)

            summary = run_image_disturbance_pipeline(
                image_path=image_path,
                detector=_PipelineFakeDetector(),
                cfg={
                    "protocol": "gt_matched",
                    "instance_score_thr": 0.5,
                    "max_instances_per_image": 10,
                    "candidate_det_indices": [1],
                    "gt_metadata_by_det_index": {
                        1: {
                            "category_name": "vehicle_gt",
                            "gt_id": "toy::gt_000001",
                            "gt_obb": [48.0, 48.0, 10.0, 10.0, 0.0],
                            "gt_qbox": [43.0, 43.0, 53.0, 43.0, 53.0, 53.0, 43.0, 53.0],
                            "gt_det_riou": 0.92,
                            "match_status": "matched",
                            "eligible_for_gt_matched": True,
                        }
                    },
                    "region_grid": (2, 2),
                    "context_expand": 1.2,
                    "use_context_ring": False,
                    "perturb_type": "blur",
                    "max_blur_sigma": 3.0,
                    "screening_samples": 4,
                    "screening_drop_thr": 0.02,
                    "sobol_base_samples": [8, 16],
                    "stable_topk": 2,
                    "stable_overlap_thr": 1.0,
                    "calc_second_order": False,
                    "match_riou_thr": 0.1,
                    "batch_size": 4,
                },
                out_dir=root / "outputs",
            )

            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["protocol"], "gt_matched")
            self.assertIn("candidate_selection", summary)
            self.assertIn("screening", summary)
            self.assertIn("gt_matched_flow", summary)
            self.assertEqual(summary["num_screened_instances"], 1)
            self.assertEqual(len(summary["case_result_paths"]), 1)
            self.assertIn("timing", summary)
            self.assertGreaterEqual(float(summary["timing"]["sobol_seconds"]), 0.0)
            self.assertGreater(float(summary["timing"]["total_seconds"]), 0.0)
            self.assertEqual(summary["num_valid_cases"], 1)
            self.assertEqual(summary["gt_matched_flow"]["manifest_target_count"], 1)
            self.assertEqual(summary["gt_matched_flow"]["score_filtered_count"], 0)
            self.assertEqual(summary["gt_matched_flow"]["screened_out_count"], 0)
            self.assertEqual(summary["candidate_selection"]["selected_count"], 1)
            self.assertTrue(summary["screening"]["enabled"])
            self.assertTrue((root / "outputs" / "image_result.json").exists())
            self.assertTrue((root / "outputs" / "image_overview.png").exists())
            self.assertTrue((root / "outputs" / "case_00" / "sobol_result.json").exists())
            self.assertTrue((root / "outputs" / "case_00" / "vis_s1.png").exists())

            case_payload = json.loads((root / "outputs" / "case_00" / "sobol_result.json").read_text(encoding="utf-8"))
            self.assertEqual(case_payload["protocol"], "gt_matched")
            self.assertEqual(case_payload["case_local_id"], "case_00")
            self.assertIn("::case_00", case_payload["case_id"])
            self.assertIn("used_base_n", case_payload)
            self.assertIn("response_mean", case_payload)
            self.assertEqual(case_payload["gt_id"], "toy::gt_000001")
            self.assertEqual(case_payload["match_status"], "matched")
            self.assertEqual(case_payload["category_name"], "vehicle_gt")
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)

    def test_run_image_disturbance_pipeline_can_disable_screening(self) -> None:
        root = Path("tests") / f"_tmp_image_pipeline_no_screen_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            image[11:21, 11:21] = 255
            image_path = root / "toy.png"
            save_image(image, image_path)

            summary = run_image_disturbance_pipeline(
                image_path=image_path,
                detector=_PipelineFakeDetector(),
                cfg={
                    "protocol": "gt_matched",
                    "instance_score_thr": 0.5,
                    "max_instances_per_image": 10,
                    "candidate_det_indices": [0],
                    "gt_metadata_by_det_index": {
                        0: {
                            "category_name": "vehicle_gt",
                            "gt_id": "toy::gt_000000",
                            "gt_det_riou": 0.9,
                            "match_status": "matched",
                            "eligible_for_gt_matched": True,
                        }
                    },
                    "manifest_target_count": 1,
                    "region_grid": (2, 2),
                    "context_expand": 1.2,
                    "use_context_ring": False,
                    "enable_screening": False,
                    "perturb_type": "blur",
                    "max_blur_sigma": 3.0,
                    "screening_samples": 4,
                    "screening_drop_thr": 0.5,
                    "sobol_base_samples": [8],
                    "stable_topk": 2,
                    "stable_overlap_thr": 1.0,
                    "calc_second_order": False,
                    "match_riou_thr": 0.1,
                    "batch_size": 4,
                },
                out_dir=root / "outputs",
            )

            self.assertFalse(summary["screening"]["enabled"])
            self.assertEqual(summary["screening"]["kept_count"], 1)
            self.assertEqual(summary["gt_matched_flow"]["screening_enabled"], False)
            self.assertEqual(summary["gt_matched_flow"]["screened_out_count"], 0)
            self.assertEqual(summary["num_valid_cases"], 1)
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
