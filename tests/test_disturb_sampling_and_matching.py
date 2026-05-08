from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import numpy as np

from disturb_core_sobol.matcher import match_instance
from disturb_core_sobol.perturb import TensorPerturber
from disturb_core_sobol.pipeline import quick_screen_instances
from disturb_core_sobol.regions import build_obb_regions
from disturb_core_sobol.response import build_response_value, build_score_drop, list_response_types
from disturb_core_sobol.sampler import get_shared_sobol_samples


class _FakeDetector:
    def infer_batch(self, images: list[np.ndarray]) -> list[list[dict[str, object]]]:
        outputs: list[list[dict[str, object]]] = []
        for image in images:
            preserved = float(np.mean(image[10:22, 10:22])) / 255.0
            outputs.append(
                [
                    {
                        "label": 1,
                        "score": preserved,
                        "obb": np.asarray([16.0, 16.0, 12.0, 12.0, 0.0]),
                        "extra": {},
                    }
                ]
            )
        return outputs


class DisturbSamplingAndMatchingTests(unittest.TestCase):
    def test_get_shared_sobol_samples_is_stable_and_cacheable(self) -> None:
        cache_root = Path("tests") / "_tmp_sobol_cache"
        if cache_root.exists():
            shutil.rmtree(cache_root)
        cache_root.mkdir(parents=True)

        try:
            first = get_shared_sobol_samples(3, 8, calc_second_order=True, cache_dir=cache_root)
            second = get_shared_sobol_samples(3, 8, calc_second_order=True, cache_dir=cache_root)

            self.assertEqual(first["design"].shape, (8 * (2 * 3 + 2), 3))
            self.assertTrue(np.array_equal(first["design"], second["design"]))
            self.assertTrue(any(cache_root.glob("*.npz")))
        finally:
            if cache_root.exists():
                shutil.rmtree(cache_root)

    def test_tensor_perturber_blends_blur_inside_regions(self) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[8:24, 8:24] = 255
        regions = build_obb_regions(
            obb=np.asarray([16.0, 16.0, 12.0, 12.0, 0.0]),
            image_shape=image.shape,
            grid=(2, 2),
            context_expand=1.2,
            use_context_ring=False,
        )
        perturber = TensorPerturber(max_sigma=3.0)
        perturber.prepare_case(image, regions)

        once = perturber.apply_to_existing(image, [1.0, 0.0, 0.0, 0.0])
        twice = perturber.apply_to_existing(once, [0.0, 1.0, 0.0, 0.0])

        self.assertEqual(once.shape, image.shape)
        self.assertEqual(once.dtype, image.dtype)
        self.assertFalse(np.array_equal(once, image))
        self.assertFalse(np.array_equal(twice, once))

    def test_tensor_perturber_group_keep_map_matches_sequential_application(self) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[6:26, 6:26] = 180
        first_regions = build_obb_regions(
            obb=np.asarray([12.0, 16.0, 10.0, 18.0, 0.0]),
            image_shape=image.shape,
            grid=(2, 2),
            context_expand=1.1,
            use_context_ring=False,
        )
        second_regions = build_obb_regions(
            obb=np.asarray([22.0, 16.0, 10.0, 18.0, 0.0]),
            image_shape=image.shape,
            grid=(2, 2),
            context_expand=1.1,
            use_context_ring=False,
        )

        first = TensorPerturber(max_sigma=2.5)
        second = TensorPerturber(max_sigma=2.5)
        first.prepare_case(image, first_regions)
        second.prepare_case(image, second_regions)

        strengths = [0.2, 0.7, 0.4, 0.1]
        sequential = second.apply_to_existing(first.apply_to_existing(image, strengths), strengths)
        fused = first.apply_keep_map(image, first.build_keep_map(strengths) * second.build_keep_map(strengths))

        self.assertLessEqual(int(np.abs(sequential.astype(int) - fused.astype(int)).max()), 1)

    def test_match_instance_and_score_drop(self) -> None:
        base_instance = {
            "image_id": "img0",
            "image_path": "image.png",
            "category_id": 2,
            "score": 0.9,
            "obb": np.asarray([10.0, 10.0, 6.0, 4.0, 15.0]),
            "det_index": 0,
        }
        det_result = [
            {"label": 2, "score": 0.6, "obb": np.asarray([10.1, 10.0, 6.0, 4.0, 15.0]), "extra": {}},
            {"label": 1, "score": 0.95, "obb": np.asarray([10.0, 10.0, 6.0, 4.0, 15.0]), "extra": {}},
        ]

        matched = match_instance(base_instance, det_result, riou_thr=0.1)

        self.assertIsNotNone(matched)
        self.assertAlmostEqual(build_score_drop(base_instance, matched), 0.3)
        self.assertAlmostEqual(build_response_value("score_drop", base_instance, matched), 0.3)
        self.assertGreater(float(matched["riou"]), 0.9)

    def test_response_registry_supports_reserved_types(self) -> None:
        base_instance = {
            "score": 0.9,
            "obb": np.asarray([10.0, 10.0, 6.0, 4.0, 0.1]),
        }
        matched = {
            "score": 0.7,
            "riou": 0.75,
            "obb": np.asarray([10.0, 10.0, 6.0, 4.0, 0.3]),
        }

        self.assertIn("score_drop", list_response_types())
        self.assertIn("riou_drop", list_response_types())
        self.assertIn("angle_error", list_response_types())
        self.assertIn("miss_flag", list_response_types())
        self.assertAlmostEqual(build_response_value("riou_drop", base_instance, matched), 0.25)
        self.assertGreater(build_response_value("angle_error", base_instance, matched), 0.0)
        self.assertEqual(build_response_value("miss_flag", base_instance, None), 1.0)

    def test_quick_screen_instances_keeps_sensitive_case(self) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[10:22, 10:22] = 255
        instance = {
            "image_id": "img0",
            "image_path": "image.png",
            "category_id": 1,
            "score": 1.0,
            "obb": np.asarray([16.0, 16.0, 12.0, 12.0, 0.0]),
            "det_index": 0,
        }
        cfg = {
            "region_grid": (2, 2),
            "context_expand": 1.2,
            "use_context_ring": False,
            "perturb_type": "blur",
            "max_blur_sigma": 3.0,
            "screening_samples": 4,
            "screening_drop_thr": 0.02,
            "match_riou_thr": 0.1,
        }

        kept, screening = quick_screen_instances(image, [instance], _FakeDetector(), cfg)

        self.assertEqual(len(kept), 1)
        self.assertTrue(screening["enabled"])
        self.assertGreater(kept[0]["screening_stats"]["max_score_drop"], 0.02)


if __name__ == "__main__":
    unittest.main()
