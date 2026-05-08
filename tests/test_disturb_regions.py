from __future__ import annotations

import unittest

import numpy as np

from disturb_core_sobol.pipeline import select_candidate_instances
from disturb_core_sobol.regions import build_obb_regions, draw_region_debug_overlay


class DisturbRegionTests(unittest.TestCase):
    def test_select_candidate_instances_filters_and_sorts(self) -> None:
        detections = [
            {"label": 2, "score": 0.2, "obb": np.asarray([1, 1, 2, 2, 0.0]), "extra": {}},
            {"label": 0, "score": 0.9, "obb": np.asarray([5, 5, 4, 4, 0.0]), "extra": {}},
            {"label": 1, "score": 0.7, "obb": np.asarray([9, 9, 3, 3, 0.0]), "extra": {}},
        ]

        instances = select_candidate_instances(
            detections,
            score_thr=0.5,
            max_instances=1,
            image_id="img-1",
            image_path="image.png",
        )

        self.assertEqual(len(instances), 1)
        self.assertEqual(instances[0]["category_id"], 0)
        self.assertEqual(instances[0]["det_index"], 1)
        self.assertEqual(instances[0]["image_id"], "img-1")

    def test_build_obb_regions_returns_non_overlapping_masks(self) -> None:
        regions = build_obb_regions(
            obb=np.asarray([16.0, 16.0, 12.0, 8.0, 30.0]),
            image_shape=(32, 32, 3),
            grid=(2, 2),
            context_expand=1.5,
            use_context_ring=True,
        )

        self.assertEqual(len(regions), 8)
        stacked = np.stack([region["mask"].astype(np.int32) for region in regions], axis=0)
        self.assertEqual(int(stacked.max()), 1)
        self.assertTrue(all(region["polygon"].shape == (4, 2) for region in regions))
        self.assertTrue(all(region["mask"].shape == (32, 32) for region in regions))
        self.assertTrue(all(bool(region["mask"].any()) for region in regions))

    def test_build_obb_regions_without_context_ring(self) -> None:
        regions = build_obb_regions(
            obb=np.asarray([10.0, 10.0, 8.0, 8.0, 0.0]),
            image_shape=(24, 24),
            grid=(2, 3),
            context_expand=1.0,
            use_context_ring=False,
        )

        self.assertEqual(len(regions), 6)
        self.assertEqual(regions[0]["region_name"], "grid_r0_c0")
        self.assertEqual(regions[-1]["region_name"], "grid_r1_c2")

    def test_draw_region_debug_overlay_returns_rgb_image(self) -> None:
        regions = build_obb_regions(
            obb=np.asarray([16.0, 16.0, 10.0, 6.0, 15.0]),
            image_shape=(32, 32, 3),
            grid=(2, 2),
            context_expand=1.2,
            use_context_ring=True,
        )
        image = np.zeros((32, 32, 3), dtype=np.uint8)

        overlay = draw_region_debug_overlay(image, np.asarray([16.0, 16.0, 10.0, 6.0, 15.0]), regions)

        self.assertEqual(overlay.shape, (32, 32, 3))
        self.assertEqual(overlay.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
