from __future__ import annotations

import unittest

import numpy as np

from disturb_core_sobol.sampler import get_shared_sobol_samples
from disturb_core_sobol.sobol import analyze_sobol, is_ranking_stable


class DisturbSobolTests(unittest.TestCase):
    def test_analyze_sobol_recovers_pure_main_effect(self) -> None:
        samples = get_shared_sobol_samples(2, 1024, calc_second_order=False)
        design = samples["design"]
        responses = design[:, 0]

        result = analyze_sobol(
            {
                "num_vars": 2,
                "base_n": 1024,
            },
            responses,
            calc_second_order=False,
        )

        self.assertGreater(float(result["S1"][0]), 0.95)
        self.assertGreater(float(result["ST"][0]), 0.95)
        self.assertLess(abs(float(result["S1"][1])), 0.05)
        self.assertLess(float(result["ST"][1]), 0.05)

    def test_analyze_sobol_returns_expected_shapes(self) -> None:
        samples = get_shared_sobol_samples(2, 1024, calc_second_order=True)
        design = samples["design"]
        x0 = design[:, 0]
        x1 = design[:, 1]
        responses = x0 * x1

        result = analyze_sobol(
            {
                "num_vars": 2,
                "base_n": 1024,
            },
            responses,
            calc_second_order=True,
        )

        self.assertEqual(result["S1"].shape, (2,))
        self.assertEqual(result["ST"].shape, (2,))
        self.assertEqual(result["S2"].shape, (2, 2))
        self.assertEqual(result["interaction_mass"].shape, (2,))
        self.assertTrue(np.all(np.isfinite(result["S1"])))
        self.assertTrue(np.all(np.isfinite(result["ST"])))
        self.assertGreater(float(result["S1"][0]), 0.25)
        self.assertGreater(float(result["S1"][1]), 0.25)
        self.assertGreater(float(result["ST"][0]), float(result["S1"][0]) + 0.05)
        self.assertGreater(float(result["ST"][1]), float(result["S1"][1]) + 0.05)
        self.assertGreater(float(result["S2"][0, 1]), 0.05)
        self.assertAlmostEqual(float(result["S2"][0, 1]), float(result["S2"][1, 0]), places=6)

    def test_is_ranking_stable_uses_topk_overlap(self) -> None:
        stable = is_ranking_stable(
            prev_st=np.asarray([0.8, 0.7, 0.2, 0.1]),
            curr_st=np.asarray([0.75, 0.69, 0.3, 0.05]),
            topk=2,
            overlap_thr=1.0,
        )
        unstable = is_ranking_stable(
            prev_st=np.asarray([0.8, 0.7, 0.2, 0.1]),
            curr_st=np.asarray([0.3, 0.2, 0.9, 0.8]),
            topk=2,
            overlap_thr=1.0,
        )

        self.assertTrue(stable)
        self.assertFalse(unstable)


if __name__ == "__main__":
    unittest.main()
