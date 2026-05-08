from __future__ import annotations

import importlib.util
import json
import shutil
import unittest
import uuid
from pathlib import Path

from disturb_reporting import aggregate_manifest, build_case_manifest, generate_dataset_report


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class DisturbReportingTests(unittest.TestCase):
    def _build_fake_output_root(self, root: Path) -> None:
        run_summary = {
            "runtime": {
                "protocol": "prediction_driven",
                "config_snapshot": {
                    "protocol": "prediction_driven",
                    "dataset_name": "DOTA_v1.5",
                    "response_type": "score_drop",
                    "perturb_type": "blur",
                    "region_grid": [2, 2],
                    "use_context_ring": False,
                    "calc_second_order": False,
                },
                "timing": {
                    "total_seconds": 120.0,
                },
            }
        }
        _write_json(root / "run_summary.json", run_summary)

        region_names = ["grid_r0_c0", "grid_r0_c1", "grid_r1_c0", "grid_r1_c1"]

        for image_name, category_id, st_values in (
            ("P0003__1024__0___0", 5, [0.60, 0.20, 0.10, 0.10]),
            ("P0004__1024__0___0", 6, [0.15, 0.65, 0.10, 0.10]),
        ):
            image_dir = root / image_name
            image_result = {
                "image_id": image_name,
                "image_path": rf"D:\code\datasets\DOTAv1.5_1024\val\images\{image_name}.png",
                "protocol": "prediction_driven",
                "timing": {
                    "total_seconds": 15.0,
                },
            }
            _write_json(image_dir / "image_result.json", image_result)
            case_payload = {
                "case_id": "case_00",
                "group_id": 0,
                "instance": {
                    "image_id": image_name,
                    "image_path": image_result["image_path"],
                    "category_id": category_id,
                    "score": 0.88,
                    "obb": [128.0, 256.0, 40.0, 20.0, 0.25],
                    "det_index": 0,
                },
                "region_count": 4,
                "region_names": region_names,
                "sample_history": [
                    {"base_n": 32, "stable": False},
                    {"base_n": 64, "stable": True},
                ],
                "response_stats": {
                    "min": 0.05,
                    "max": 0.15,
                    "mean": 0.08,
                    "std": 0.01,
                },
                "stopped_early": False,
                "final_base_samples": 64,
                "S1": [0.50, 0.20, 0.15, 0.15],
                "ST": st_values,
                "S2": None,
                "interaction_mass": [0.10, 0.05, 0.00, 0.00],
            }
            _write_json(image_dir / "case_00" / "sobol_result.json", case_payload)

        invalid_image_dir = root / "P0005__1024__0___0"
        invalid_image_result = {
            "image_id": "P0005__1024__0___0",
            "image_path": r"D:\code\datasets\DOTAv1.5_1024\val\images\P0005__1024__0___0.png",
            "protocol": "prediction_driven",
            "timing": {
                "total_seconds": 20.0,
            },
        }
        _write_json(invalid_image_dir / "image_result.json", invalid_image_result)
        invalid_case = {
            "case_id": "case_00",
            "group_id": 0,
            "instance": {
                "image_id": "P0005__1024__0___0",
                "image_path": invalid_image_result["image_path"],
                "category_id": 5,
                "score": 0.75,
                "obb": [64.0, 64.0, 18.0, 10.0, -0.1],
                "det_index": 2,
            },
            "region_count": 4,
            "region_names": region_names,
            "sample_history": [{"base_n": 32, "stable": False}],
            "response_stats": {"min": 0.01, "max": 0.09, "mean": 0.04, "std": 0.02},
            "stopped_early": False,
            "final_base_samples": 32,
            "S1": [0.20, 0.30, 0.25, 0.25],
            "ST": [0.25, 0.35, 0.20, 0.20],
            "S2": None,
        }
        _write_json(invalid_image_dir / "case_00" / "sobol_result.json", invalid_case)

    def test_build_case_manifest_normalizes_current_output_layout(self) -> None:
        root = Path("tests") / f"_tmp_disturb_reporting_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            self._build_fake_output_root(root)
            result = build_case_manifest(root, output_dir=root / "report", protocol="prediction_driven")

            self.assertEqual(len(result["records"]), 3)
            self.assertTrue(result["jsonl_path"].exists())
            self.assertTrue(result["csv_path"].exists())

            first_valid = next(record for record in result["records"] if record["image_id"] == "P0003__1024__0___0")
            invalid_record = next(record for record in result["records"] if record["image_id"] == "P0005__1024__0___0")

            self.assertEqual(first_valid["case_id"], "P0003__1024__0___0::case_00")
            self.assertEqual(first_valid["case_local_id"], "case_00")
            self.assertEqual(first_valid["case_status"], "valid")
            self.assertEqual(first_valid["schema_status"], "selected")
            self.assertEqual(first_valid["category_name"], "large_vehicle")
            self.assertEqual(first_valid["used_base_n"], 64)
            self.assertAlmostEqual(first_valid["response_mean"], 0.08)
            self.assertTrue(first_valid["angle_bin"])

            self.assertEqual(invalid_record["case_status"], "invalid")
            self.assertIn("missing_interaction_mass", invalid_record["invalid_reason"])
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)

    def test_aggregate_manifest_and_generate_report(self) -> None:
        root = Path("tests") / f"_tmp_disturb_reporting_report_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            self._build_fake_output_root(root)
            manifest_result = build_case_manifest(root, output_dir=root / "report", protocol="prediction_driven")
            aggregate_result = aggregate_manifest(manifest_result["records"])

            self.assertEqual(aggregate_result["dataset_summary"]["selected_case_count"], 2)
            self.assertEqual(aggregate_result["dataset_summary"]["invalid_case_count"], 1)
            self.assertEqual(aggregate_result["dataset_summary"]["num_categories"], 2)
            self.assertEqual(len(aggregate_result["category_rows"]), 2)
            self.assertEqual({row["topk"] for row in aggregate_result["topk_frequency_records"]}, {1, 3, 5})
            self.assertFalse(aggregate_result["bootstrap"]["enabled"])

            include_plots = importlib.util.find_spec("matplotlib") is not None
            report_summary = generate_dataset_report(
                root,
                output_dir=root / "report_full",
                protocol="prediction_driven",
                include_plots=include_plots,
            )

            output_dir = Path(report_summary["output_dir"])
            self.assertTrue((output_dir / "dataset_summary.json").exists())
            self.assertTrue((output_dir / "dataset_summary.csv").exists())
            self.assertTrue((output_dir / "category_summary.csv").exists())
            self.assertTrue((output_dir / "filtered_cases.csv").exists())
            self.assertTrue((output_dir / "selected_case_manifest.jsonl").exists())
            if include_plots:
                self.assertTrue((output_dir / "category_mean_st.png").exists())
                self.assertTrue((output_dir / "category_mean_interaction.png").exists())
                self.assertTrue((output_dir / "category_topk_region_frequency.png").exists())
                self.assertTrue((output_dir / "category_overview.png").exists())

            bootstrap_report = generate_dataset_report(
                root,
                output_dir=root / "report_bootstrap",
                protocol="prediction_driven",
                include_plots=False,
                bootstrap_repeats=16,
                bootstrap_seed=7,
            )
            bootstrap_output_dir = Path(bootstrap_report["output_dir"])
            self.assertTrue((bootstrap_output_dir / "category_summary_with_ci.csv").exists())
            self.assertTrue((bootstrap_output_dir / "stability_report.json").exists())
            self.assertTrue((bootstrap_output_dir / "category_topk_region_frequency_with_ci.csv").exists())

            stability_report = json.loads((bootstrap_output_dir / "stability_report.json").read_text(encoding="utf-8"))
            self.assertTrue(stability_report["bootstrap_enabled"])
            self.assertEqual(stability_report["bootstrap_repeats"], 16)
            self.assertIn("dataset", stability_report)
            self.assertEqual(len(stability_report["categories"]), 2)

            category_summary_with_ci = (bootstrap_output_dir / "category_summary_with_ci.csv").read_text(encoding="utf-8")
            self.assertIn("stable_case_ratio_ci_low", category_summary_with_ci)
            self.assertIn("mean_st_ci_low__grid_r0_c0", category_summary_with_ci)
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
