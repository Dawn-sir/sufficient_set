from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path

from disturb_reporting.final_report import generate_final_report
from disturb_reporting.io_utils import write_csv_rows, write_json


class DisturbFinalReportTests(unittest.TestCase):
    def _build_protocol_report_dir(
        self,
        root: Path,
        *,
        protocol: str,
        selected_case_count: int,
        stable_case_ratio: float,
        category_specs: list[dict[str, object]],
    ) -> Path:
        report_dir = root / protocol
        region_names = ["grid_r0_c0", "grid_r0_c1", "grid_r1_c0", "grid_r1_c1"]
        write_json(
            {
                "protocol": protocol,
                "selected_case_count": selected_case_count,
                "stable_case_ratio": stable_case_ratio,
                "num_categories": len(category_specs),
                "selected_schema_signature": "n=4::grid_r0_c0|grid_r0_c1|grid_r1_c0|grid_r1_c1",
                "selected_response_type": "score_drop",
                "selected_perturb_type": "blur",
                "region_names": region_names,
            },
            report_dir / "dataset_summary.json",
        )

        category_rows = []
        topk_rows = []
        for spec in category_specs:
            row = {
                "category_id": spec["category_id"],
                "category_name": spec["category_name"],
                "num_cases": spec["num_cases"],
                "stable_case_ratio": spec["stable_case_ratio"],
                "stable_case_ratio_ci_low": spec["stable_case_ratio_ci_low"],
                "stable_case_ratio_ci_high": spec["stable_case_ratio_ci_high"],
                "mean_response": spec["mean_response"],
                "top1_region": spec["top1_region"],
                "top1_region_bootstrap_consensus_rate": spec["top1_region_bootstrap_consensus_rate"],
                "top3_regions": [spec["top1_region"], "grid_r0_c1", "grid_r1_c1"],
            }
            for region_name, mean_st, ci_low, ci_high, mean_interaction in spec["regions"]:
                row[f"mean_st__{region_name}"] = mean_st
                row[f"mean_st_ci_low__{region_name}"] = ci_low
                row[f"mean_st_ci_high__{region_name}"] = ci_high
                row[f"mean_interaction__{region_name}"] = mean_interaction
                row[f"mean_interaction_ci_low__{region_name}"] = mean_interaction - 0.01
                row[f"mean_interaction_ci_high__{region_name}"] = mean_interaction + 0.01
            category_rows.append(row)

            for topk in (1, 3):
                for region_name, mean_st, ci_low, ci_high, mean_interaction in spec["regions"]:
                    del mean_st, ci_low, ci_high, mean_interaction
                    topk_rows.append(
                        {
                            "category_id": spec["category_id"],
                            "category_name": spec["category_name"],
                            "topk": topk,
                            "effective_topk": topk,
                            "region_name": region_name,
                            "frequency": 0.5 if region_name == spec["top1_region"] else 0.25,
                            "frequency_ci_low": 0.2,
                            "frequency_ci_high": 0.8,
                        }
                    )

        write_csv_rows(category_rows, report_dir / "category_summary_with_ci.csv")
        write_csv_rows(topk_rows, report_dir / "category_topk_region_frequency_with_ci.csv")
        write_json(
            {
                "protocol": protocol,
                "bootstrap_enabled": True,
                "bootstrap_repeats": 32,
                "categories": [
                    {
                        "category_id": spec["category_id"],
                        "category_name": spec["category_name"],
                        "stable_case_ratio": spec["stable_case_ratio"],
                        "top1_region": spec["top1_region"],
                    }
                    for spec in category_specs
                ],
            },
            report_dir / "stability_report.json",
        )
        return report_dir

    def test_generate_final_report_from_protocol_dirs(self) -> None:
        root = Path("tests") / f"_tmp_disturb_final_report_{uuid.uuid4().hex}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        try:
            prediction_dir = self._build_protocol_report_dir(
                root,
                protocol="prediction_driven",
                selected_case_count=12,
                stable_case_ratio=0.5,
                category_specs=[
                    {
                        "category_id": 5,
                        "category_name": "large_vehicle",
                        "num_cases": 12,
                        "stable_case_ratio": 0.5,
                        "stable_case_ratio_ci_low": 0.3,
                        "stable_case_ratio_ci_high": 0.7,
                        "mean_response": 0.12,
                        "top1_region": "grid_r0_c0",
                        "top1_region_bootstrap_consensus_rate": 0.9,
                        "regions": [
                            ("grid_r0_c0", 0.4, 0.3, 0.5, 0.02),
                            ("grid_r0_c1", 0.2, 0.1, 0.3, -0.03),
                            ("grid_r1_c0", 0.1, 0.05, 0.2, 0.01),
                            ("grid_r1_c1", 0.3, 0.2, 0.4, -0.01),
                        ],
                    }
                ],
            )
            gt_dir = self._build_protocol_report_dir(
                root,
                protocol="gt_matched",
                selected_case_count=10,
                stable_case_ratio=0.7,
                category_specs=[
                    {
                        "category_id": 5,
                        "category_name": "large_vehicle",
                        "num_cases": 10,
                        "stable_case_ratio": 0.7,
                        "stable_case_ratio_ci_low": 0.5,
                        "stable_case_ratio_ci_high": 0.9,
                        "mean_response": 0.18,
                        "top1_region": "grid_r1_c1",
                        "top1_region_bootstrap_consensus_rate": 0.95,
                        "regions": [
                            ("grid_r0_c0", 0.25, 0.15, 0.35, 0.01),
                            ("grid_r0_c1", 0.15, 0.05, 0.25, -0.04),
                            ("grid_r1_c0", 0.1, 0.02, 0.18, 0.02),
                            ("grid_r1_c1", 0.5, 0.4, 0.6, -0.02),
                        ],
                    }
                ],
            )

            summary = generate_final_report(
                [prediction_dir, gt_dir],
                output_dir=root / "final_report",
                include_plots=True,
            )

            output_dir = Path(summary["output_dir"])
            self.assertTrue((output_dir / "final_report_summary.md").exists())
            self.assertTrue((output_dir / "final_report_tables.csv").exists())
            self.assertTrue((output_dir / "final_protocol_summary.csv").exists())
            self.assertTrue((output_dir / "final_protocol_comparison.png").exists())
            self.assertTrue((output_dir / "final_prediction_driven_mean_st.png").exists())
            self.assertTrue((output_dir / "final_gt_matched_mean_interaction.pdf").exists())

            markdown = (output_dir / "final_report_summary.md").read_text(encoding="utf-8")
            self.assertIn("prediction_driven", markdown)
            self.assertIn("gt_matched", markdown)

            manifest = json.loads((output_dir / "final_report_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("protocol_comparison", manifest["plot_paths"])
        finally:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)
