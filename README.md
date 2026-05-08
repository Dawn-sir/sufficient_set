# ModelEvaluation

本项目当前包含两条互相独立的目标检测解释算法链：

- `disturb`：基于局部扰动和 Sobol 敏感性分析，研究旋转目标检测模型对 OBB 目标局部区域的依赖。
- `sufficient`：基于充分区域搜索，研究维持目标检测通过所需的充分区域集合。

两条链路不要混用。`disturb` 的输出是扰动敏感性和 Sobol 指标，`sufficient` 的输出是充分区域、责任图和 through/fail 相关结果。

## Disturb 边界

`disturb` 相关文件：

- `disturb_core_sobol/`：核心算法实现，包括 detector 封装、OBB 分块、扰动、匹配、响应、Sobol 和可视化。
- `disturb_gt/`：DOTA GT manifest 构建和 GT-detector 匹配。
- `disturb_reporting/`：case manifest、数据集聚合、bootstrap、正式图表和最终报告。
- `disturb_config.py`：默认配置。
- `main_disturb_eval.py`：主入口，支持 `prediction_driven` 和 `gt_matched`。
- `run_disturb_eval_smoke.py`：prediction-driven 单图 smoke。
- `run_disturb_gt_matched_smoke.py`：gt_matched smoke 或子集运行。
- `run_disturb_dataset_report.py`：数据集级 disturb 报告。
- `run_disturb_final_report.py`：正式汇总报告。
- `run_build_dota_manifest.py`：DOTA GT manifest 构建。
- `run_match_dota_gt.py`：GT 与检测结果匹配。

详细说明见 [DISTURB_ALGORITHM_BOUNDARY.md](./DISTURB_ALGORITHM_BOUNDARY.md)。

推荐阅读顺序：

1. [DISTURB_ALGORITHM_BOUNDARY.md](./DISTURB_ALGORITHM_BOUNDARY.md)
2. `run_disturb_gt_matched_smoke.py`
3. `run_disturb_dataset_report.py`
4. `run_disturb_final_report.py`
5. `disturb_core_sobol/pipeline.py`

## Sufficient 边界

`sufficient` 相关文件：

- `sufficient_core_rex/`：充分区域算法主实现。
- `main_sufficient_eval.py`：充分区域算法根入口。
- `scripts/run_sufficient_single_image_demo.py`：充分区域单图 demo 脚本。
- `docs/充分性taskcards/`：充分性分支的任务卡和说明文档。

推荐阅读顺序：

1. `docs/充分性taskcards/01_适配方案文档.md`
2. `docs/充分性taskcards/03_接口契约.md`
3. `docs/充分性taskcards/04_目录结构.md`
4. `main_sufficient_eval.py`
5. `sufficient_core_rex/pipeline_core.py`

## 常用 disturb 命令

构建 DOTA GT manifest：

```powershell
python run_build_dota_manifest.py --ann-dir D:\code\datasets\DOTAv1.5_1024\val\labelTxt --img-dir D:\code\datasets\DOTAv1.5_1024\val\images --output-dir outputs\dota_gt_manifest_val
```

匹配 GT 与检测结果：

```powershell
python run_match_dota_gt.py --manifest outputs\dota_gt_manifest_val\dota_gt_manifest.jsonl --output-dir outputs\dota_gt_det_match_subset20 --limit-images 20 --batch-size 1
```

运行 20 张 gt_matched 子集：

```powershell
python run_disturb_gt_matched_smoke.py --manifest outputs\dota_gt_det_match_subset20\dota_gt_det_match.jsonl --limit-images 20 --out-dir outputs\disturb_eval_gt_matched_subset20_v2 --batch-size 2 --instance-score-thr 0.5 --max-instances 50 --grid-rows 2 --grid-cols 2 --context-expand 1.2 --screening-samples 4 --screening-drop-thr 0.02 --base-samples 8 16
```

生成数据集级报告：

```powershell
python run_disturb_dataset_report.py --input outputs\disturb_eval_gt_matched_subset20_v2 --protocol gt_matched --bootstrap 1000 --bootstrap-seed 7
```

生成最终报告：

```powershell
python run_disturb_final_report.py --report-dir outputs\disturb_eval_gt_matched_subset20_v2\dataset_report\gt_matched --output-dir outputs\disturb_final_report_gt_matched_subset20_v2
```

## 维护规则

- 修改 `disturb` 时，不要改动 `sufficient_core_rex/`，除非任务明确要求。
- 修改 `sufficient` 时，不要改动 `disturb_core_sobol/`、`disturb_gt/`、`disturb_reporting/`，除非任务明确要求。
- 根目录 `run_dataset_report.py` 只是兼容入口，新的 disturb 报告应优先使用 `run_disturb_dataset_report.py`。
- `outputs/` 是运行产物目录，不作为算法源码边界依据。
