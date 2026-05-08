# Disturb 算法端到端说明书

本文档只描述 `disturb` 算法链路。项目中另有 `sufficient` 算法链路，二者目标、代码目录、输出含义都不同，不能混用。项目总边界见根目录 [README.md](./README.md)。

## 1. 算法目标

`disturb` 用于分析旋转目标检测模型在某个 OBB 目标上的局部区域敏感性。它做的事情是：

1. 对原图运行检测器，得到旋转框检测结果。
2. 选择一个或多个待解释目标。
3. 按目标自身 OBB 坐标系进行局部分块。
4. 对不同分块施加扰动，当前主要是 `blur`。
5. 对扰动图重新运行检测器。
6. 将扰动后的检测结果与原目标匹配。
7. 用响应值度量目标检测结果被扰动削弱的程度。
8. 用 Sobol 敏感性分析计算每个局部分块的重要性。
9. 在图像级和数据集级生成 JSON、CSV、PNG、PDF 报告。

它回答的问题是：

- 模型检测某类目标时，目标局部哪些区域更关键。
- 某个类别在一个数据子集上是否存在稳定的敏感区域模式。
- 指定检测器在 `score_drop` 响应下，对某类目标的抗扰动薄弱区域在哪里。

它不直接回答的问题是：

- 充分区域最小集合问题。这个属于 `sufficient` 算法链。
- 未被检测器检测到的 GT 目标为什么漏检。
- 不经过检测匹配的纯 GT 因果解释。

## 2. 两种运行协议

### 2.1 prediction_driven

`prediction_driven` 以检测器原始预测为分析对象。

流程是：

1. 输入图像。
2. 原图检测。
3. 按检测分数、类别、数量限制选择预测目标。
4. 对这些预测目标执行扰动和 Sobol 分析。

适合回答：

- 模型已经检测出来的目标，依赖哪些局部区域。
- 单图或少量图像的快速验证。

局限是：

- 分析对象来自模型预测，不直接等同于数据集 GT。
- 无法覆盖未检测出的真实目标。

### 2.2 gt_matched

`gt_matched` 以 DOTA GT 与检测器预测的匹配结果为分析对象。

流程是：

1. 解析 DOTA `labelTxt`。
2. 为每个 GT 目标生成 manifest 记录。
3. 对原图运行检测器。
4. 在同类别内用 rotated IoU 将 GT 与预测框匹配。
5. 只对匹配成功且满足筛选条件的目标执行 `disturb` 主链。

适合回答：

- 数据集标注目标中，模型成功检测到的那些目标，其局部敏感区域是什么。
- 类别级、子集级、验证集级的聚合统计。

局限是：

- GT 未匹配成功的目标不会进入 Sobol 分析。
- `gt_matched` 仍然依赖检测器预测框作为扰动后匹配锚点。

## 3. 代码边界

`disturb` 主链依赖以下文件和目录：

- `disturb_core_sobol/`：检测封装、OBB 几何、分块、扰动、匹配、响应、Sobol、可视化、单图 pipeline。
- `disturb_gt/`：DOTA GT manifest 构建、GT 几何转换、GT 与 detector 预测匹配。
- `disturb_reporting/`：case manifest、数据集聚合、bootstrap 稳定性统计、正式图表和最终报告。
- `disturb_config.py`：默认 full 配置。
- `main_disturb_eval.py`：目录级或 manifest 驱动的主入口。
- `run_disturb_eval_smoke.py`：prediction-driven 单图 smoke 入口。
- `run_disturb_gt_matched_smoke.py`：gt_matched smoke 或子集入口。
- `run_disturb_dataset_report.py`：数据集级聚合报告入口。
- `run_disturb_final_report.py`：正式汇总报告入口。
- `run_build_dota_manifest.py`：DOTA GT manifest 构建入口。
- `run_match_dota_gt.py`：DOTA GT 与检测结果匹配入口。

不要把这些文件与 `sufficient_core_rex/`、`main_sufficient_eval.py` 混为同一套算法。

## 4. 输入准备

### 4.1 环境假设

当前本地环境约定如下：

- conda 环境名：`openmmlab`
- mmrotate 源码开发目录：`D:\code\mmrotate-1.x`
- 配置文件：`D:\code\mmrotate-1.x\configs\rotated_rtmdet\rotated_rtmdet_s-3x-dota.py`
- 权重文件：`D:\code\checkpoints\mmrotate\rtmdet\rotated_rtmdet_s-3x-dota-11f6ccf5.pth`
- DOTA val 根目录：`D:\code\datasets\DOTAv1.5_1024\val`
- 图像目录：`D:\code\datasets\DOTAv1.5_1024\val\images`
- 标注目录：`D:\code\datasets\DOTAv1.5_1024\val\labelTxt`

用户已经手动进入 `openmmlab` 环境时，下面命令均直接使用 `python xxx.py`，不需要 `conda run`。

### 4.2 单图 prediction-driven smoke

```powershell
python run_disturb_eval_smoke.py --image D:\code\datasets\DOTAv1.5_1024\val\images\P0003__1024__0___0.png --out-dir outputs\disturb_eval_smoke
```
python run_disturb_eval_smoke.py --image ../dataset/val/images/1_6.jpg --out-dir outputs/disturb_eval_smoke --device cuda:3

这个命令用于确认真实 detector、真实图像、真实扰动、真实 Sobol 链路可以跑通。

### 4.3 构建 DOTA GT manifest

```powershell
python run_build_dota_manifest.py --ann-dir D:\code\datasets\DOTAv1.5_1024\val\labelTxt --img-dir D:\code\datasets\DOTAv1.5_1024\val\images --output-dir outputs\dota_gt_manifest_val
```
python run_build_dota_manifest.py --ann-dir ../dataset/val/labelTxt --img-dir ../dataset/val/images --output-dir outputs/dota_gt_manifest_val
主要输出：

- `outputs\dota_gt_manifest_val\dota_gt_manifest.jsonl`
- `outputs\dota_gt_manifest_val\dota_gt_manifest.csv`
- `outputs\dota_gt_manifest_val\dota_gt_manifest_summary.json`

### 4.4 GT 与 detector 结果匹配

```powershell
python run_match_dota_gt.py --manifest outputs\dota_gt_manifest_val\dota_gt_manifest.jsonl --output-dir outputs\dota_gt_det_match_subset20 --limit-images 20 --batch-size 1
```
python run_match_dota_gt.py --manifest outputs/dota_gt_manifest_val/dota_gt_manifest.jsonl --output-dir outputs/dota_gt_det_match_subset20 --limit-images 20 --batch-size 1 --device cuda:3
主要输出：

- `outputs\dota_gt_det_match_subset20\dota_gt_det_match.jsonl`
- `outputs\dota_gt_det_match_subset20\dota_gt_det_match.csv`
- `outputs\dota_gt_det_match_subset20\dota_gt_det_match_summary.json`

匹配记录包含：

- `gt_id`
- `image_id`
- `image_path`
- `category_id`
- `category_name`
- `gt_qbox`
- `gt_obb`
- `det_index`
- `det_obb`
- `det_score`
- `gt_det_riou`
- `match_status`
- `eligible_for_gt_matched`

## 5. 执行 disturb 分析

### 5.1 20 张子集 gt_matched 推荐命令

```powershell
python run_disturb_gt_matched_smoke.py --manifest outputs\dota_gt_det_match_subset20\dota_gt_det_match.jsonl --limit-images 20 --out-dir outputs\disturb_eval_gt_matched_subset20_v2 --batch-size 2 --instance-score-thr 0.5 --max-instances 50 --grid-rows 2 --grid-cols 2 --context-expand 1.2 --screening-samples 4 --screening-drop-thr 0.02 --base-samples 8 16
```
python run_disturb_gt_matched_smoke.py --manifest outputs/dota_gt_det_match_subset20/dota_gt_det_match.jsonl --limit-images 20 --out-dir outputs/disturb_eval_gt_matched_subset20_v2 --batch-size 2 --instance-score-thr 0.5 --max-instances 50 --grid-rows 2 --grid-cols 2 --context-expand 1.2 --screening-samples 4 --screening-drop-thr 0.02 --base-samples 8 16
这条命令虽然名字里有 `smoke`，但可以通过参数跑子集级实验。上面参数的含义是：

- `--limit-images 20`：只跑 manifest 中前 20 张图。
- `--batch-size 2`：扰动图推理批大小。当前 mmrotate 环境是否真正走批处理取决于源码实现，代码会有 fallback。
- `--instance-score-thr 0.5`：GT 匹配到的预测框分数低于 0.5 时不进入候选。
- `--max-instances 50`：每张图最多分析 50 个候选目标。
- `--grid-rows 2 --grid-cols 2`：每个 OBB 目标分成 4 个局部区域。
- `--context-expand 1.2`：目标局部区域按 OBB 外扩 1.2 倍。
- `--screening-samples 4`：每个候选目标先做 4 个 quick screening 扰动。
- `--screening-drop-thr 0.02`：screening 中最大分数下降低于该阈值的目标会被过滤。
- `--base-samples 8 16`：自适应 Sobol 先跑 base N=8，再跑 N=16。
- 默认不启用 `--second-order`：不计算严格二阶 Sobol S2，速度更快。

### 5.2 近似覆盖所有 matched GT

如果希望尽量减少候选过滤，可使用：

```powershell
python run_disturb_gt_matched_smoke.py --manifest outputs\dota_gt_det_match_subset20\dota_gt_det_match.jsonl --limit-images 20 --out-dir outputs\disturb_eval_gt_matched_subset20_allmatched --batch-size 2 --instance-score-thr 0.0 --max-instances 100 --grid-rows 2 --grid-cols 2 --context-expand 1.2 --disable-screening --base-samples 8 16
```

这会显著增加耗时。它适合确认覆盖率，不适合低显存机器上直接跑大规模验证集。

### 5.3 开启二阶 Sobol

如果要分析严格的局部区域扰动关联性，需要加 `--second-order`：

```powershell
python run_disturb_gt_matched_smoke.py --manifest outputs\dota_gt_det_match_subset20\dota_gt_det_match.jsonl --limit-images 20 --out-dir outputs\disturb_eval_gt_matched_subset20_s2 --batch-size 2 --instance-score-thr 0.5 --max-instances 50 --grid-rows 2 --grid-cols 2 --context-expand 1.2 --screening-samples 4 --screening-drop-thr 0.02 --base-samples 8 16 --second-order
```

二阶设计的样本数公式是 `N * (2K + 2)`，不开二阶时是 `N * (K + 2)`。当 `K=4` 时，二阶约为非二阶的 `10 / 6 = 1.67` 倍扰动样本量。

## 6. 数据集级报告

### 6.1 聚合报告和 bootstrap

```powershell
python run_disturb_dataset_report.py --input outputs\disturb_eval_gt_matched_subset20_v2 --protocol gt_matched --bootstrap 1000 --bootstrap-seed 7
```

主要输出目录：

```text
outputs\disturb_eval_gt_matched_subset20_v2\dataset_report\gt_matched
```

主要输出文件：

- `gt_matched_case_manifest.jsonl`：所有 case 的结构化清单。
- `gt_matched_case_manifest.csv`：CSV 版 case 清单。
- `gt_matched_case_manifest_summary.json`：case 扫描和 schema 汇总。
- `dataset_summary.json`：数据集级总览。
- `dataset_summary.csv`：CSV 版数据集总览。
- `category_summary.csv`：类别级区域敏感性汇总。
- `category_summary_with_ci.csv`：带 bootstrap CI 的类别级汇总。
- `category_topk_region_frequency.csv`：每类 top-k 区域频率。
- `category_topk_region_frequency_with_ci.csv`：带 CI 的 top-k 区域频率。
- `stability_report.json`：bootstrap 稳定性报告。
- `category_mean_st.png`：类别级平均 ST 图。
- `category_mean_interaction.png`：类别级 interaction mass 图。
- `category_topk_region_frequency.png`：类别级 top-k 区域频率图。
- `category_overview.png`：类别级概览图。

### 6.2 最终报告

```powershell
python run_disturb_final_report.py --report-dir outputs\disturb_eval_gt_matched_subset20_v2\dataset_report\gt_matched --output-dir outputs\disturb_final_report_gt_matched_subset20_v2
```

主要输出：

- `final_report_summary.md`
- `final_report_tables.csv`
- `final_protocol_summary.csv`
- `final_report_manifest.json`
- `final_gt_matched_mean_st.png`
- `final_gt_matched_mean_st.pdf`
- `final_gt_matched_mean_interaction.png`
- `final_gt_matched_mean_interaction.pdf`
- `final_gt_matched_topk_frequency.png`
- `final_gt_matched_topk_frequency.pdf`

## 7. 单图输出解释

每张图会生成一个以 `image_id` 命名的目录，例如：

```text
outputs\disturb_eval_gt_matched_subset20_v2\P0003__1024__0___0
```

图像级主要文件：

- `image_result.json`：该图的运行状态、候选数量、screening 数量、有效 case 数、耗时、gt_matched flow。
- `image_overview.png`：整图概览，可用于确认检测目标、case 位置和整体布局。

每个目标 case 会生成一个目录：

```text
case_00
case_01
...
```

case 级主要文件：

- `sobol_result.json`：该目标的结构化 Sobol 结果。
- `vis_layout.png`：OBB 局部分块布局。
- `vis_s1.png`：一阶敏感性热力图。
- `vis_st.png`：总效应敏感性热力图。
- `vis_interaction_mass.png`：`ST - S1` 残差趋势热力图。
- `vis_s2.png`：仅在开启二阶 Sobol 时生成的二阶矩阵热力图。

## 8. 核心指标解释

### 8.1 score_drop

当前正式响应值是 `score_drop`：

```text
score_drop = 原目标检测分数 - 扰动后匹配目标检测分数
```

如果扰动后没有匹配到目标，响应会表现为更大的检测退化。`score_drop` 越大，说明扰动对该目标检测越不利。

### 8.2 S1

`S1` 是一阶 Sobol 指数，描述单个区域独立变化时对响应方差的贡献。

直观解释：

- `S1` 高：该区域单独扰动就能解释较多检测分数下降变化。
- `S1` 低：该区域单独扰动贡献小。

### 8.3 ST

`ST` 是总效应 Sobol 指数，包含该区域自身贡献以及它与其他区域共同作用的贡献。

类别级分析通常优先看 `ST`，因为它更适合回答“扰动这个区域整体有多重要”。

### 8.4 interaction_mass

当前 `interaction_mass = ST - S1`。

不开 `--second-order` 时，它只能作为交互残差趋势，不能严格解释为两个指定区域之间的二阶交互。

如果要分析“区域 A 与区域 B 的扰动关联性”，需要开启 `--second-order` 并查看 `S2`。

### 8.5 stable_case_ratio

`stable_case_ratio` 是自适应 Sobol 采样过程中，case 的 top-k ST 排名在相邻 base sample 阶段保持稳定的比例。

它反映的是单 case 排名稳定性，不是检测准确率。

### 8.6 top1 frequency

`top1 frequency` 表示某个区域在单个 case 中成为 top1 敏感区域的比例。

例如：

```text
large_vehicle, grid_r0_c0, top1 frequency = 0.576
```

表示 `large_vehicle` 的 case 中，有约 57.6% 的目标把 `grid_r0_c0` 排为最敏感区域。

### 8.7 top1 bootstrap consensus

`top1 bootstrap consensus` 表示类别级 top1 区域结论在 bootstrap 重采样下是否稳定。

计算方式：

1. 对某一类的 case 做有放回重采样。
2. 每次重采样后重新计算每个区域的平均 `ST`。
3. 选出这次重采样的 top1 区域。
4. 重复多次后，统计 top1 仍等于原始 top1 的比例。

因此：

```text
top1 bootstrap consensus = 1.0
```

表示重采样后类别级 top1 区域始终没有变。

它不等于每个目标的 top1 都是这个区域。`top1 frequency` 看单个目标比例，`top1 bootstrap consensus` 看类别级结论稳定性。

## 9. 20 张子集结果解读示例

当前已经跑过的 20 张 gt_matched 子集结果可以作为子集级 pilot 结论。

规模：

- 图像数：20
- 有效 case：375
- 无效 case：0
- 类别数：4
- schema：`2x2 = grid_r0_c0 | grid_r0_c1 | grid_r1_c0 | grid_r1_c1`
- response：`score_drop`
- perturb：`blur`
- calc_second_order：`False`

类别分布：

- `large_vehicle`：276 个 case，结论相对可信。
- `small_vehicle`：80 个 case，结论可作为子集级趋势。
- `harbor`：18 个 case，只能作为初步趋势。
- `ship`：1 个 case，不能形成类别级结论。

主要结论：

- `large_vehicle` 的类别级最敏感区域稳定指向 `grid_r0_c0`。
- `small_vehicle` 的类别级最敏感区域也指向 `grid_r0_c0`，但单 case top1 更分散。
- 当前子集里 `small_vehicle` 的平均 `score_drop` 高于 `large_vehicle`，说明小车检测分数对局部 blur 扰动更脆弱。
- 因为未开启二阶 Sobol，当前不能严肃得出“两个局部区域之间的扰动关联性”结论。

这个结果可以支持：

- 子集级类别敏感区域趋势分析。
- 指定模型在 DOTA 子集上对 small_vehicle、large_vehicle 的局部抗扰动薄弱区域初步判断。

这个结果还不能支持：

- 全验证集最终统计结论。
- `ship` 类别结论。
- 严格的二阶区域交互结论。

## 10. 性能边界

`disturb` 慢的原因是它不是普通检测推理，而是大量扰动图的重复检测。

不开二阶时，Saltelli 设计样本数为：

```text
N * (K + 2)
```

开二阶时，样本数为：

```text
N * (2K + 2)
```

其中：

- `K` 是区域数量。
- `N` 是 base sample 数。

对于 2x2 分块：

- `K = 4`
- `base_samples = 8 16`
- 非二阶总样本约为 `(8 + 16) * (4 + 2) = 144` 张扰动图每个非重叠目标组。

20 张子集跑约 1 小时的原因：

- 前 10 张图有大量 vehicle 目标，每张候选接近 50。
- 总候选约 500，screening 后有效 case 为 375。
- 每个 case 都需要扰动、重新检测、匹配、保存 JSON 和可视化。
- 可视化保存本身也占几十分钟中的一部分。

主要耗时参数：

- `--limit-images`
- `--max-instances`
- `--grid-rows`
- `--grid-cols`
- `--use-context-ring`
- `--base-samples`
- `--second-order`
- `--disable-screening`
- `--batch-size`

低显存本地建议：

1. 先跑 `--limit-images 1`。
2. 再跑 `--limit-images 5`。
3. 最后跑 `--limit-images 20`。
4. 全验证集建议在更高显存机器或服务器上跑。

## 11. 数据集级结论的前提

可以做数据集级分析的前提：

- 所有 case 使用相同 region schema。
- 使用相同 response type。
- 使用相同 perturb type。
- 使用相同是否二阶配置。
- 类别 case 数足够。
- bootstrap CI 足够窄。

当前报告会用 `selected_cohort_signature` 和 `selected_schema_signature` 标记可聚合 cohort。如果 schema 不一致，case 会被标记为不可直接聚合。

建议判断标准：

- `num_cases >= 50`：可以看类别级趋势。
- `num_cases >= 100`：结论更稳。
- `num_cases < 20`：只作为个例或初步观察。

## 12. 常见问题

### 12.1 vis_layout.png 为什么看起来是旋转框

`disturb` 的分块是按 OBB 局部坐标系做的。`vis_layout.png` 展示的是目标 OBB 及其局部分块布局。只要角度转换正确，它应体现旋转分块，而不是水平框分块。

### 12.2 image_overview.png 是否代表 Sobol 结果

`image_overview.png` 是整图概览，主要用于检查目标位置和 case 分布。Sobol 结果应看每个 `case_xx` 目录下的 `vis_s1.png`、`vis_st.png`、`sobol_result.json`，以及数据集级报告图表。

### 12.3 50 -> 41 这类数量变化是什么意思

这通常表示候选流转：

1. manifest 或匹配阶段有 50 个目标。
2. 分数阈值、`max_instances` 等规则筛掉一部分。
3. quick screening 再筛掉低响应目标。
4. 最终进入 Sobol 的可能是 41 个。

具体原因可在每张图的 `image_result.json` 中查看 `gt_matched_flow`。

### 12.4 当前能否分析局部区域扰动关联性

不开 `--second-order` 时，只能看 `interaction_mass = ST - S1` 的趋势。

要严肃分析区域之间的二阶关联，需要开启 `--second-order` 并查看 `S2`。

## 13. 验收检查

一次完整的子集级 `gt_matched` 分析至少应包含：

1. `dota_gt_manifest.jsonl`
2. `dota_gt_det_match.jsonl`
3. 每张图的 `image_result.json`
4. 每个 case 的 `sobol_result.json`
5. `dataset_report\gt_matched\dataset_summary.json`
6. `dataset_report\gt_matched\category_summary_with_ci.csv`
7. `dataset_report\gt_matched\stability_report.json`
8. `final_report_summary.md`
9. `final_gt_matched_mean_st.png`
10. `final_gt_matched_topk_frequency.png`

如果这些文件齐全，且 `gt_matched_case_manifest_summary.json` 中 `schema_anomaly_case_count = 0`，则说明当前子集可以做统一区域 schema 下的类别级聚合分析。
