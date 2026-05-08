import json
import os
import numpy as np
# ==========================================
# 数据集级聚合统计 (Dataset Aggregation)
# ==========================================
output_root = "outputs/sufficient_dataset_run"
global_log_path = output_root + "/dataset_eval_log.jsonl"
if os.path.exists(global_log_path):
    total_evaluated = 0
    success_count = 0
    area_ratios = []
    pipeline_times = []

    # 读取全量日志以进行聚合（兼容了 --skip-existing 的情况）
    with open(global_log_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            total_evaluated += 1
            
            # 记录耗时
            timing = record.get("timing_sec", {})
            pipeline_times.append(timing.get("sufficient_pipeline", 0.0))
            
            # 统计成功率和充分面积占比
            if record.get("through_after_rebuild", False):
                success_count += 1
                area_ratios.append(record.get("sufficient_area_ratio", 0.0))

    # 计算宏观指标
    success_rate = (success_count / total_evaluated) * 100 if total_evaluated > 0 else 0.0
    mean_area_ratio = float(np.mean(area_ratios)) if area_ratios else 0.0
    mean_time = float(np.mean(pipeline_times)) if pipeline_times else 0.0

    stats_summary = {
        "total_evaluated": total_evaluated,
        "success_count": success_count,
        "success_rate_percent": success_rate,
        "mean_sufficient_area_ratio_on_success": mean_area_ratio,
        "mean_pipeline_time_sec": mean_time
    }

    # 将宏观统计报告保存为单独的 JSON 文件
    stats_path = output_root + "/dataset_summary_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, ensure_ascii=False, indent=2)

    # 在终端打印数据看板
    print("\n" + "="*50)
    print(" 📊 DATASET EVALUATION REPORT (充分性宏观指标)")
    print("="*50)
    print(f"总计评估目标 (Total Targets): {total_evaluated}")
    print(f"成功解释数量 (Success Count): {success_count}")
    print(f"解释成功率   (Success Rate) : {success_rate:.2f}%")
    print(f"平均充分面积 (Mean Area Ratio): {mean_area_ratio:.4f} (仅统计成功目标)")
    print(f"平均单图耗时 (Mean Time/Img)  : {mean_time:.2f} s")
    print("="*50 + "\n")
