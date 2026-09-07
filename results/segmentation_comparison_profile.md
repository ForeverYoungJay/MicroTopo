# Data profile: results/segmentation_comparison_selection.csv

**Shape:** 4 rows × 84 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `role` | unknown | 4 | 0 |  |
| `sample_id` | unknown | 4 | 0 |  |
| `selection_rule` | unknown | 4 | 0 |  |
| `selection_score` | continuous | 4 | 0 | mean=0.547, sd=0.548, range=[0.1, 1.31], skew=0.49 (approximately symmetric) |
| `zero_gt_instances` | ordinal | 4 | 0 | 4 levels: 27(1), 38(1), 34(1), 30(1); min_group_n=1 |
| `zero_pred_instances` | ordinal | 4 | 0 | 4 levels: 1(1), 5(1), 3(1), 15(1); min_group_n=1 |
| `zero_count_abs_error` | ordinal | 4 | 0 | 4 levels: 26(1), 33(1), 31(1), 15(1); min_group_n=1 |
| `zero_count_relative_error` | continuous | 4 | 0 | mean=0.811, sd=0.211, range=[0.5, 0.963], skew=-0.67 (moderately skewed); outliers=1 (IQR) |
| `zero_dice` | continuous | 4 | 0 | mean=0.0299, sd=0.0598, range=[0, 0.12], skew=0.75 (moderately skewed); outliers=1 (IQR) |
| `zero_aji` | continuous | 4 | 0 | mean=0.0159, sd=0.0318, range=[0, 0.0635], skew=0.75 (moderately skewed); outliers=1 (IQR) |
| `zero_pq` | continuous | 4 | 0 | mean=0.036, sd=0.072, range=[0, 0.144], skew=0.75 (moderately skewed); outliers=1 (IQR) |
| `zero_matched` | ordinal | 4 | 0 | 2 levels: 0(3), 4(1); min_group_n=1 |
| `zero_precision50` | continuous | 4 | 0 | mean=0.0667, sd=0.133, range=[0, 0.267], skew=0.75 (moderately skewed); outliers=1 (IQR) |
| `zero_recall50` | continuous | 4 | 0 | mean=0.0333, sd=0.0667, range=[0, 0.133], skew=0.75 (moderately skewed); outliers=1 (IQR) |
| `zero_merge_predictions` | boolean | 4 | 0 | 2 levels: 1(3), 0(1); min_group_n=1 |
| `zero_split_ground_truth` | boolean | 4 | 0 | 2 levels: 0(3), 1(1); min_group_n=1 |
| `zero_missed_ground_truth` | ordinal | 4 | 0 | 4 levels: 27(1), 38(1), 34(1), 26(1); min_group_n=1 |
| `candidate_gt_instances` | ordinal | 4 | 0 | 4 levels: 27(1), 38(1), 34(1), 30(1); min_group_n=1 |
| `candidate_pred_instances` | ordinal | 4 | 0 | 4 levels: 37(1), 44(1), 47(1), 13(1); min_group_n=1 |
| `candidate_count_abs_error` | ordinal | 4 | 0 | 4 levels: 10(1), 6(1), 13(1), 17(1); min_group_n=1 |
| `candidate_count_relative_error` | continuous | 4 | 0 | mean=0.369, sd=0.167, range=[0.158, 0.567], skew=-0.09 (approximately symmetric) |
| `candidate_dice` | continuous | 4 | 0 | mean=0.132, sd=0.128, range=[0.0234, 0.316], skew=0.58 (moderately skewed); outliers=1 (IQR) |
| `candidate_aji` | continuous | 4 | 0 | mean=0.0746, sd=0.0778, range=[0.0118, 0.188], skew=0.62 (moderately skewed); outliers=1 (IQR) |
| `candidate_pq` | continuous | 4 | 0 | mean=0.105, sd=0.0807, range=[0.0518, 0.225], skew=0.71 (moderately skewed); outliers=1 (IQR) |
| `candidate_matched` | ordinal | 4 | 0 | 3 levels: 4(2), 14(1), 2(1); min_group_n=1 |
| `candidate_precision50` | continuous | 4 | 0 | mean=0.166, sd=0.105, range=[0.0851, 0.318], skew=0.59 (moderately skewed) |
| `candidate_recall50` | continuous | 4 | 0 | mean=0.175, sd=0.133, range=[0.0667, 0.368], skew=0.61 (moderately skewed); outliers=1 (IQR) |
| `candidate_merge_predictions` | ordinal | 4 | 0 | 4 levels: 14(1), 20(1), 28(1), 0(1); min_group_n=1 |
| `candidate_split_ground_truth` | ordinal | 4 | 0 | 4 levels: 19(1), 21(1), 29(1), 4(1); min_group_n=1 |
| `candidate_missed_ground_truth` | ordinal | 4 | 0 | 4 levels: 23(1), 24(1), 30(1), 28(1); min_group_n=1 |
| `reprompt_gt_instances` | ordinal | 4 | 0 | 4 levels: 27(1), 38(1), 34(1), 30(1); min_group_n=1 |
| `reprompt_pred_instances` | ordinal | 4 | 0 | 4 levels: 37(1), 44(1), 47(1), 13(1); min_group_n=1 |
| `reprompt_count_abs_error` | ordinal | 4 | 0 | 4 levels: 10(1), 6(1), 13(1), 17(1); min_group_n=1 |
| `reprompt_count_relative_error` | continuous | 4 | 0 | mean=0.369, sd=0.167, range=[0.158, 0.567], skew=-0.09 (approximately symmetric) |
| `reprompt_dice` | continuous | 4 | 0 | mean=0.313, sd=0.331, range=[0.0205, 0.717], skew=0.19 (approximately symmetric) |
| `reprompt_aji` | continuous | 4 | 0 | mean=0.223, sd=0.257, range=[0.0104, 0.558], skew=0.32 (approximately symmetric) |
| `reprompt_pq` | continuous | 4 | 0 | mean=0.233, sd=0.252, range=[0.0124, 0.561], skew=0.31 (approximately symmetric) |
| `reprompt_matched` | ordinal | 4 | 0 | 4 levels: 15(1), 30(1), 1(1), 2(1); min_group_n=1 |
| `reprompt_precision50` | continuous | 4 | 0 | mean=0.316, sd=0.292, range=[0.0213, 0.682], skew=0.20 (approximately symmetric) |
| `reprompt_recall50` | continuous | 4 | 0 | mean=0.36, sd=0.373, range=[0.0294, 0.789], skew=0.12 (approximately symmetric) |
| `reprompt_merge_predictions` | ordinal | 4 | 0 | 4 levels: 3(1), 4(1), 12(1), 2(1); min_group_n=1 |
| `reprompt_split_ground_truth` | ordinal | 4 | 0 | 4 levels: 10(1), 7(1), 22(1), 4(1); min_group_n=1 |
| `reprompt_missed_ground_truth` | ordinal | 4 | 0 | 4 levels: 12(1), 8(1), 33(1), 28(1); min_group_n=1 |
| `auditor_gt_instances` | ordinal | 4 | 0 | 4 levels: 27(1), 38(1), 34(1), 30(1); min_group_n=1 |
| `auditor_pred_instances` | ordinal | 4 | 0 | 4 levels: 37(1), 44(1), 47(1), 12(1); min_group_n=1 |
| `auditor_count_abs_error` | ordinal | 4 | 0 | 4 levels: 10(1), 6(1), 13(1), 18(1); min_group_n=1 |
| `auditor_count_relative_error` | continuous | 4 | 0 | mean=0.378, sd=0.181, range=[0.158, 0.6], skew=0.02 (approximately symmetric) |
| `auditor_dice` | continuous | 4 | 0 | mean=0.298, sd=0.317, range=[0.0239, 0.698], skew=0.25 (approximately symmetric) |
| `auditor_aji` | continuous | 4 | 0 | mean=0.209, sd=0.244, range=[0.0121, 0.536], skew=0.38 (approximately symmetric) |
| `auditor_pq` | continuous | 4 | 0 | mean=0.22, sd=0.242, range=[0.0128, 0.544], skew=0.38 (approximately symmetric) |
| `auditor_matched` | ordinal | 4 | 0 | 4 levels: 13(1), 29(1), 1(1), 2(1); min_group_n=1 |
| `auditor_precision50` | continuous | 4 | 0 | mean=0.3, sd=0.275, range=[0.0213, 0.659], skew=0.27 (approximately symmetric) |
| `auditor_recall50` | continuous | 4 | 0 | mean=0.335, sd=0.351, range=[0.0294, 0.763], skew=0.19 (approximately symmetric) |
| `auditor_merge_predictions` | ordinal | 4 | 0 | 4 levels: 7(1), 5(1), 26(1), 2(1); min_group_n=1 |
| `auditor_split_ground_truth` | ordinal | 4 | 0 | 4 levels: 14(1), 8(1), 29(1), 4(1); min_group_n=1 |
| `auditor_missed_ground_truth` | ordinal | 4 | 0 | 4 levels: 14(1), 9(1), 33(1), 28(1); min_group_n=1 |
| `reprompt_meta_gt_count` | ordinal | 4 | 0 | 4 levels: 27(1), 38(1), 34(1), 30(1); min_group_n=1 |
| `reprompt_meta_pred_count` | ordinal | 4 | 0 | 4 levels: 37(1), 44(1), 47(1), 13(1); min_group_n=1 |
| `reprompt_meta_count_bias` | continuous | 4 | 0 | mean=0.086, sd=0.447, range=[-0.567, 0.382], skew=-0.64 (moderately skewed) |
| `reprompt_meta_count_relative_error` | continuous | 4 | 0 | mean=0.369, sd=0.167, range=[0.158, 0.567], skew=-0.09 (approximately symmetric) |
| `reprompt_meta_foreground_fraction_abs_error` | continuous | 4 | 0 | mean=0.254, sd=0.292, range=[0.0106, 0.674], skew=0.58 (moderately skewed) |
| `reprompt_meta_mean_area_bias` | continuous | 4 | 0 | mean=-0.4, sd=0.193, range=[-0.608, -0.148], skew=0.23 (approximately symmetric) |
| `reprompt_meta_mean_area_relative_error` | continuous | 4 | 0 | mean=0.4, sd=0.193, range=[0.148, 0.608], skew=-0.23 (approximately symmetric) |
| `reprompt_meta_mean_diameter_bias` | continuous | 4 | 0 | mean=-0.226, sd=0.138, range=[-0.401, -0.0671], skew=-0.13 (approximately symmetric) |
| `reprompt_meta_mean_diameter_relative_error` | continuous | 4 | 0 | mean=0.226, sd=0.138, range=[0.0671, 0.401], skew=0.13 (approximately symmetric) |
| `reprompt_meta_median_diameter_relative_error` | continuous | 4 | 0 | mean=0.212, sd=0.141, range=[0.0114, 0.341], skew=-0.52 (moderately skewed); outliers=1 (IQR) |
| `reprompt_meta_diameter_w1_px` | continuous | 4 | 0 | mean=10.4, sd=5.92, range=[3.68, 18.1], skew=0.17 (approximately symmetric) |
| `reprompt_meta_diameter_w1_normalized` | continuous | 4 | 0 | mean=0.237, sd=0.128, range=[0.0924, 0.401], skew=0.17 (approximately symmetric) |
| `auditor_meta_gt_count` | ordinal | 4 | 0 | 4 levels: 27(1), 38(1), 34(1), 30(1); min_group_n=1 |
| `auditor_meta_pred_count` | ordinal | 4 | 0 | 4 levels: 37(1), 44(1), 47(1), 12(1); min_group_n=1 |
| `auditor_meta_count_bias` | continuous | 4 | 0 | mean=0.0777, sd=0.463, range=[-0.6, 0.382], skew=-0.65 (moderately skewed) |
| `auditor_meta_count_relative_error` | continuous | 4 | 0 | mean=0.378, sd=0.181, range=[0.158, 0.6], skew=0.02 (approximately symmetric) |
| `auditor_meta_foreground_fraction_abs_error` | continuous | 4 | 0 | mean=0.216, sd=0.314, range=[0.0135, 0.676], skew=0.66 (moderately skewed) |
| `auditor_meta_mean_area_bias` | continuous | 4 | 0 | mean=-0.282, sd=0.213, range=[-0.581, -0.122], skew=-0.51 (moderately skewed) |
| `auditor_meta_mean_area_relative_error` | continuous | 4 | 0 | mean=0.282, sd=0.213, range=[0.122, 0.581], skew=0.51 (moderately skewed) |
| `auditor_meta_mean_diameter_bias` | continuous | 4 | 0 | mean=-0.144, sd=0.16, range=[-0.374, -0.0264], skew=-0.59 (moderately skewed) |
| `auditor_meta_mean_diameter_relative_error` | continuous | 4 | 0 | mean=0.144, sd=0.16, range=[0.0264, 0.374], skew=0.59 (moderately skewed) |
| `auditor_meta_median_diameter_relative_error` | continuous | 4 | 0 | mean=0.141, sd=0.139, range=[0.0114, 0.338], skew=0.50 (moderately skewed); outliers=1 (IQR) |
| `auditor_meta_diameter_w1_px` | continuous | 4 | 0 | mean=8.94, sd=5.53, range=[4.03, 16.9], skew=0.55 (moderately skewed); outliers=1 (IQR) |
| `auditor_meta_diameter_w1_normalized` | continuous | 4 | 0 | mean=0.203, sd=0.119, range=[0.101, 0.374], skew=0.59 (moderately skewed); outliers=1 (IQR) |
| `reprompt_pq_gain_vs_zero` | continuous | 4 | 0 | mean=0.197, sd=0.292, range=[-0.0854, 0.561], skew=0.21 (approximately symmetric) |
| `auditor_pq_gain_vs_zero` | continuous | 4 | 0 | mean=0.184, sd=0.281, range=[-0.0841, 0.544], skew=0.26 (approximately symmetric) |
| `auditor_diameter_rescue` | continuous | 4 | 0 | mean=0.0819, sd=0.0894, range=[0.0196, 0.212], skew=0.63 (moderately skewed) |
| `failure_score` | continuous | 1 | 3 (75%) | mean=1.31, sd=0, range=[1.31, 1.31], skew=nan (unknown) |

## Group structure
- Grouped by: `role`
- Number of groups: 4
- Group size: min=1, median=1, max=1
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Warnings
- 列 'zero_gt_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'zero_pred_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'zero_count_abs_error' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'zero_matched' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'zero_merge_predictions' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'zero_split_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'zero_missed_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'candidate_gt_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'candidate_pred_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'candidate_count_abs_error' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'candidate_matched' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'candidate_merge_predictions' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'candidate_split_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'candidate_missed_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_gt_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_pred_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_count_abs_error' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_matched' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_merge_predictions' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_split_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_missed_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_gt_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_pred_instances' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_count_abs_error' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_matched' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_merge_predictions' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_split_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_missed_ground_truth' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_meta_gt_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'reprompt_meta_pred_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_meta_gt_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'auditor_meta_pred_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'failure_score' 缺失率 75% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['selection_score', 'zero_count_relative_error', 'zero_dice', 'zero_aji', 'zero_pq']）或 pairplot 散点矩阵
- 分类维度组合数 = 1729382256910270464（zero_gt_instances, zero_pred_instances, zero_count_abs_error, zero_matched, zero_merge_predictions, zero_split_ground_truth, zero_missed_ground_truth, candidate_gt_instances, candidate_pred_instances, candidate_count_abs_error, candidate_matched, candidate_merge_predictions, candidate_split_ground_truth, candidate_missed_ground_truth, reprompt_gt_instances, reprompt_pred_instances, reprompt_count_abs_error, reprompt_matched, reprompt_merge_predictions, reprompt_split_ground_truth, reprompt_missed_ground_truth, auditor_gt_instances, auditor_pred_instances, auditor_count_abs_error, auditor_matched, auditor_merge_predictions, auditor_split_ground_truth, auditor_missed_ground_truth, reprompt_meta_gt_count, reprompt_meta_pred_count, auditor_meta_gt_count, auditor_meta_pred_count 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。
