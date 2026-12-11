# 报告素材索引

数据使用 VisA 课程划分。不同实验的 shot、骨干、图像分辨率、阈值来源和计时口径以各自协议为准。

## 当前最终方法的完整材料

- [最终四-shot 主结果、全部逐配置预测和校准](../results/tables/report_completion/accuracy/summary.json)
- [逐类别与全部模块消融](../results/tables/report_completion/statistics/by_category.csv)
- [最新同会话效率与显存](../results/tables/report_completion/efficiency/summary.json)
- [五个困难案例、GT 对应与实际判定](../results/tables/report_completion/qualitative/cases.json)
- [最终 2×2 方法实际单图导出](../results/tables/report_completion/qualitative/cli_demo)
- [完整性核验](../results/tables/report_completion/completion_audit.json)
- [SubspaceAD-G 2/4/8-shot 原始记录](../results/tables/subspacead_g_few_shot/README.md)
- [最终方案与 G 四种 shot 的配对统计](../results/tables/report_completion/statistics_with_g_all_shots/paired_image_bootstrap.json)

当前 [报告 PDF](../report/AIAA3201_Report.pdf) 已覆盖完整方法、四种 shot 结果、消融、SubspaceAD 对比及困难案例；[生成与编译说明](../report/README.md) 提供数据到图表的对应关系。下方固定提交链接和下载包保留早期可追溯材料。

## 既有报告的主结果和图表

| 用途 | 文件 |
| --- | --- |
| 报告源稿、现有 PDF、主表和报告配图 | [报告目录](https://github.com/zero-zhsb/cv_final/tree/1afe614/report) |
| Part 1 RGB 模板的整体和逐类结果 | [Part 1 全量表](https://github.com/zero-zhsb/cv_final/tree/1afe614/results/tables/part1_full) |
| Part 2 AnomalyDINO 448、Part 3 双尺度与单尺度对照 | [多尺度全量表和配对区间](https://github.com/zero-zhsb/cv_final/tree/1afe614/results/tables/part3_multiscale) · [失败样本和曲线](https://github.com/zero-zhsb/cv_final/tree/1afe614/results/figures/part3_multiscale) |
| 多层和 OAS 消融 | [多层指标](https://github.com/zero-zhsb/cv_final/tree/1afe614/results/tables/part3) · [OAS 指标与溯源](https://github.com/zero-zhsb/cv_final/tree/1afe614/results/tables/multiscale_oas) |
| 运行时间和显存 | [同次 A6000 五方法补测及计时口径](https://github.com/zero-zhsb/cv_final/blob/1afe614/docs/26_report_efficiency.md) · [逐次计时](https://github.com/zero-zhsb/cv_final/blob/1afe614/results/tables/report_efficiency/efficiency.json) |
| 失败案例的 GT、ROI 与阈值判定 | [失败案例记录](https://github.com/zero-zhsb/cv_final/blob/1afe614/results/figures/report_diagnostics/cases.json) · [原导出诊断包](https://github.com/zero-zhsb/cv_final/releases/download/report-evidence-2026-12-11/diagnostic-figures.zip) |

## 外部对照与探索实验

| 实验 | 结果 |
| --- | --- |
| SubspaceAD-G，1/2/4/8-shot | [1-shot](https://github.com/zero-zhsb/cv_final/tree/a271acd/results/tables/subspacead_one_shot) · [2/4/8-shot](https://github.com/zero-zhsb/cv_final/tree/a271acd/results/tables/subspacead_g_few_shot) |
| SubspaceAD-S，1-shot | [同骨干对照和权重一致性](https://github.com/zero-zhsb/cv_final/tree/1cc71ce/results/tables/subspacead_small_one_shot) |
| 局部子空间、密度校正和组合 | [独立模块和原对照](https://github.com/zero-zhsb/cv_final/tree/1afe614/results/tables/frozen_bf) · [组合结果](https://github.com/zero-zhsb/cv_final/tree/1afe614/results/tables/joint_density) · [保峰扩散等后续消融](https://github.com/zero-zhsb/cv_final/tree/6d9a483/results/tables/joint_extensions) |
| 局部池化、邻域重排序、加性评分、软衰减、ANoCo | [局部池化](https://github.com/zero-zhsb/cv_final/tree/028289e/results/tables/local_patch_pooling) · [邻域重排序](https://github.com/zero-zhsb/cv_final/tree/9970854/results/tables/neighborhood_rerank) · [加性评分](https://github.com/zero-zhsb/cv_final/tree/5076b32/results/tables/additive_local_score) · [软衰减](https://github.com/zero-zhsb/cv_final/tree/000a1b4/results/tables/soft_attenuation) · [ANoCo](https://github.com/zero-zhsb/cv_final/tree/c08360e/results/tables/anoco) |

## 可下载的服务器产物

| 下载 | 内容 |
| --- | --- |
| [诊断图和复现样例](https://github.com/zero-zhsb/cv_final/releases/download/report-evidence-2026-12-11/diagnostic-figures.zip) | Cashew 案例、失败图、单图热图和判定元数据，另附模板和 OAS 的 Cashew 复现记录 |
| [Part 2 与双尺度全量输出](https://github.com/zero-zhsb/cv_final/releases/download/report-evidence-2026-12-11/baseline-and-multiscale.zip) | 448、672、448+672 的预测、正常校准、阈值、配置指标和原始 patch maps |
| [多层消融](https://github.com/zero-zhsb/cv_final/releases/download/report-evidence-2026-12-11/layer-ablation.zip) | 第 6 层和 6+12 层融合的逐图预测、核验指标和 patch maps |
| [SubspaceAD-G](https://github.com/zero-zhsb/cv_final/releases/download/report-evidence-2026-12-11/subspacead-g.zip) | 1/2/4/8-shot 的预测、校准和 patch maps，以及新增三档配对比较 |
| [SubspaceAD-S](https://github.com/zero-zhsb/cv_final/releases/download/report-evidence-2026-12-11/subspacead-s.zip) | 1-shot 的预测、校准和 patch maps |
| [评分消融](https://github.com/zero-zhsb/cv_final/releases/download/report-evidence-2026-12-11/scoring-ablations.zip) | 5 项实验的已有分数、指标、运行协议和保存的 patch maps |

[下载页](https://github.com/zero-zhsb/cv_final/releases/tag/report-evidence-2026-12-11) · [包大小、文件数和 SHA-256](report_evidence_checksums.json)

预测 CSV 的图像和标注路径对应课程 manifest。带有 `map_path` 的 CSV 以本次实验的目录为基准。按配置保存的 `patch_maps.npy` 或 `patch_maps.npz` 采用同目录预测 CSV 的图像顺序。图像 AUROC 衡量排序，独立正常图校准的固定阈值与测试集上按误报率上限读取的漏检率属于两种评估口径。

诊断图中使用的 VisA 原图及标注来自 Zou 等人的 *SPot-the-Difference Self-supervised Pre-training for Anomaly Detection and Segmentation*，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可使用。 [VisA 来源与许可](https://github.com/amazon-science/spot-diff)
