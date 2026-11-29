# 报告效率补测与匹配诊断

## 测量范围

2026-11-29 在共享 RTX A6000 上完成 **60 配置、720 次计时预测**：6 类 × 1/8-shot × seed 0 × 5 方法；每类从 manifest 文件顺序选 2 正常、2 异常图，每图重复 3 次。模板使用 CPU，特征方法使用 GPU，均限制为 2 个 CPU 线程。每配置使用 25 次骨干预热和 3 次完整推理预热；五方法顺序在类别/shot 块间循环轮换。

- 推理包括读图、变换、特征提取（如适用）、前景掩码和精确搜索，不含热图渲染、导出。
- 建库独立计时，包括 OAS 协方差拟合与白化，不含模型加载。
- JSON 分别记录建库和推理阶段的 PyTorch 显存峰值，报告采用两阶段的最大值。
- GPU 有其他用户作业，准入仅要求空闲显存至少 8 GiB。保存每配置前后负载，不声称独占 GPU；延迟代表共享环境下的测量。
- 不停止其他用户作业；本次不重新计算全量 AUROC。

## 结果

时间为六类等权平均，显存为六类与两个阶段的最大记录值。

| 方法 | 1-shot ms/图 | 建库 s | GPU MiB | 8-shot ms/图 | 建库 s | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|
| RGB 模板 | 56.76 | 0.06 | — | 56.94 | 0.31 | — |
| AnomalyDINO 448 | 74.54 | 0.66 | 149.6 | 76.01 | 5.38 | 381.6 |
| 单尺度 672 | 121.99 | 1.11 | 233.5 | 133.44 | 10.94 | 742.0 |
| 融合 448+672 | 183.02 | 1.70 | 277.3 | 201.93 | 18.94 | 1390.0 |
| 融合 + OAS | 206.96 | 3.84 | 339.4 | 216.98 | 53.91 | 2038.9 |

[efficiency.json](../results/tables/report_efficiency/efficiency.json) 包含逐次计时、设备/运行版本、图像与参考身份和负载。早期 [三尺度效率测量](20_part3_multiscale_efficiency.md) 保留为历史记录，报告统一采用本次五方法补测。

## 来源与复现

测量代码提交 `025bd137228cbe75a37a5f5a0d0d6e2d2f595c69`；脚本 SHA-256 为 `a7cf68ba1671af362445003830468904597c7f2d369852e6d04605c32df9686b`。启动时验证上游代码、DINOv2 和权重版本与公开尺度实验一致。环境准备参照 [复现手册](21_final_reproduction.md)。

```bash
python scripts/benchmark_report.py \
  --data-root /path/to/VisA_pytorch/1cls \
  --upstream /path/to/AnomalyDINO \
  --dinov2 /path/to/dinov2 \
  --weights /path/to/dinov2_vits14_pretrain.pth \
  --output runs/report_efficiency
python scripts/build_report_tables.py
python scripts/build_report_plots.py --diagnostics runs/report_efficiency/qualitative
```

效率 JSON 写到输出目录；更新报告前先核验并复制到 `results/tables/report_efficiency/efficiency.json`，再运行表格生成器。输出还包含 7 样本 × 5 方法的 **35 张原始诊断异常图**。cashew 044、069 的模板及三个尺度方法的分数、阈值、判定与既有 CLI 输出逐项一致。[公开案例记录](../results/figures/report_diagnostics/cases.json) 保存 ROI、分数、阈值和标注面积。

原始浮点图存于本机忽略目录 `runs/report_efficiency/`；服务器工作目录 `/data/disk1/home/zzhang657/cv_final_report_20261129` 中另有 `report_measurements.tar.gz`。Git 提交精选图、数值记录和生成脚本，原始图可重新推理生成。
