# 冻结主干的 B–F 改进实验方案

本轮在 `codex/frozen-bf-study` 独立分支开发，不改已有报告或 main 结果。目标是提高连续图像分数和像素热图的 AUROC，不以修改阈值代替排序能力改善。

## 失败模式与假设

- pipe_fryum 正常条纹、chewinggum 反光和 candle 轮廓会触发误报：检验参考库前景过滤、正常模式局部化和局部密度标准化。
- cashew 微小缺陷、capsules 局部异常被正常变化掩盖：检验正常子空间残差及与最近邻评分结合，另用正常图生成伪缺陷训练轻量评分头。
- 掩码过滤可能损伤边缘缺陷，子空间可能接纳真实异常，合成缺陷可能与真实缺陷不匹配，压缩库也可能移除稀有正常模式；全部作为可失败的假设评价，不预先宣称提高。

## 固定对照与方法

所有组共享冻结的 DINOv2 ViT-S/14、448+672 对齐特征、官方测试前景掩码、参考身份、20 张正常校准图、top-1% 图像聚合与原尺寸热图评价。

| 组 | 变更 | 对应方向 |
|---|---|---|
| fusion | 原始全参考库最近邻 | 对照 |
| foreground_bank | 参考图也使用官方 PCA 前景规则，只保留前景 patch | B |
| coreset | 32 维固定随机投影、最远点选取，保留 10% 且最多 1024 个真实参考 patch | E |
| global_subspace | 正常参考特征 PCA，保留 99% 方差，以正交残差能量评分 | 正常统计建模 |
| local_subspaces | 8 个 k-means 特征簇，各拟合 PCA，取最小残差 | E/正常统计建模 |
| joint_nn_subspace | 最近邻余弦距离与局部残差一半的几何均值，固定等权 | 正常统计建模 |
| synthetic_head | 每张参考图合成 4 张 CutPaste/颜色扰动图，用合成区域标签训练逻辑回归头；骨干完全冻结 | C |
| density_normalized | 最近邻距离除以对应语义簇的正常 RMS 半径，下限 0.01 | 正常统计评分 |

所有方法另报告 F：以正常校准图分数 IQR 的 0、0.5、1 倍定义决策阈值周围的拒判区间，输出覆盖率和已接受图像错误率。全样本 AUROC 始终包含拒判样本，不把拒判伪装成排序改善。

局部统计建模、合成头和压缩参数在本次测试之前固定，不按测试结果挑参数或自动挑胜者。每个配置只用该配置 K 张正常参考图拟合统计模型和头；校准图仅拟合图像阈值和拒判区间，不进入特征库、PCA 或评分头。参考和校准名单必须不相交。

第一轮覆盖六类、1/8-shot、seed 0/1/2：36 套配置 × 8 组，共 288 套方法结果；每配置完整处理该类测试图。先以 cashew/1-shot/seed0 的正常、异常各一张进行工程 smoke，不从 smoke 指标挑选方法。全量测试是熟悉类别上的探索性对照，不是独立泛化验证。必须保留所有组结果。

## 论文依据和借鉴边界

- [AnomalyDINO, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html)：冻结特征、旋转、前景规则和最近邻基线。
- [PatchCore, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)：参考覆盖与 coreset 思路。这里是有界随机投影最远点实现，不称为完整 PatchCore 复现。
- [SubspaceAD, CVPR 2026](https://arxiv.org/abs/2602.23013)：正常 PCA 子空间与残差评分。
- [LocalSubspaceAD, 2026-11 预印本](https://arxiv.org/abs/2611.32424)：按正常特征聚类并拟合局部子空间。本实验使用小型 DINOv2 双尺度特征，属于思路迁移，不是其论文原配置复现。
- [CutPaste, CVPR 2021](https://research.google/pubs/cutpaste-self-supervised-learning-for-anomaly-detection-and-localization/)：从正常图合成异常的自监督思路。本实验仅训练逻辑回归评分头，不训练骨干。
- [AnomalyCLIP, ICLR 2024](https://github.com/zqhang/AnomalyCLIP) 与 [WinCLIP, CVPR 2023](https://arxiv.org/abs/2303.14814)：D 方向的独立文本语义信息。当前环境没有这些权重，本轮不将普通视觉分数组合称为 D，也不下载来源不明或在 VisA 缺陷上训练的提示模型。D 单独列为尚未运行，当前 launch 范围为 B/C/E/F 和子空间对照。

## 运行与核验

入口 `scripts/run_frozen_bf.py`，沿用已有模型环境。代码断言所有主干参数不可训练，校验上游和权重哈希，记录固定设计及脚本哈希。每配置第一张测试图与原始 fusion 推理路径比较，patch 最大误差不得超过 2e-6。结果保存预测 CSV、压缩 patch 图、校准分数、拟合维度和精确原尺寸像素 AUROC。逐配置完成后写 metrics，允许中断后续跑；不覆盖既有正式运行。

```bash
python scripts/run_frozen_bf.py \
  --data-root /path/to/VisA_pytorch/1cls \
  --upstream /path/to/AnomalyDINO --dinov2 /path/to/dinov2 \
  --weights /path/to/dinov2_vits14_pretrain.pth \
  --output runs/frozen_bf --shots 1 8 --seeds 0 1 2
```

原尺寸像素 AUROC 沿用仓库精确 GPU 评价器，包含所有正常图空掩码，不对每图分数单独缩放。主干特征每张图只提取一次供各评分组共享，本轮不声称得到各方法独立端到端延迟；性能明确改善后如需比较成本，应再用独立同会话计时协议。

## 2026-12-09 启动记录

- 工程 smoke 已完成：cashew、1-shot、seed 0，正常/异常各一图，8 个方法均完成原尺寸精确评价。此样本量仅验证运行，不支持性能结论。
- smoke 对照 patch 最大绝对误差 `1.7881393432617188e-07`，低于 `2e-6` 的一致性容差。
- 全批次目录：`/data/disk1/scratch/zzhang657/cv_frozen_bf_20261209`；日志 `full_v1.log`，输出 `runs/full_v1/`，启动 shell PID `3553493`，由 `full_v1.pid` 保存。主干冻结和依赖哈希验证在任务内执行。
- 服务器 home 所在 disk2 接近满；新结果写入仍有约 108 GB 空间的 disk1 个人 scratch，进程缓存和临时目录也在该目录下。
- 仅删除 home 下已在本机备份且 SHA-256 一致的 `cv_final_report_20261129/report_measurements.tar.gz`，释放 `107337365` 字节；本机备份 `tmp/report_measurements.tar.gz` 与原始解包结果均保留。
- D 未启动；本批次不会自动合并 main 或生成 PR，不会根据测试集结果启动新的参数搜索。完成后自动生成 `summary.json` 汇总所有固定方法。
