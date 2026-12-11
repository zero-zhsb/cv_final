# 子空间与密度校正：冻结多尺度特征上的正常统计评分

## 方法

三个可复用推理模式保持冻结的 DINOv2 ViT-S/14、448+672 对齐特征、参考身份、测试前景掩码和 top-1% 图像聚合不变，仅改变正常特征后的评分。

- `nn_subspace`：原最近邻距离 b 与最小局部 PCA 正交残差 e 的几何均值 `sqrt(b*e/2)`。
- `density`：原最近邻距离除以查询所属正常特征簇的 RMS 半径 r，`b/r`。
- `joint_density`：组合两者，`sqrt((b/r)*e/2)`。

仅使用指定 K 张正常参考图及其原有旋转拟合模型。正常特征按固定 seed 选取最多 16,000 个样本，以 8 个 k-means 簇分别拟合保留 99% 方差的 PCA，簇半径下限 0.01。20 张独立正常校准图仅拟合图像判定阈值，不进入记忆库、聚类或 PCA。查询和真实缺陷标签不参与拟合。

`src/part3/local_statistics.py` 提供纯数值函数，`src/part3/local_inspector.py` 提供可直接处理新图的推理器。推理不依赖旧缓存、不生成合成缺陷或训练评分头。为复现已发表在本仓库的配置，采样器重放原实验在抽样前的一次固定随机数消耗，参考子集与原配置相同。

## 初始 1/8-shot 结果

后续已补齐四种 shot 的模块对照、正常校准和最终组合，见 [完整补测](33_report_experiment_completion.md) 与 [主结果](../results/tables/report_completion/accuracy/summary.json)。下表保留初始实验数值。

每 shot 为六类 × seed 0/1/2，共 18 配置；先对六类等权平均，再报告三 seed 均值与总体标准差。以下均为百分数。

| 方法 | 1-shot 图像 | 1-shot 像素 | 8-shot 图像 | 8-shot 像素 |
|---|---:|---:|---:|---:|
| 原多尺度融合 | 95.72 ± 0.34 | 97.89 ± 0.07 | 97.19 ± 0.39 | 98.30 ± 0.03 |
| 融合＋联合子空间 | 95.75 ± 0.36 | 98.30 ± 0.07 | 97.33 ± 0.18 | 98.52 ± 0.01 |
| 融合＋密度校正 | 95.78 ± 0.26 | 98.06 ± 0.07 | 97.27 ± 0.37 | 98.41 ± 0.03 |
| 融合＋子空间＋密度校正 | 95.83 ± 0.35 | 98.37 ± 0.06 | 97.39 ± 0.15 | 98.57 ± 0.01 |

组合相对原融合的图像/像素平均增益分别为 1-shot **+0.12/+0.47**、8-shot **+0.19/+0.26** 个百分点。与两个单独模块相比，组合的平均指标均更高；尚未对本轮新增比较做配对显著性检验。旧融合＋OAS 的定位指标仍略高，本模块不包含 OAS。

本节初始实验只覆盖 1-shot 与 8-shot；2/4-shot 的后续完整结果已保存在 report_completion，见上方链接。实验设置和后续组合在熟悉的测试集上探索，不能视为独立测试集确认或跨类别泛化证据。未改变既有报告中的结果，也未宣称超过 SubspaceAD-G。

原始八组实验、包括效果较差的前景过滤/压缩/合成头都保留用于完整记录： [逐配置结果](../results/tables/frozen_bf/completed.json)、[固定方案](27_frozen_bf_study.md)。组合结果见 [汇总](../results/tables/joint_density/summary.json)、[逐配置记录](../results/tables/joint_density/completed.json)、[协议](../results/tables/joint_density/protocol.json)。组合实验的三个对照来自相同配置的前轮结果；组合 patch 分数从存档分量代数计算，校准分数重新推理并逐项核验为零差异，详见 [组合方案](28_joint_density_study.md)。

## 单图推理

按 [复现手册](21_final_reproduction.md) 准备环境、数据和固定版本权重。从项目根目录运行：

```bash
python scripts/inspect_product.py \
  --method fusion448_672_joint_density \
  --category cashew --shot 8 --seed 0 \
  --data-root "$VISA_1CLS" --image /path/to/product.JPG \
  --device cuda:0 --output runs/local_joint_demo
```

仅子空间联合评分使用 `--method fusion448_672_nn_subspace`，仅密度校正使用 `--method fusion448_672_density`。原默认方法和 OAS 入口均保留。新模块支持 `cpu` 与 `cuda:0`，CPU 模式采用精确 FAISS 最近邻；输出 score、正常校准 threshold、OK/NG、原尺寸热图、叠图和拟合详情。

完整探索矩阵使用 `scripts/run_frozen_bf.py`；复用原 patch 图复跑组合使用 `scripts/run_joint_density.py`。二者保留原测量源码以便校验哈希和复现统计模型；它们是实验工具，单图接口直接使用模块化推理器。

## 论文来源

正常子空间残差参考 [SubspaceAD](https://arxiv.org/abs/2602.23013)，分簇拟合与最小残差参考 [LocalSubspaceAD](https://arxiv.org/abs/2611.32424)。这里迁移的是建模思想，骨干、层/尺度与评分融合不同，不称为两篇论文的原配置复现。密度校正是按正常特征簇变化范围对最近邻距离进行标准化的实验设计。

## 模块化验证

本地测试共 38 项，31 通过、7 项按环境条件跳过。服务器对照 cashew/seed0：GPU 精确搜索 1/8-shot、CPU FAISS 搜索 1-shot，各选五张图并验证三个评分模式，共 45 次 patch 比较，最大差为 1.49e-8，全部背景图输出零分。对照检查使用 CUDA 特征提取器，FAISS 分支单独验证 CPU 最近邻接口；另有实际单图入口导出记录。[数值核验](../results/tables/joint_density/integration_audit.json) · [CUDA 单图输出](../results/tables/joint_density/cli_prediction_cuda.json)。

纯 CPU（含特征提取）和 CUDA 的单图入口均实际完成导出，示例图像分数差小于 6e-8，正常阈值差小于 4e-8，判定一致。[CPU 单图输出](../results/tables/joint_density/cli_prediction_cpu.json)。
