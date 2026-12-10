# 在多尺度＋局部子空间＋密度校正上叠加空间与外观模块

## 完整结果与可用版本

五组方法均完成六类、1/8-shot、三个 seed，共 180 条结果，退出码为 0。选择保留峰值的空间传播作为新增可选方法，原方法仍可独立运行。图像分数仍为最高 1% patch 分数的平均值；传播在 patch 网格上、图像分数汇总及异常图插值之前执行。

| Shot | 方法 | Image AUROC | Pixel AUROC | 校准漏检率 | 校准误报率 |
|---|---|---:|---:|---:|---:|
| 1 | 原 joint-density | 95.832% | 98.365% | 17.78% | 13.63% |
| 1 | ＋保留峰值传播 | 95.840% | 98.407% | 17.61% | 13.46% |
| 8 | 原 joint-density | 97.386% | 98.565% | 11.78% | 14.81% |
| 8 | ＋保留峰值传播 | 97.395% | 98.593% | 11.89% | 14.81% |

像素 AUROC 在全部 36 个配对配置中上升，1/8-shot 平均增益分别为 0.041/0.027 个百分点。图像 AUROC 平均仅增加 0.008/0.009 个百分点；部分配置下降，不将其表述为显著的检测提升。在每类经验误报率不超过 5% 的评估点，两种方法的平均实际误报率均为 4.33%；漏检率在 1-shot 为 19.72% → 19.56%，8-shot 为 13.94% → 14.06%。

普通空间传播在 8-shot 的两个 AUROC 为 97.409%/98.637%，高于峰值版本，但在 1-shot 降低 Image AUROC。颜色/梯度融合的 1/8-shot Image AUROC 为 92.807%/91.716%，不作为推荐版本。五组完整数据和 seed 波动见 [summary.json](../results/tables/joint_extensions/summary.json)，逐配置记录见 [completed.json](../results/tables/joint_extensions/completed.json)。

研究代码的版本及原始源文件哈希保存在 [provenance.json](../results/tables/joint_extensions/provenance.json) 与 [protocol.json](../results/tables/joint_extensions/protocol.json)。研究在已用于前期开发的六类测试集上进行，且新增版本是在比较这些结果后选定的；尚无独立测试集验证，也未证明图像指标增益有统计显著性。未补测新增版本的完整建库/推理成本，不沿用原版本效率数字代表新增版本。

### 新产品图推理

按复现手册准备固定版本的依赖、权重和数据后运行：

```bash
python scripts/inspect_product.py \
  --method fusion448_672_joint_density_peak \
  --image /path/to/product.jpg --category cashew --shot 8 --seed 0 \
  --data-root /path/to/VisA_pytorch/1cls --device cuda:0 \
  --output runs/product_peak
```

原方法名 `fusion448_672_joint_density` 保持可用。新增模式同样只使用正常参考图拟合统计，20 张正常校准图确定该模式自身的阈值，不使用测试标签拟合模型。

### 验证范围

本地测试共 43 项，36 项通过、7 项因 CUDA/模型环境或 Windows 符号链接条件跳过。新增测试验证峰值版本与研究公式逐元素一致、保留前景峰值且不向背景传播。

服务器在 cashew、seed 0、1/8-shot 各两张正常图上复核新推理模式：与研究入口及全量实验保存的 patch 图、图像分数的最大差均为 0，见 [integration_audit.json](../results/tables/joint_extensions/integration_audit.json)。这是 CUDA 后端的集成核验，未单独核验新增模式的 CPU 后端。

基线与峰值版本的 11,520 条逐图预测见 [selected_predictions.csv](../results/tables/joint_extensions/selected_predictions.csv)，已重算核对全部 72 组 Image AUROC、校准误报率和漏检率。原研究全部 36 个配置的基线与旧入口的最大 patch 分数差为 0；预测来源哈希见 [evidence_audit.json](../results/tables/joint_extensions/evidence_audit.json)。其余三组的逐配置指标保留在 completed.json，完整 patch 图仍保存在实验输出目录。

## 固定基线与问题

基线是已合并 main 的 `fusion448_672_joint_density`：冻结 DINOv2 ViT-S/14，448+672 对齐特征，正常参考特征聚类、局部 PCA 残差与密度校正最近邻距离的几何均值。已有 1-shot 图像/像素 AUROC 为 95.83%/98.37%，8-shot 为 97.39%/98.57%。

本轮针对正常边缘/纹理误报，以及细小缺陷响应不足，增加两个来源不同的信息：图像内部的特征连续性，以及与正常语义匹配 patch 的颜色/梯度差异。所有方法共享同一主干、参考图、查询前景掩码和特征提取，参数在本次测试前固定，不扫描权重、不自动选胜者。测试集已被用于前期开发，本轮是探索性对照。

## 五组方法

| 方法 | 变更 | 检验假设 |
|---|---|---|
| joint_density | 原基线 | 同配置对照 |
| edge_diffusion | 四邻接特征图扩散，权重 exp((cos−1)/0.1)，重启系数 0.5，迭代两步 | 语义连续区域的支持能否降低噪声、改善缺陷排序 |
| peak_preserving_diffusion | 取原分数与扩散分数的逐 patch 最大值 | 避免扩散直接抹平单个小缺陷峰值 |
| appearance_only | 在原语义最近邻确定的参考 patch 上，比较 Lab 均值/标准差与梯度强度均值/标准差 | 低层外观是否提供互补信息；作为分支消融，不替代既有基线 |
| appearance_fusion | 原基线与外观分支各按正常参考数据尺度标准化，固定等权相加 | 低层外观能否补充语义评分遗漏的小色差/划痕 |

图扩散只沿前景相邻 patch 连接，不连接图像两端，不在背景中传播。特征引导权重随查询图计算，但不对每幅测试图的异常分数做 min–max 归一化。峰值保留不能保证校准后的漏检率下降，因为正常分数和阈值也可能变化。

外观描述子对齐 672 输入的 patch 网格：保持长宽比、PIL bicubic resize、右/下裁到 14 的倍数。正常外观库与原语义库使用相同参考顺序、旋转顺序和 patch 顺序，严格核对长度。

外观八个通道按正常参考描述子的标准差归一化（下限 0.001）。融合的两个尺度仅从 K 张参考图确定：临时最近邻库排除每张参考图的零度视图，以各零度视图的前景 patch 查询其他七个旋转，最多抽 2048 个正常 patch，取基线分数和外观距离的第 95 百分位，下限 1e-6。最终评分的正常库仍使用全部八个旋转。20 张独立正常校准图只确定各方法图像分数的第 95 百分位阈值，不拟合特征模型或分支尺度。

## 评价与顺序

第一批为完整六类、1-shot、seed 0/1/2；随后按同一预先固定设置跑 8-shot，不根据 1-shot 结果调整方法。共 36 个配置 × 五种方法，180 条方法结果。每个 shot 都完成六类后三 seed 汇总，不混合两个 shot。

- 主指标：Image AUROC、原尺寸 Pixel AUROC，包含所有正常图及空掩码。
- 决策指标：20 张正常图校准阈值下的误报率和漏检率。
- 固定误报分析：仅作为评价统计，从正常测试分数确定每配置不超过 5% 的经验 FPR，报告总体及小缺陷漏检率；此阈值不用于部署或方法拟合。
- 小缺陷：GT 非空且覆盖原图面积不超过 0.1%；无此类样本时记录 null，并明确有效配置数。
- 每配置第一张图与原模块化推理路径核验基线 patch 分数，容差 2e-6。保存所有方法、逐图分数、patch 图、正常拟合尺度和源文件哈希。

`summary.json` 随配置完成而写入，`complete` 字段仅在该 shot 的 18 套配置完成时为 true。部分结果不能当作完整六类结果。原尺寸像素 AUROC 使用仓库既有精确 GPU 评价器，不对每图单独缩放。

## 论文借鉴边界

[DPLM-AD（2026 年 11 月预印本）](https://arxiv.org/abs/2611.35541) 使用原特征引导异常图扩散，本实验借鉴其空间一致性思路；这里采用四邻接、固定重启的简化实现，主干仍为 ViT-S/14，不称为其原方法复现。位置去偏和 [共同成分抑制](https://arxiv.org/abs/2611.38044) 也已查阅，但本批次没有实现它们，避免同时改变特征空间和后端统计模型。匹配外观分支是本项目待验证的实验假设，不引用其他方法的性能作为本项目证据。

## 运行

```bash
python scripts/run_joint_extensions.py \
  --data-root /path/to/VisA_pytorch/1cls \
  --upstream /path/to/AnomalyDINO --dinov2 /path/to/dinov2 \
  --weights /path/to/dinov2_vits14_pretrain.pth \
  --output runs/joint_extensions --shots 1 8 --seeds 0 1 2
```

`--smoke --shots 1 --seeds 0` 只用于 cashew 正常/异常各一图的工程验证，不支持性能结论。启动前验证源代码版本和权重哈希。运行目录为本人可读写的 `/data/disk1/scratch/zzhang657/joint_extensions_20261210`，缓存和临时目录也置于该路径。只读取已有数据、权重和上游环境；不读取或修改队友的私有实验目录，不变更 main 或报告。

## 启动记录（2026-12-10）

- 四项本地测试通过，覆盖前景隔离、图像边界、特征边界和外观距离。
- 服务器 smoke 已完成五组方法的拟合、校准、推理与评价，退出码为 0；新入口与原基线的最大 patch 分数差为 0。
- 完整实验已由 `launch.sh` 启动，启动 PID 为 `3834902`；确认开始处理 candle、1-shot、seed 0。
- 日志：`full_v1.log`；结果：`runs/full_v1/`，均位于上述实验目录。PID 仅为启动时记录。
- 启动后不持续监控，不将单类别或 smoke 数值作为完整性能结论。
