# 子空间、密度校正与峰值传播上的局部 2×2 图像评分

## 方法与评价范围

在冻结 ViT-S/14、448+672 多尺度、子空间与密度校正的基础上，分别对有/无峰值传播的 patch 异常图比较两种图像评分：原来的最高 1% 均值，以及所有相邻 2×2 窗口均值中的最大值。固定采用队友已使用的 2×2 规则，不扫描窗口大小。

本实验复用已完成研究保存的原始 patch 图，不提取新特征，不修改异常图。Pixel AUROC 沿用对应异常图的已测值，未重新做像素评价。每幅图先验证保存的 patch 图能重建原 top-1% 分数，误差容差为 2e-6。

完整范围为六类、1/8-shot、三个 seed，共 36 个配置、四组方法、144 条方法结果与 23,040 条图像分数记录。所有评价结果均为六类等权，再汇总三个 seed。

## 完整结果

| Shot | 异常图 | 图像评分 | Image AUROC | Pixel AUROC | 漏检率 | 小缺陷漏检率 |
|---|---|---|---:|---:|---:|---:|
| 1 | 子空间＋密度校正 | top-1% | 95.832% | 98.365% | 19.72% | 32.91% |
| 1 | 子空间＋密度校正 | 2×2 | 96.880% | 98.365% | 14.89% | 23.78% |
| 1 | 上述方案＋保留峰值传播 | top-1% | 95.840% | 98.407% | 19.56% | 32.77% |
| 1 | 上述方案＋保留峰值传播 | 2×2 | 96.873% | 98.407% | 14.72% | 23.34% |
| 8 | 子空间＋密度校正 | top-1% | 97.386% | 98.565% | 13.94% | 24.59% |
| 8 | 子空间＋密度校正 | 2×2 | 97.434% | 98.565% | 12.50% | 19.26% |
| 8 | 上述方案＋保留峰值传播 | top-1% | 97.395% | 98.593% | 14.06% | 24.88% |
| 8 | 上述方案＋保留峰值传播 | 2×2 | 97.429% | 98.593% | 12.61% | 19.41% |

漏检率均在每配置经验测试误报率不超过 5% 的评估点计算，全部组平均实际误报率均为 4.33%。小缺陷定义为非空真值掩码且面积不超过原图 0.1%。这些评估阈值不作为部署阈值，不用于模型拟合。

峰值版本叠加 2×2 后，1/8-shot Image AUROC 分别提高 1.033/0.033 个百分点，总体漏检率降低 4.83/1.44 个百分点。2×2 叠加在未使用峰值传播的版本上也有提升；后者的图像指标略高，但像素指标低于峰值版本。8-shot 的图像增益很小，不宣称统计显著性。

方法是在已用于开发的测试集上探索，未进行独立测试集验证。原研究未保存 20 张正常校准图的 patch 图，因此本次不提供新的正常校准阈值、对应部署误报率或漏检率；若接入实际 OK/NG 推理，需按 2×2 评分重新计算这 20 张图的阈值。

## 复现与来源

```bash
python scripts/evaluate_peak_pooling.py \
  --run /path/to/joint_extensions/full_v1 \
  --data-root /path/to/VisA_pytorch/1cls \
  --output runs/peak_local_pooling
```

存在数据符号链接时，按需增加 `--allow-image-root /path/to/approved/source`。运行仅需 NumPy、Pillow、scikit-learn 等 CPU 依赖，无需加载模型。输入为上轮实验的 patch_maps.npz、predictions.csv、completed.json、protocol.json 与 status.json，目录组织保持原样。

- [summary.json](../results/tables/peak_local_pooling/summary.json)：八组完整汇总和三个 seed 的总体标准差。
- [completed.json](../results/tables/peak_local_pooling/completed.json)：144 条逐配置方法结果。
- [predictions.csv](../results/tables/peak_local_pooling/predictions.csv)：逐图配对评分。
- [protocol.json](../results/tables/peak_local_pooling/protocol.json)：脚本哈希、36 份原始异常图及预测文件的哈希、评价范围。
- [status.json](../results/tables/peak_local_pooling/status.json)：完成状态和结果计数。

局部评分测试使用相同的四个高分 patch，分别放在互不相邻的位置和同一个 2×2 窗口中，验证空间集中性会改变图像评分且原异常图不被修改。六项扩展模块测试全部通过。
