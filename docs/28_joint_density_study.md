# 联合子空间与密度校正组合实验

## 固定假设与对照

前一轮在六类、1/8-shot、三 seed 的结果中，最近邻＋局部子空间与密度校正各自提高了两个 AUROC 的平均值。本轮只检验两者组合是否互补，不调整主干、尺度、聚类、PCA 或融合权重。数据仍属于已用于开发的测试集，结果是探索性证据。

四组比较：原融合、仅联合子空间、仅密度校正、两者组合。前三组继承前一轮完全相同配置的已验证结果，不宣称重新独立测量。组合分数定义为：

```text
b = normal nearest-neighbor cosine distance
e = minimum local PCA reconstruction residual energy
r = normal RMS radius of the query's feature cluster, lower-bounded by 0.01
old_joint = sqrt(b * e / 2)
old_density = b / r
new_joint_density = sqrt((b / r) * e / 2)
                  = old_joint * sqrt(old_density / b)
```

`b=0` 时分数为零；所有背景 patch 保持零。图像分数仍为最高 1% patch 的平均值；像素评价仍使用原尺寸热图、Gaussian sigma=4、正常图空掩码和精确连续分数 AUROC。1-shot 和 8-shot 各自对六类等权汇总，再求三个 seed 的均值和总体标准差，不混合 shot。

## 复用与隔离

- 测试组合分数从前一轮保存的 float32 patch 图代数计算，避免再次提取测试特征。保存新组合 patch 图与逐图分数。
- 校准图未保存 patch 图，所以重新从 K 张正常参考图拟合原统计模型，并重新评分 20 张正常校准图。模型仅拟合正常参考，不将校准图或测试图用于拟合。
- 校准时同时重算三个对照的图像分数，与原记录逐项比较，最大绝对差不得超过 `2e-6`；不一致立即停止。
- 检查旧运行已完整完成 36 配置、脚本和全部 src 文件哈希、权重哈希及 manifest 身份；每配置再核对缓存图与 manifest 的逐图顺序。
- 通过独立输出目录和文件锁避免覆盖旧结果。完整批次为 36 配置 × 4 方法，共 144 个比较结果，其中 36 个是新增组合结果。

## 入口

```bash
python scripts/run_joint_density.py \
  --source-run /path/to/frozen_bf/runs/full_v1 \
  --output runs/joint_density_v1 \
  --data-root /path/to/VisA_pytorch/1cls \
  --upstream /path/to/AnomalyDINO --dinov2 /path/to/dinov2 \
  --weights /path/to/dinov2_vits14_pretrain.pth
```

加 `--smoke` 时仅处理 cashew/1-shot/seed0 的正常、异常各一图；仍检查 20 张正常校准分数的一致性。smoke 不用于选择权重或判断改进性能。完成后自动生成全部配置记录和分 shot 汇总，不根据测试结果修改参数。

服务器工作目录沿用 `/data/disk1/scratch/zzhang657/cv_frozen_bf_20261209`；新输出 `runs/joint_density_v1`，日志 `joint_full.log`，旧输出 `runs/full_v1` 保留。所有权重冻结，报告和 main 不变。

2026-12-10 工程验证：代数公式与直接计算一致，背景零值处理和单位密度恒等性通过；服务器 cashew/1-shot/seed0 的 smoke 完成，20 张正常校准图的三个原组件分数最大差为 **0.0**。正式任务在该验证后启动，由 `joint_full.pid` 记录 PID，完成时自动生成 1-shot/8-shot 分开的四组汇总。
