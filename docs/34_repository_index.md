# 仓库实验范围与接口核验

## 正式入口

`scripts/inspect_product.py --method fusion448_672_joint_density_peak_2x2` 是最终方法的真实产品图推理入口。它读取 K 张正常参考图建立记忆库与统计，另用 20 张正常训练图校准自己的阈值，输出连续分数、OK/NG、像素热图与叠图。

原 Part 1、官方 Part 2、多尺度、OAS 和各正常统计方法保持独立可用。`scripts/serve_demo.py` 是早期本地网页，只有模板实时推理及已保存 Part 2 结果回放，不代表最终模型的实时网页部署。

## 结果组织

| 位置 | 内容与覆盖范围 |
|---|---|
| `results/tables/report_completion/accuracy` | 最新完整矩阵：六类、四种 shot、三个 seed，720 条方法结果、115,200 条逐图预测及正常校准 |
| `report_completion/statistics` | 原 22 个配对对比，外部 S/G 仅 1-shot |
| `report_completion/statistics_with_g_all_shots` | 新增 G 的 2/4/8-shot 对照，共 25 个配对区间，保留原 22 对比结果作来源记录 |
| `report_completion/efficiency` | 同会话的六方法效率，六类 × 1/8-shot × seed 0 |
| `report_completion/qualitative` | 五个真实困难案例及实际最终 CLI 导出 |
| `subspacead_one_shot`、`subspacead_g_few_shot` | G 的四种 shot、共 72 配置及校准/预测记录 |
| `subspacead_small_one_shot` | S 同骨干 1-shot 对照与权重一致性记录 |
| `local_patch_pooling`、`neighborhood_rerank`、`additive_local_score`、`soft_attenuation`、`anoco` | 已完成的 1-shot 探索和负结果，分别保留协议与代码 |
| `part1_full`、`part2_gpu_*`、`part3_multiscale`、`multiscale_oas` | 原课程基线与尺度/OAS 对照，不被新方法覆盖 |

`docs/report_evidence.md` 汇总最新材料及早期固定提交的可追溯快照，并指向 Release 的大型原始数组。当前正式报告源码/PDF 未在本次仓库整理中改写；旧报告草稿分支未用于覆盖它，最新实验通过表格与协议独立保留。

## 兼容性处理

SubspaceAD 的 S 单样本运行器和 G 多-shot 运行器都保留原数值实现，分别位于 `scripts/_run_subspacead_one_shot.py` 和 `scripts/_run_subspacead_g_few_shot.py`。公共入口 `scripts/run_subspacead.py` 将 `--backbone small` 转发给原 S 实现，将默认 giant/`--backbone giant` 转发给 G 实现。旧来源哈希和实验参数不因统一入口而重写。

加法融合需要的 `component_evidence`、`prepare_query`、`score_components` 辅助接口与最终峰值/2×2 推理同时保留。邻域重排的基类扩展保持官方默认最近邻行为不变。

## 整合验证

- Windows 本地：44 项测试，37 通过、7 项按依赖和平台条件跳过。
- Linux A6000 模型环境，启用 CUDA：48 项测试，47 通过、1 项 CuPy 显式 opt-in 测试跳过。
- 真实 cashew：1/8-shot、正常/异常各一图，最终方法与原实验分数/异常图一致，20 张正常校准分数一致；原 Part 2 重构前后另核验正常/异常各一图。全部六次比较最大差均为 0，见 [核验记录](../results/tables/repository_integration/audit.json)。
- S/G 两种 SubspaceAD 公共 CLI 的帮助入口实际运行通过；原数值运行器按原分支内容保留。
- 最新 G 四-shot 统计使用相同图像/标签身份，与全部三个参考 seed 配对；这些区间不代表对更大骨干的显著胜出，也不校正前期方法选型。
- 最新 README、本页相关索引的本地链接与数据范围检查通过；完整模型权重、原始数据、密钥不纳入 Git。
