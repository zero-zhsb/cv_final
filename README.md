# CV Final · Few-Shot Industrial Visual Anomaly Detection

冻结 DINOv2 ViT-S/14 的少样本工业异常检测项目，包含课程 Part 1、官方 Part 2、完整 Part 3 改进及消融、外部方法对照与产品图推理。

[实验和报告材料索引](docs/report_evidence.md) · [环境、数据与权重](docs/21_final_reproduction.md) · [课程要求](docs/01_course_requirements.md) · [数据与评价协议](docs/04_experiment_protocol.md)

## 最终方法与结果

最终方案为 **448+672 对齐多尺度＋局部子空间＋密度校正＋保留峰值传播＋2×2 图像评分**。主干权重冻结；只使用指定 K 张正常参考图拟合记忆库和统计量。每配置的 20 张独立正常训练图只校准 OK/NG 阈值。

下表为课程 VisA 六类等权平均，再汇总三个参考 seed 的均值 ± 总体标准差。每种方法覆盖 1/2/4/8-shot，共 72 个类别/shot/seed 配置。

| Shot | 官方 Part 2 Image AUROC | 最终方法 Image AUROC | 官方 Part 2 Pixel AUROC | 最终方法 Pixel AUROC |
|---|---:|---:|---:|---:|
| 1 | 94.608 ± 0.839% | 96.873 ± 0.419% | 97.763 ± 0.061% | 98.407 ± 0.061% |
| 2 | 95.325 ± 0.464% | 97.122 ± 0.246% | 97.925 ± 0.066% | 98.482 ± 0.083% |
| 4 | 96.152 ± 0.401% | 97.439 ± 0.117% | 98.093 ± 0.026% | 98.553 ± 0.032% |
| 8 | 96.616 ± 0.570% | 97.429 ± 0.131% | 98.208 ± 0.020% | 98.593 ± 0.012% |

2×2 只改变图像评分，不改变像素异常图。类别间存在取舍，最终方法没有在每个类别或每个 seed 上都胜出。逐类结果、校准误报/漏检率、消融和配对区间见 [完整补测](docs/33_report_experiment_completion.md) 与 [结果目录](results/tables/report_completion)。

同一课程协议下，SubspaceAD-G 的 1/2/4/8-shot 结果和 SubspaceAD-S 的 1-shot 结果均已保留。G 使用更大骨干及不同输入/特征层，不作为同特征的模块消融；课程六类结果不能直接当作论文完整数据集成绩。[外部对照](results/tables/subspacead_g_few_shot/README.md) · [S 权重与协议核验](docs/27_subspacead_small_one_shot.md)

## 运行产品图推理

按复现手册准备固定版本依赖、第三方代码和权重后，在仓库根目录运行：

```bash
python scripts/inspect_product.py \
  --method fusion448_672_joint_density_peak_2x2 \
  --category cashew --shot 8 --seed 0 \
  --data-root /path/to/VisA_pytorch/1cls \
  --image /path/to/product.JPG --device cuda:0 \
  --output runs/product_final
```

输出包括连续图像分数、正常校准阈值、OK/NG、原尺寸热图及叠图。CPU 可用 `--device cpu`，采用精确 FAISS 搜索；最终模式的纯 CPU 端到端性能尚未单独测量。原 `template`、`part2_448`、多尺度、OAS 和各正常统计模式保持可运行。

[最新实际入口输出](results/tables/report_completion/qualitative/cli_demo) · [五个困难案例](results/tables/report_completion/qualitative/cases.json) · [完整同会话效率](results/tables/report_completion/efficiency/summary.json)

本地网页 `scripts/serve_demo.py` 仍是早期 Part 1 实时推理与 Part 2 历史回放界面，尚未接入最终方法。最新方法使用上述 CLI；目前未提供公开项目展示页。

## 方法与实验目录

| 范围 | 文档与数据 |
|---|---|
| Part 1：RGB 最近模板 | [方法与完整结果](docs/13_member_a_full_results.md) · [72 配置](results/tables/part1_full) |
| Part 2：官方 AnomalyDINO，448、agnostic | [复现说明](docs/10_part2_results.md) · [四-shot 主表](results/tables/part2_gpu_overall_by_shot.csv) |
| Part 3：多尺度及分辨率控制 | [448 / 672 / 对齐融合](docs/19_part3_multiscale_results.md) |
| 局部子空间与密度校正 | [模块定义与入口](docs/29_local_statistics.md) |
| 保留峰值传播与局部评分 | [传播对照](docs/31_joint_extensions.md) · [2×2 对照](docs/32_peak_local_pooling.md) |
| 最终完整补测 | [协议和完成记录](docs/33_report_experiment_completion.md) · [72 配置、720 条方法记录](results/tables/report_completion/accuracy/completed.json) |
| SubspaceAD-S/G 外部对照 | [G：1-shot](docs/26_subspacead_one_shot.md) · [G：2/4/8-shot](results/tables/subspacead_g_few_shot) · [S：1-shot](docs/27_subspacead_small_one_shot.md) |
| 其他探索 | [OAS](docs/25_multiscale_oas.md) · [加法融合](docs/30_additive_local_score.md) · [邻域重排](docs/28_neighborhood_rerank.md) · [局部池化](results/tables/local_patch_pooling) · [软抑制](docs/31_soft_attenuation.md) · [ANoCo](docs/32_anoco_study.md) |
| 大型原始产物与来源 | [素材索引和 Release 下载](docs/report_evidence.md) · [依赖来源](docs/07_sources_and_adaptations.md) |
| 仓库完整性与接口核验 | [整合范围与验证](docs/34_repository_index.md) |

最终矩阵固定比较五种异常图 × 两种图像评分，包含效果较差的对照。原始测量和版本哈希保留；探索变体不替换官方 Part 2。SubspaceAD 运行入口 `scripts/run_subspacead.py` 保留 `--backbone small` 的 1-shot 路径及默认 giant 的 `--shot 1/2/4/8` 路径。

## 报告和提交材料状态

[CVPR 报告 PDF](report/AIAA3201_Report.pdf) 与 [源稿](report/main.tex) 已覆盖当前完整方法、四种 shot 主结果和逐类结果、受控消融、SubspaceAD-S/G 对照、五个困难案例及效率。**正文 8 页，参考文献 1 页**；构建方式和数据来源见 [报告说明](report/README.md)。

当前方法有 **57 秒、1080p、英文字幕**的真实推理演示，包含正常通过、缺陷检出和漏检，见 [演示与打包说明](demo/current_demo.md) 及 [代表输出](demo/examples/current)。可用 `python scripts/package_current_demo.py --output deliverables/new_demo_export` 重建 `anomaly_demo.zip`。视频和 ZIP 不纳入 Git。

历史演示、期中 PPT 和早期计划见 [归档索引](archive/README.md)；Part 1、Part 2 及报告所需源代码和实测数据仍保留。

## 目录与检查

```text
configs/       固定方法与实验设置
manifests/     正常参考、校准和测试名单
requirements/  项目依赖
src/           模板、冻结特征、正常统计及评分模块
scripts/       推理、评价、统计、效率与导出工具
results/       逐配置指标、预测、校准和精选可视化
docs/          协议、方法、来源与实验索引
report/        CVPR 源稿、现有 PDF 和配图
demo/          演示说明及代表输出
archive/       历史展示材料
tests/         数值、几何、数据隔离与接口检查
```

```bash
python scripts/check_environment.py
python -m unittest discover -s tests -v
```

大型数据、模型权重、第三方仓库和完整浮点图按复现手册准备，不直接提交到 Git。第三方来源：[AnomalyDINO](https://github.com/dammsi/AnomalyDINO)、[VisA](https://github.com/amazon-science/spot-diff)、[DINOv2](https://github.com/facebookresearch/dinov2)、[SubspaceAD](https://github.com/CLendering/SubspaceAD)。借鉴方法与数据许可保留在对应文档中。
