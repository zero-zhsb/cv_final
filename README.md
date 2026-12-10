# CV Final · Few-Shot Industrial Visual Anomaly Detection

**最终交付代码。** [CVPR 报告](report/AIAA3201_Report.pdf) · [环境、数据与权重复现](docs/21_final_reproduction.md) · [可运行 demo 与打包](demo/final_demo.md) · [多尺度完整结果](docs/19_part3_multiscale_results.md)

**可选 OAS 定位模块。** 在原多尺度融合上拟合正常参考特征的自动收缩协方差。8-shot 像素 AUROC **98.30% → 98.63%**，图像 AUROC **97.19% → 97.08%**，存在检测/定位取舍；原融合仍作为默认对照。见 [方法、完整结果与复现](docs/25_multiscale_oas.md)。

**子空间＋密度校正评分。** 在同一冻结 ViT-S/14 多尺度特征上，组合评分的 1-shot 图像/像素 AUROC 为 **95.83% / 98.37%**，8-shot 为 **97.39% / 98.57%**。已完成六类、三个 seed 的 1/8-shot 对照，新增独立模块、单图推理入口及原始结果；未验证 2/4-shot，也未更新既有报告。见 [方法、对照与运行命令](docs/29_local_statistics.md)。

实际单图推理入口 `scripts/inspect_product.py` 接受新产品图，使用选定的正常参考图和另留的 20 张正常校准图输出分数、OK/NG 和原图尺寸热图。仓库中的 [代表输出](demo/examples/final) 来自服务器重新执行四种方法，覆盖正常通过、融合检出与持续漏检。环境、数据与权重的固定版本见 [复现手册](docs/21_final_reproduction.md)。

**Part 3 的多尺度实验已完成。** 448+672 特征融合使四种 shot 的图像 AUROC 比原 Part 2 高 **0.58–1.11 个百分点**，8-shot 从 **96.62% 提到 97.19%**。在原三个尺度变体中，单尺度 672 的整体像素 AUROC 最高。8-shot 下，融合在相同约 4.33% 的正常图误报率下，将小缺陷漏检率从 **29.36% 降到 25.75%**，最新共享 RTX A6000 同会话补测中，推理用时由 76.01 增至 201.93 ms/图。[全量结果与困难案例](docs/19_part3_multiscale_results.md) · [效率补测](docs/26_report_efficiency.md) · [复现](docs/18_part3_multiscale_protocol.md)

**Part 3 前期探索。** 448 输入下融合第 6、12 层带来 **0.19–0.28 个百分点**的图像 AUROC 增益，像素定位改善有限。这组消融用于解释后续图像尺度实验的动机。[多层结果](docs/15_part3_results.md)

### 8-shot 主结果

| 方法 | 图像 AUROC | 像素 AUROC |
|---|---:|---:|
| Part 1 RGB 模板差分 | 60.80 ± 0.32% | 76.91 ± 0.33% |
| Part 2 AnomalyDINO 448 | 96.62 ± 0.57% | 98.21 ± 0.02% |
| 单尺度 672 | 96.82 ± 0.46% | 98.41 ± 0.03% |
| Part 3 对齐融合 448+672 | **97.19 ± 0.39%** | 98.30 ± 0.03% |
| 探索性融合 + OAS | 97.08 ± 0.38% | **98.63 ± 0.001%** |

以六类等权平均，再汇总三个参考 seed 的均值与总体标准差。每种方法覆盖 72 组配置。Part 3 的主要检测结论来自 448+672；OAS 作为探索性定位对照。8-shot 小缺陷漏检率降低 3.62 个百分点是点估计，图像配对的 95% 区间为 −10.45 至 +2.06 个百分点。

五种方法都已从干净源码副本复跑 cashew / 8-shot / seed 0 的全部 150 张图，图像和像素 AUROC 与已发布表一致。[复现命令及核验](docs/21_final_reproduction.md#从公开版本复跑一个完整配置)

## 当前状态

`main` 已整合双方的 Part 1、Part 2、Part 3 和 OAS。正式实验、单图推理、演示打包与公开源码复跑记录均已提供。报告已署名 Shuhan Shen、Zihan Zhang，补齐五方法效率与定性比较；报告和演示 ZIP 已生成，Canvas 上传由组员完成。

Part 1、Part 2 的源码、工具、早期和正式实验结果均保留在原目录。期中 PPT、视频素材、初期计划和旧演示说明集中在[历史归档](archive/README.md)。历史文件中的待办对应记录当时的阶段。

## 从哪里开始

| 文档 | 用途 |
|---|---|
| [复现手册](docs/21_final_reproduction.md) | 环境、数据、权重与五种方法的公开源码复跑 |
| [演示入口](demo/README.md) | 新产品图推理、代表输出和视频 ZIP 打包 |
| [课程要求](docs/01_course_requirements.md) | 必做内容、指标和最终交付要求 |
| [实验协议](docs/04_experiment_protocol.md) | 参考图、校准、评价、计时和输出格式 |
| [Part 1 全量结果](docs/13_member_a_full_results.md) | 模板差分的 72 配置与两方法比较 |
| [Part 2 结果](docs/10_part2_results.md) | 官方方法适配、全量指标与错误分析 |
| [多层消融](docs/15_part3_results.md) | 第 6/12 层特征对照 |
| [多尺度结果](docs/19_part3_multiscale_results.md) | 448、672、融合及小缺陷分析 |
| [报告效率补测](docs/26_report_efficiency.md) | 五方法同会话延迟、建库、显存与测量范围 |
| [OAS 模块](docs/25_multiscale_oas.md) | 度量改进、完整结果和检测/定位取舍 |
| [子空间与密度校正](docs/29_local_statistics.md) | 三种评分、1/8-shot 对照和新图推理 |
| [保留峰值的空间传播](docs/31_joint_extensions.md) | 在多尺度＋子空间＋密度校正上叠加传播，完整 1/8-shot 对照 |
| [来源记录](docs/07_sources_and_adaptations.md) | 数据、预训练模型、代码及适配来源 |
| [历史归档](archive/README.md) | 期中材料、初期计划和对应生成工具 |

## 目录

```text
configs/             课程设置与方法配置
manifests/           校准图、参考图、测试图名单（可提交 JSON）
requirements/        本项目轻量依赖；模型环境另外配置
scripts/             数据名单、批量推理、评价、单图演示和打包
src/                 RGB 模板、冻结特征与多尺度匹配
demo/                实测代表输出和演示说明
results/             可提交的指标表与精选可视化
docs/                详细操作文档
archive/             期中展示、初期计划与旧演示说明
report/              CVPR 报告、LaTeX 源稿和配图
tests/               数据隔离、Part 2 数值、异常图与评价检查
.github/             Issue 和 PR 模板
```

## 现在可以运行的工具

以下命令在本仓库根目录运行，Python 3.10+；名单工具仅使用标准库。

```bash
python scripts/check_environment.py
python -m unittest discover -s tests -p test_prepare_manifests.py -v
python scripts/prepare_manifests.py --help
```

真实数据准备好后：

```bash
python scripts/prepare_manifests.py --data-root /srv/cv-final/data/VisA_pytorch/1cls --output manifests/visa_1cls.json
```

服务器实际路径由你们确定。不要把绝对路径写入共享配置；在运行时传入。模型命令、固定版本和数据路径见[复现手册](docs/21_final_reproduction.md)。

## 贡献

成员 A：数据、Part 1、公共评估、演示与对应文档。成员 B：模型环境、Part 2、实验汇总、效率测试与对应文档。双方共同核对协议、复现和讲解。真实姓名与工作记录由本人在 PR 中填写。

官方资源：[AnomalyDINO](https://github.com/dammsi/AnomalyDINO)、[VisA / spot-diff](https://github.com/amazon-science/spot-diff)、[DINOv2](https://github.com/facebookresearch/dinov2)。第三方代码需保留许可证与来源。

## 运行入口

统一单图检测使用 `scripts/inspect_product.py`。Part 1、Part 2 和多尺度全量实验分别使用 `scripts/run_part1.py`、`scripts/run_part2.py`、`scripts/run_part3.py`；OAS 使用 `scripts/run_oas.py`。原有模板矩阵、单图接口和严格评估工具仍可使用。

详细参数和已核验命令见[复现手册](docs/21_final_reproduction.md)。数据集、第三方代码与权重按手册准备，完整浮点异常图保存在服务器运行目录。
