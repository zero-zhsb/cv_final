# 项目源码与分工

- `data/`：A 主负责，共享名单读取、图像/真值与几何变换。
- `part1/`：A 主负责，模板差分、分数和校准；使用共享 reference。
- `part2/`：B 主负责，官方 AnomalyDINO 接入、名单适配、单图推理、预测导出。
- `evaluation/`：A 主负责，B 核对，共用指标、完整性检查和结果格式。
- `part3/`：多层特征消融、448+672 多尺度融合和可选 OAS 度量。

Part 2 适配器与完整矩阵由 B 完成，见 [B 的交接](../docs/10_part2_results.md)。Part 1 的 `TemplateInspector` 已实现，同样提供 `fit_references()` / `predict()`，返回 score、anomaly_map、inference_ms 等。公共评估入口是 `scripts/evaluate.py`，复用 B 的严格指标实现；公共地图格式加载器增加模板图分支，未改变 DINO 图重建语义。

Part 1、Part 2 和 Part 3 的正式实验均已完成。统一单图入口为 [inspect_product.py](../scripts/inspect_product.py)，完整环境和复现命令见[最终复现手册](../docs/21_final_reproduction.md)。期中里程碑和旧回放界面见[历史归档](../archive/README.md)。
