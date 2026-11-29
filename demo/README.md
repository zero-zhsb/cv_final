# 最终产品检测演示

[演示说明与打包命令](final_demo.md)包含真实产品图推理、代表输出和 `anomaly_demo.zip` 的生成步骤。

运行 [inspect_product.py](../scripts/inspect_product.py) 可选择模板差分、AnomalyDINO 448、单尺度 672、多尺度融合或 OAS。输出包含图像分数、正常图校准阈值、OK/NG、原图尺寸热图和叠加图。

[代表输出](examples/final)由服务器实际执行四种原始对照方法生成，覆盖正常通过、融合检出和持续漏检。现有视频使用这四种方法；可选 OAS 入口和结果见 [OAS 说明](../docs/25_multiscale_oas.md)。

[复现手册](../docs/21_final_reproduction.md)列出环境、数据、第三方代码和权重的固定版本。脚本接受新产品图片，推理时只使用选定的正常参考图和 20 张正常校准图。

早期里程碑演示、保存结果回放和期中资料已移至[历史归档](../archive/README.md)。
