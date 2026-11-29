# 历史归档

这里保存期中展示、初期计划与旧版演示说明。文件中的待办和结果范围反映记录当时的阶段。当前交付见[项目首页](../README.md)和[复现手册](../docs/21_final_reproduction.md)。

| 目录 | 内容 |
|---|---|
| [presentation](presentation/README.md) | 期中 PPT、讲稿、Q&A、图卡和时间线 |
| [docs](docs/) | 初期分工计划和 Pre 清单 |
| [demo](demo/README.md) | 早期演示和保存分数回放的说明 |
| [scripts](scripts/) | 期中图卡和素材包生成工具 |

Part 1、Part 2 的源码、运行工具、正式及早期结果、单图示例仍保留在原位置。期中 PPT、图卡和数据副本集中在这里，元数据中的源码提交、哈希和服务器运行路径沿用原记录。Markdown 链接和期中工具的仓库路径已随目录迁移更新。

期中工具从仓库根目录执行。旧图卡生成器需要从原服务器提供单图原始数组。可用以下命令检查导出脚本语法。

```bash
node --check archive/scripts/export_midterm_video_from_ppt.mjs
```

最终产品图实时推理和演示包使用 [inspect_product.py](../scripts/inspect_product.py) 与 [package_final_demo.py](../scripts/package_final_demo.py)。
