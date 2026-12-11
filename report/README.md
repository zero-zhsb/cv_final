# CVPR 格式报告

[报告 PDF](AIAA3201_Report.pdf) 为 **8 页正文＋1 页参考文献**，作者为 **Shuhan Shen、Zihan Zhang**。报告覆盖 Part 1 模板差分、Part 2 官方冻结特征基线，以及对齐多尺度、局部子空间、正常簇半径校正、保留峰值传播和 2×2 图像评分组成的完整方法。

实验包含四种 shot 的主结果与逐类结果、正常统计及空间评分消融、SubspaceAD-S/G 对照、五个困难案例和同会话效率。Image AUROC 与 Pixel AUROC、正常校准判定和匹配误报率诊断分别说明，类别退步和外部对比的输入/骨干差异保留在分析中。

## 编译

`main.tex`、`references.bib` 和 `tables/final_*.tex` 为源稿。使用 [CVPR 官方 author kit](https://github.com/cvpr-org/author-kit) 的提交 `a2369342011145be8c85e5ad21a9b61f9fa53473`。在独立目录保存 author kit，从本目录构建：

```bash
tectonic -Z "search-path=/path/to/author-kit" main.tex
```

将生成的 `main.pdf` 复制为 `AIAA3201_Report.pdf`。TeX Live 可将 author kit 加入 `TEXINPUTS`、`BSTINPUTS`，再执行 `latexmk -pdf main.tex`。源稿使用官方字号、纸张、双栏和版心；T1 字体编码保证 Windows Tectonic 正确使用正文字体。

## 数据与图表

从项目根目录运行：

```bash
python scripts/build_final_report_assets.py
```

该脚本读取已提交的逐配置记录，生成当前报告的主表、模块表、外部对比、逐类别表、效率表和矢量图。完整结果与数据来源见 [材料索引](../docs/report_evidence.md)。主表先对六类等权平均，再汇总三个参考集合的均值与总体标准差。

五案例拼图已随报告提交。重绘该图需要在 `tmp/final_report_assets` 放置对应原图及原尺寸浮点图；文件为 `{category}.jpg` 与 `{category}_maps.npz`，后者包含 `part2`、`joint`、`final`、`truth` 数组。裁剪坐标来自 [案例记录](../results/tables/report_completion/qualitative/cases.json)。未提供原始图像时，脚本保留已提交拼图。各方法色标在五个案例间固定；最后两列使用相同异常图和不同图像评分。VisA 原图、标注及裁剪署名 Zou 等人，并遵循 CC BY 4.0 许可。

[当前方法演示与复现](../demo/current_demo.md) 包含正常通过、缺陷检出及漏检三种真实单图输出。
