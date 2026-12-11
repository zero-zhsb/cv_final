# CVPR 格式报告

当前 PDF 和正文仍为多尺度/OAS 版本，尚未写入新的子空间、密度校正、峰值传播与 2×2 最终方案。最新实验及外部对照以 [材料索引](../docs/report_evidence.md) 为准；下文描述现有 PDF 的内容和构建方式。

[最终报告](AIAA3201_Report.pdf)；作者按英文姓名首字母排序：**Shuhan Shen、Zihan Zhang**。正文 7 页，参考文献另页。内容覆盖 Part 1 模板差分、Part 2 冻结 AnomalyDINO、Part 3 对齐多尺度、OAS、定量/定性比较、消融、五个困难案例与五方法效率补测。

`main.tex` 和 `references.bib` 是可编辑源稿。使用 [CVPR 官方 author kit](https://github.com/cvpr-org/author-kit) 的提交 `a2369342011145be8c85e5ad21a9b61f9fa53473`。保留 author kit 在独立目录。从本目录用 Tectonic 构建。

```bash
tectonic -Z "search-path=/path/to/author-kit" main.tex
```

将输出 `main.pdf` 复制为 `AIAA3201_Report.pdf`。若使用 TeX Live，令 `TEXINPUTS` 和 `BSTINPUTS` 包含该目录，再以 `latexmk -pdf main.tex` 编译。源稿显式设置 T1 字体编码，避免 Windows Tectonic 的 TU 编码导致正文字体回退；保留官方字号、纸张、双栏和版心。

从项目根目录再生成数值表和配图：

```bash
python scripts/build_report_tables.py
python scripts/build_report_plots.py --diagnostics runs/report_efficiency/qualitative
```

数值表从逐配置结果自动汇总：每方法 72 配置，先对六类等权平均，再汇总三 seed 的均值和总体标准差。[补测协议](../docs/26_report_efficiency.md) 说明效率范围与原始诊断图生成方法。未提供 `--diagnostics` 时仅重画流水线与曲线，保留已提交的诊断图。

图 2 分别标注模板和 DINO 的原始色标；图 4 的三个尺度使用相同色标；图 5 的五个案例使用相同色标。ROI 标记将细节对应回原图，正常样本的空 GT 明确注明。VisA 原图、标注、叠图和裁剪署名 Zou 等人并注明 CC BY 4.0 许可。所有精度数字来自既有全量结果，新增补测用于效率与匹配诊断图。
