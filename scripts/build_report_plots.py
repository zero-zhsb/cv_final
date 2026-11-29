"""Build the CVPR report figures from the audited result tables."""
import csv
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report/figures"
TABLES = ROOT / "results/tables"
PALETTE = {"Template": "#6B7280", "448": "#1F5A99", "672": "#C26213", "448+672": "#00786E"}


def read(name):
    with (TABLES / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.65))
    ax.set(xlim=(0, 10), ylim=(0, 2.8))
    ax.axis("off")

    def box(x, y, w, h, label, border, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                   facecolor=fill, edgecolor=border, linewidth=1))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.8, color="#142132")

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#495970"})

    box(.09, 1.07, 1.15, .65, "Product or\nreference", "#6B7280", "#F2F5F8")
    box(1.65, 1.84, 1.42, .54, "448 / block 12", PALETTE["448"], "#EAF3FE")
    box(1.65, .40, 1.42, .54, "672 / block 12", PALETTE["672"], "#FFF2E4")
    box(3.46, 1.84, 1.35, .54, "Align to the\n672 grid", PALETTE["448"], "#EAF3FE")
    box(5.18, 1.07, 1.26, .65, "Unit vectors\nEqual weights", PALETTE["448+672"], "#E4F5F1")
    box(6.85, 1.07, 1.23, .65, "Exact nearest\nnormal patch", PALETTE["448+672"], "#E4F5F1")
    box(8.50, 1.07, 1.38, .65, "Score / OK–NG\nand heatmap", "#6B7280", "#F2F5F8")
    box(4.08, .23, 1.12, .48, "PCA mask\n(test only)", PALETTE["672"], "#FFF2E4")
    for start, end in [((1.27, 1.52), (1.60, 2.06)), ((1.27, 1.27), (1.60, .72)),
                       ((3.11, 2.12), (3.41, 2.12)), ((4.86, 2.10), (5.27, 1.76)),
                       ((3.11, .79), (5.12, 1.24)), ((3.11, .53), (4.02, .47)),
                       ((5.25, .47), (6.96, 1.03)), ((6.49, 1.41), (6.80, 1.41)),
                       ((8.12, 1.41), (8.45, 1.41))]:
        arrow(start, end)
    ax.text(2.37, 2.66, "Same frozen DINOv2 ViT-S/14 at both scales",
            ha="center", fontsize=9, color="#142132")
    ax.text(6.93, .27, "References build the joint patch bank", ha="center", fontsize=8, color="#495970")
    fig.savefig(OUTPUT / "pipeline.pdf", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def metrics():
    rows = read("part3_multiscale/overall_by_shot.csv")
    pairs = {"448": "part2_448", "672": "scale672", "448+672": "fusion448_672"}
    tiny = read("part3_multiscale/tiny_defects_by_shot.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.65), layout="constrained")
    labels = ["Image AUROC (%)", "Pixel AUROC (%)", "Small-defect miss rate (%)"]
    for label, key in pairs.items():
        selected = [r for r in rows if r["variant"] == key]
        for ax, name in zip(axes[:2], ("image_auroc", "pixel_auroc")):
            ax.errorbar([int(r["shot"]) for r in selected],
                        [100 * float(r[name + "_mean"]) for r in selected],
                        yerr=[100 * float(r[name + "_std_ddof0"]) for r in selected],
                        color=PALETTE[label], marker="o", ms=3, capsize=2.5, label=label)
        selected = [r for r in tiny if r["variant"] == key]
        axes[2].plot([int(r["shot"]) for r in selected],
                     [100 * float(r["tiny_fnr_at_test_fpr_cap"]) for r in selected],
                     color=PALETTE[label], marker="o", ms=3, label=label)
    for ax, label in zip(axes, labels):
        ax.set(ylabel=label, xlabel="Normal references", xticks=[1, 2, 4, 8])
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.23)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(OUTPUT / "metrics.pdf")
    plt.close(fig)


def diagnostics(folder):
    """Plot original-resolution measured maps with linked GT detail regions."""
    def load(category, name, method):
        base = folder/category/name
        image = np.asarray(Image.open(base/'image.jpg').convert('RGB'))
        mask = np.asarray(Image.open(base/'mask.png').convert('L')) > 0
        with np.load(base/(method+'.npz')) as data:
            heat = data['anomaly_map']
        metadata = json.loads((base/(method+'.json')).read_text())
        assert heat.shape == mask.shape == image.shape[:2]
        return image, mask, heat, metadata

    def bounds(mask, heat):
        if mask.any():
            yy, xx = np.where(mask)
            x0, x1, y0, y1 = xx.min(), xx.max()+1, yy.min(), yy.max()+1
        else:
            y, x = np.unravel_index(np.argmax(heat), heat.shape)
            x0, x1, y0, y1 = x-45, x+46, y-45, y+46
        padding = max(18, int(max(x1-x0, y1-y0)*.25))
        return max(0, x0-padding), min(mask.shape[1], x1+padding), max(0, y0-padding), min(mask.shape[0], y1+padding)

    image, mask, template, a = load('cashew', '044', 'template')
    _, _, dino, b = load('cashew', '044', 'part2_448')
    x0, x1, y0, y1 = bounds(mask, dino)
    fig, axes = plt.subplots(1, 4, figsize=(7, 2.1), layout='constrained')
    axes[0].imshow(image)
    axes[0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='#00a9b1', linewidth=1))
    axes[0].set_title('Cashew 044', fontsize=9)
    axes[1].imshow(image[y0:y1, x0:x1])
    axes[1].contour(mask[y0:y1, x0:x1], levels=[.5], colors=['#00a9b1'], linewidths=1)
    axes[1].set_title('GT detail', fontsize=9)
    for ax, heat, record, name in [(axes[2], template, a, 'RGB template'), (axes[3], dino, b, 'AnomalyDINO 448')]:
        shown = ax.imshow(heat, cmap='inferno', vmin=0, vmax=float(heat.max()))
        ax.contour(mask, levels=[.5], colors=['#00ccd5'], linewidths=.7)
        ax.set_title(name+'\n'+f"{record['score']:.4f} / {record['threshold']:.4f}: {record['decision']}", fontsize=7.5)
        bar = fig.colorbar(shown, ax=ax, orientation='horizontal', fraction=.08, pad=.03)
        bar.ax.tick_params(labelsize=7)
    for ax in axes:
        ax.axis('off')
    fig.savefig(OUTPUT/'template_comparison.png', dpi=300, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)

    cases = [('pipe_fryum', '400', 'Pipe fryum 400'), ('chewinggum', '467', 'Chewinggum 467'),
             ('candle', '0427', 'Candle 0427'), ('capsules', '066', 'Capsules 066'),
             ('cashew', '071', 'Cashew 071')]
    data = [(load(c, n, 'fusion448_672'), title) for c, n, title in cases]
    vmax = max(float(d[0][2].max()) for d in data)
    fig = plt.figure(figsize=(7, 5.15), layout='constrained')
    grid = fig.add_gridspec(4, 6, width_ratios=[1, 1, 1, 1, 1, .04])
    records = []
    for column, ((image, mask, heat, record), title) in enumerate(data):
        normal = not mask.any()
        assert record['decision'] == ('NG' if normal else 'OK'), record
        x0, x1, y0, y1 = bounds(mask, heat)
        axes = [fig.add_subplot(grid[row, column]) for row in range(4)]
        axes[0].imshow(image)
        axes[0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='#00bfc8', linewidth=.8))
        axes[0].set_title(title+'\n'+('False alarm' if normal else 'Miss'), fontsize=8)
        axes[1].imshow(mask, cmap='gray', vmin=0, vmax=1)
        if normal:
            axes[1].text(.5, .5, 'Normal\n(no defect)', transform=axes[1].transAxes,
                         color='white', ha='center', va='center', fontsize=8)
        shown = axes[2].imshow(heat, cmap='inferno', vmin=0, vmax=vmax)
        axes[2].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='#00bfc8', linewidth=.8))
        axes[3].imshow(image[y0:y1, x0:x1])
        if not normal:
            axes[3].contour(mask[y0:y1, x0:x1], levels=[.5], colors=['#00bfc8'], linewidths=1)
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        if column == 0:
            for ax, label in zip(axes, ['Product', 'GT mask', 'Fusion', 'ROI detail']):
                ax.set_ylabel(label, fontsize=8)
        records.append(dict(record, roi_xyxy=[int(x0), int(y0), int(x1), int(y1)],
                            gt_pixels=int(mask.sum()), image_pixels=int(mask.size)))
    color_axis = fig.add_subplot(grid[2, 5])
    bar = fig.colorbar(shown, cax=color_axis)
    bar.ax.tick_params(labelsize=7)
    bar.set_label('Raw distance', fontsize=7)
    fig.savefig(OUTPUT/'failure_gallery.png', dpi=300, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)
    provenance = ROOT/'results/figures/report_diagnostics'
    provenance.mkdir(exist_ok=True)
    (provenance/'cases.json').write_text(json.dumps({'source': 'report_efficiency matched diagnostic inference',
        'shot': 8, 'seed': 0, 'raw_vmax': vmax, 'cases': records}, indent=2)+'\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', type=Path, help='Matched diagnostic outputs from benchmark_report.py')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    metrics()
    if args.diagnostics:
        diagnostics(args.diagnostics)
