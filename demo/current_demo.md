# Product inspection demonstration

The captioned video shows actual inference with the complete method: aligned 448/672 DINOv2 features, local normal subspaces, radius correction, peak-preserving propagation, and maximum-mean 2×2 patch scoring. Backbone weights are frozen. It includes the input image, heatmap, overlay, score, threshold and OK/NG decision.

At 8-shot with reference-set index 0, pipe fryum normal image 006 is accepted (0.0597 < 0.0765), defective pipe fryum 063 is flagged (0.1284 > 0.0765), and defective cashew 074 is missed (0.0641 < 0.0718). The final example illustrates a remaining limitation. Each JSON contains exact values, relative reference paths, calibration count and fitted-model information. The thresholds use 20 separate normal training images excluded from the reference bank and fitted normal statistics.

The video is a 57-second recorded walkthrough with English captions and no audio track. It uses genuine saved CLI predictions rather than a simulated live terminal. `representative_outputs` contains the original PNG/JSON outputs. Image AUROC and pixel AUROC are benchmark ranking metrics; the displayed OK/NG decisions use category-specific calibration thresholds.

## Run on a new image

Prepare VisA, pinned dependencies and local DINOv2 weights following the [repository README](https://github.com/zero-zhsb/cv_final). From the repository root:

```bash
python scripts/inspect_product.py \
  --method fusion448_672_joint_density_peak_2x2 \
  --category pipe_fryum --shot 8 --seed 0 --device cuda:0 \
  --data-root "$VISA_1CLS" --image /path/to/product.jpg \
  --output runs/new_product_inspection
```

For the miss example, use `--category cashew` and `cashew/test/bad/074.JPG`. Use a new output directory for each invocation. Inputs must belong to the specified product category. Ground-truth masks are not needed for inference.

## Rebuild the video and archive

```bash
python scripts/package_current_demo.py --output deliverables/new_demo_export
```

This requires FFmpeg, Pillow and Matplotlib. It reads the versioned prediction outputs under `demo/examples/current`, produces `anomaly_demo.mp4`, and packages the video, representative outputs and this README into `anomaly_demo.zip`. Model weights, raw source code and the full dataset are not included.

VisA images and masks are by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer, ECCV 2022, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Heatmaps and overlays are derived from those inputs. [Dataset source](https://github.com/amazon-science/spot-diff).
