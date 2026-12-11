# Additive local-statistics scoring

This exploratory 1-shot experiment compares the geometric joint score on frozen 448+672 features with an equally weighted sum of its two components. Both scores share the same feature extraction, mask, nearest-neighbor distance, cluster radius and minimum local PCA residual. Image scores use the top 1% mean.

The two components are the density-normalized nearest-neighbor distance and half the minimum local PCA residual. Each additive component is divided by its 95th percentile for foreground patches in the original reference view. To estimate these scales, a temporary bank and PCA model use the seven other rotations of that same reference. The normal scoring models for calibration and test queries use all eight views. The 20 other normal images only set the OK/NG threshold.

The primary outcome is the tiny-defect miss rate at the empirical per-category and per-seed 5% test false-alarm cap. Tiny defects have nonempty masks covering at most 0.1% of the original image. Both methods also report image AUROC, exact original-size pixel AUROC, and false alarms and misses at their independently calibrated deployment thresholds. Score pairs and raw patch grids are saved per configuration. Both arms are recomputed in one pass.

Use the environment and checkpoint pins in [the reproduction guide](21_final_reproduction.md).

~~~bash
python scripts/run_additive_local_score.py \
  --data-root "$VISA_1CLS" --allow-image-root "$VISA_ORIGINAL_ROOT" \
  --upstream third_party/AnomalyDINO --dinov2-repo third_party/dinov2 \
  --weights weights/dinov2_vits14_pretrain.pth --output runs/additive_one_shot
~~~

The runner writes summary.json after all configurations finish. The smoke option uses one normal and one tiny-defect cashew image to verify the scoring and evaluation path.
