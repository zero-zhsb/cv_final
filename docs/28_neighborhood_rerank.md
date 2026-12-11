# One-shot neighborhood reranking

This exploratory experiment reuses the frozen 448+672 fusion, the VisA manifest and all three one-shot reference selections. The query foreground mask, normal reference rotations and top-1% image scoring follow the original fusion. The original 1-NN fusion is the reference for comparison.

For each query patch, exact squared-L2 search finds the five strongest appearance matches in the normal bank. The context descriptor is the L2-normalized sum of the 3×3 patch neighborhood on the same feature grid. The window includes the center and uses only valid positions at image boundaries. Each candidate receives a combined squared distance with 0.75 weight on the central descriptor and 0.25 on context. The smallest combined distance becomes the raw patch score after the same division by two used by the baseline. We fixed these settings before measuring the variant on the test images.

The primary outcome is the six-category macro image AUROC. We also compute exact original-size pixel AUROC and record the operating-point metrics using the 95th percentile of the same held-out normal calibration images. Inspect candle and cashew results alongside the full matrix. The older fusion outputs are available in the [frozen scale study](19_part3_multiscale_results.md).

## Run on Linux

Use the pinned environment, weights and dataset in the [reproduction guide](21_final_reproduction.md).

```bash
python scripts/run_part3.py --variant fusion448_672_neighborhood \
  --data-root "$VISA_1CLS" --allow-image-root "$VISA_ORIGINAL_ROOT" \
  --shots 1 --seeds 0 1 2 --device cuda:0 --knn-backend torch-gpu \
  --map-storage patch --output runs/neighborhood_one_shot
python scripts/evaluate_part2.py --run runs/neighborhood_one_shot \
  --data-root "$VISA_1CLS" --pixel-device cuda:0-positive-keys
python scripts/summarize_part2.py --run runs/neighborhood_one_shot \
  --output runs/neighborhood_one_shot/tables --figures runs/neighborhood_one_shot/figures
```

Omit `--allow-image-root` for prepared datasets without symlinks. The reused summarizer labels its exported CSVs `part2_gpu_*`. They contain the neighborhood reranking variant when the input is this run.
