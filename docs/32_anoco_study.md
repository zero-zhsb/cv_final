# ANoCo-inspired score on frozen fusion features

This exploratory one-shot study compares the published 1-NN fusion with two scoring rules that share the same feature extraction and exact five-neighbor search. The first takes the mean cosine distance to those five patches. The second uses the anchored update and drift score of Seo et al., Eqs. (1), (9), and (10). We set the anchor weight to 1 as in their sensitivity analysis. [ANoCo, CVPR 2026](https://arxiv.org/html/2605.28428v1)

The graph variant starts with the five strongest query matches and retains a consecutive prefix consistent with the nearest reference anchor, using the anchor's query similarity as the agreement threshold. The anchor itself is always retained. The frozen fusion descriptors have unit norm, so the norm compatibility factor is one. Edge affinities are clipped to nonnegative values. We reuse the original reference rotations, 672-grid foreground mask, top-1% image aggregation, normal calibration set and original-size pixel evaluation. The paper's complete method uses a different encoder, a larger neighbor search for the prefix, additional augmentations and max pooling. This experiment evaluates the scoring adaptation.

The primary outcome is six-category macro image AUROC across the three existing reference sets. We also report exact pixel AUROC, image decision rates at the independent normal calibration thresholds, and overall and tiny-defect miss rates under the previous 5% per-configuration empirical test false-alarm cap. The summary includes paired tiny-defect bootstrap intervals for both comparisons.

~~~bash
python scripts/run_anoco_study.py \
  --data-root "$VISA_1CLS" --allow-image-root "$VISA_ORIGINAL_ROOT" \
  --upstream third_party/AnomalyDINO --dinov2-repo third_party/dinov2 \
  --weights weights/dinov2_vits14_pretrain.pth \
  --fusion-run runs/part3_fusion448_672_v1 --output runs/anoco_one_shot
~~~

The smoke option uses one normal image and one tiny-defect image from cashew. The full run writes per-configuration scores and raw maps, followed by summary.json.
