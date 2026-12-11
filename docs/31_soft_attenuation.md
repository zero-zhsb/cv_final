# Soft attenuation of dominant normal features

This exploratory experiment adapts the appearance branch of Zhu's distributional suppression to our frozen 448+672 aligned fusion. The PCA fit uses the normal reference bank. For each descriptor, subtract half of its centered projection onto the 64 leading PCA directions, then L2 normalize it for exact neighbor search. The PCA rank and attenuation strength follow the paper's fixed values. [Paper, Section 4.2](https://arxiv.org/html/2611.38044v1#S4.SS2)

We use the existing 1-shot references for all six course categories and seeds 0, 1 and 2. Query masking, the top-1% image score, 20-image normal threshold calibration and original-resolution pixel evaluation follow the baseline. The comparison records image and pixel AUROC for original fusion, published OAS and soft attenuation. It also compares soft attenuation and original fusion at the previously fixed empirical test false-alarm cap of 5%. This includes the miss rate on defects that cover at most 0.1% of the image, with 4,000 paired bootstrap resamples. The OAS row comes from the published per-configuration table.

Use the environment and frozen checkpoint from the [reproduction guide](21_final_reproduction.md):

~~~bash
python scripts/run_oas.py --variant soft_attenuation \
  --shots 1 --seeds 0 1 2 --map-storage patch \
  --data-root "$VISA_1CLS" --allow-image-root "$VISA_ORIGINAL_ROOT" \
  --output runs/soft_attenuation_one_shot
python scripts/evaluate_part2.py --run runs/soft_attenuation_one_shot \
  --data-root "$VISA_1CLS" --pixel-device cuda:0-positive-keys
python scripts/summarize_soft_attenuation.py --run runs/soft_attenuation_one_shot \
  --fusion-run runs/part3_fusion448_672_v1 \
  --data-root "$VISA_1CLS" --allow-image-root "$VISA_ORIGINAL_ROOT"
~~~

The last command writes comparison.json next to the run's predictions and evaluated metrics.
