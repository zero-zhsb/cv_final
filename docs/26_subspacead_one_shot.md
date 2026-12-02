# SubspaceAD one-shot external comparison

The primary comparison is image AUROC for the frozen 448+672 fusion against SubspaceAD, using one normal reference per product. The evaluation covers all six course categories, all three existing reference lists, and all 960 test images. We fixed this comparison before measuring SubspaceAD on these images. The fusion method was developed on this course benchmark, so this is a retrospective external-method comparison on familiar categories.

## Results

All 18 configurations completed on the RTX A6000. The three reference sets generated 2,880 paired predictions from 960 distinct test images. Each run used 20 held-out normal images per category for calibration. The six categories have equal weight in these percentages.

| 1-shot metric (%) | Course 448+672 fusion | SubspaceAD |
|---|---:|---:|
| Image AUROC | 95.72 | 96.36 |
| Original-image pixel AUROC | 97.89 | 98.64 |
| False alarms among normal images at the calibrated cutoff | 12.96 | 9.63 |
| Misses among defective images at the calibrated cutoff | 15.11 | 17.28 |

The primary image AUROC difference (fusion minus SubspaceAD) was −0.64 percentage points. Its paired 95% bootstrap interval was [−1.67, +0.30] points. The point estimate favors SubspaceAD. The interval spans zero and leaves the ordering uncertain. At the separately calibrated thresholds the fusion method missed fewer defects and rejected more normal products. The methods operated at different false-alarm rates.

| Product | Fusion image AUROC (%) | SubspaceAD image AUROC (%) | Fusion minus SubspaceAD (pp) |
|---|---:|---:|---:|
| Candle | 92.22 | 94.62 | −2.41 |
| Capsules | 98.60 | 96.80 | +1.80 |
| Cashew | 94.87 | 97.55 | −2.69 |
| Chewing gum | 98.39 | 99.17 | −0.78 |
| Fryum | 97.07 | 96.17 | +0.91 |
| Pipe fryum | 93.15 | 93.84 | −0.69 |

Category deltas use unrounded scores. SubspaceAD averaged 1,370.6 ms per test image and peaked at 24,959 MiB of allocated GPU tensor memory. The prior fusion timing sample measured 171.1 ms and 277 MiB at 1-shot. The two timing sessions covered different samples and timing boundaries. The SubspaceAD implementation retained all official eager attention outputs and ran PCA scoring on the CPU. These measurements describe these implementations on the shared A6000. [Metrics and paired interval](../results/tables/subspacead_one_shot/comparison.json) · [Paired test scores](../results/tables/subspacead_one_shot/paired_scores.csv)

## Compared methods

- Fusion uses frozen DINOv2-S/14, aligns the 448 and 672 patch grids and searches the normal memory bank. Its course results are fixed at commit `931b571`.
- SubspaceAD follows the authors' VisA few-shot configuration at commit `ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7`. The official script specifies a 672-pixel square input, DINOv2-G with registers, mean features from seven layers (-12 through -18), 30 rotation augmentations, and PCA explained variance 0.99. The backbone and preprocessing belong to the respective methods. [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html) · [Official VisA configuration](https://github.com/CLendering/SubspaceAD/blob/ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7/scripts/benchmark_few_shot.sh)

We also ran the authors' entry point on one normal and one defective cashew using the identical reference image. With the upstream default RNG sequence, the image scores differed from the course run by 0.139 and 0.017. Our protocol resets the augmentation RNG immediately before each reference fit so every reference receives the same sequence of rotations. Replaying the official entry point with those same draws reproduced both raw 48×48 patch grids and both image scores exactly. [Default upstream rotation sequence](../results/tables/subspacead_one_shot/upstream_spot_check.json) · [Matched rotation sequence](../results/tables/subspacead_one_shot/upstream_matched_rotations.json)

## Paired evaluation

The course manifest fixes the normal references, test files and ground-truth masks. Each category has 20 extra normal training images reserved exclusively for calibrating its OK/NG threshold. Each method scores exactly the same test files. The primary statistic is the mean of category-level image AUROCs with equal weight per category and reference seed. We also report original-image pixel AUROC, false alarms, and misses. Course pixel AUROC includes normal images and uses continuous anomaly scores without per-image normalization.

For the primary contrast (fusion minus SubspaceAD, in percentage points), resample test images within each category and label, pairing the sampled images across both methods and all three fixed reference sets. Report the point estimate and the percentile interval from 4,000 replicates. This interval describes uncertainty from test images conditional on those six categories and three reference selections. Individual category results are descriptive.

Use the previously published same-session table for fusion timing and disclose the timing protocol for SubspaceAD. A deployment speedup requires matching hardware, timing boundaries and load. [Fusion timing protocol](20_part3_multiscale_efficiency.md)

## Run independently on Linux

Start in this Git checkout with the course's CUDA environment from [the existing reproduction guide](21_final_reproduction.md). Install `transformers==4.56.2` in the experiment environment. The run used a local copy of the official Hugging Face snapshot. [Checkpoint and processor](https://huggingface.co/facebook/dinov2-with-registers-giant/tree/8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb)

```bash
git clone https://github.com/CLendering/SubspaceAD.git third_party/SubspaceAD
git -C third_party/SubspaceAD checkout ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7
hf download facebook/dinov2-with-registers-giant \
  --revision 8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb \
  --include config.json preprocessor_config.json model.safetensors \
  --local-dir weights/subspacead-giant
python scripts/run_subspacead.py --upstream third_party/SubspaceAD \
  --checkpoint weights/subspacead-giant --data-root "$VISA_1CLS" \
  --allow-image-root "$VISA_ORIGINAL_ROOT" --output runs/subspacead_one_shot \
  --seeds 0 1 2 --gpu-memory-fraction 0.72
python scripts/compare_subspacead.py --external-run runs/subspacead_one_shot \
  --fusion-predictions runs/part3_fusion448_672_v1/predictions.csv \
  --output results/tables/subspacead_one_shot/comparison.json
```

The runner verifies the 4.55 GB weights by SHA-256 (`c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051`). For the course data view, set `VISA_ORIGINAL_ROOT` to the directory holding the original images and masks. For a data tree without symlinks, omit `--allow-image-root`. Each completed configuration has a `metrics.json`, a prediction CSV, the 20 calibration scores and raw patch grids. Rerunning the same command resumes from completed configurations. The runner fixes the rotation RNG seed at 42 for every reference. Each query's backbone features are shared across the three reference sets. Each PCA fit and score depends only on that set's normal reference.
