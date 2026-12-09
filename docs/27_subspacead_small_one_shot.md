# SubspaceAD-S one-shot comparison

We compare our frozen DINOv2-S/14 fusion with SubspaceAD-S on the six VisA course categories. Both methods use the same test images, original masks, three fixed sets of one reference per category, and 20 held-out normal training images per category for OK/NG calibration. The primary metric is image AUROC, averaged equally across categories and reference selections. Pixel AUROC uses the original image dimensions, includes normal images, and uses raw scores without per-image normalization. [Course benchmark and scale controls](19_part3_multiscale_results.md)

SubspaceAD-S uses the authors' ViT-S/14 backbone ablation for VisA. The frozen checkpoint is `facebook/dinov2-small` without register tokens. The input is resized to 448×448. The method averages hidden states `-4,-5`, uses 30 random rotations in each PCA pass, retains 99% of the variance, and averages the top 1% of the smoothed map for image scoring. We fix the augmentation RNG at 42 when fitting each reference, as in our earlier course adaptation. We reuse the upstream extractor, PCA, scoring and map postprocessing. [Official settings](https://github.com/CLendering/SubspaceAD/blob/ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7/scripts/backbone_ablation.sh#L30-L87)

We verified that every pretrained ViT-S/14 parameter matches the Torch Hub weights used by AnomalyDINO and our fusion. The audit maps checkpoint keys and combines the Hugging Face query, key, and value tensors before exact equality checks. The systems use different feature layers, resize and crop policies, postprocessing, and anomaly scoring. Our fusion uses both 448 and 672 short-edge inputs. The original AnomalyDINO-S 448 gives a single-scale comparison at the same nominal resolution. The separate SubspaceAD-G comparison uses the authors' DINOv2-G with registers at 672×672. [Backbone weight check](../results/tables/subspacead_small_one_shot/backbone_weight_parity.json) · [SubspaceAD-G comparison](26_subspacead_one_shot.md)

## Results

All 18 configurations completed on the shared RTX A6000. The 960 distinct test images give 2,880 paired predictions across the three reference selections. The table reports equal-category means and population standard deviations across the three selections.

| 1-shot method | Input | Image AUROC (%) | Pixel AUROC (%) |
|---|---|---:|---:|
| Original AnomalyDINO-S | 448 short edge | 94.61 ± 0.84 | 97.76 ± 0.06 |
| AnomalyDINO-S single-scale control | 672 short edge | 94.97 ± 0.31 | 97.99 ± 0.08 |
| SubspaceAD-S | 448×448 | 92.80 ± 0.71 | 97.19 ± 0.12 |
| Our multiscale fusion with DINOv2-S | 448+672 short edges | **95.72 ± 0.34** | 97.89 ± 0.07 |

With identical pretrained backbone weights, multiscale fusion exceeds SubspaceAD-S by **2.91 percentage points on image AUROC** and **0.70 points on pixel AUROC**. The image AUROC paired 95% bootstrap interval is **[+1.58, +4.32] points**, conditional on the six categories and three fixed reference selections. The image AUROC point estimate favors fusion in all six categories. SubspaceAD-S gives higher pixel AUROC on capsules. The 672 single-scale AnomalyDINO control has the highest mean pixel AUROC among these four methods.

| Product | Fusion image AUROC (%) | SubspaceAD-S image AUROC (%) |
|---|---:|---:|
| Candle | 92.22 | 91.63 |
| Capsules | 98.60 | 89.72 |
| Cashew | 94.87 | 92.85 |
| Chewing gum | 98.39 | 97.83 |
| Fryum | 97.07 | 92.64 |
| Pipe fryum | 93.15 | 92.17 |

At thresholds fitted with 20 normal calibration images per category, the category-macro false-alarm rates were 12.96% for fusion and 12.61% for SubspaceAD-S. The corresponding miss rates were 15.11% and 29.72%. SubspaceAD-S averaged 137.83 ms per image as implemented and used up to 437.90 MiB of allocated GPU tensor memory during inference. Fusion was recorded in a separate timing session, so the existing timings describe the respective experimental runs. [Per-configuration results and paired interval](../results/tables/subspacead_small_one_shot/comparison.json) · [Paired test scores](../results/tables/subspacead_small_one_shot/paired_scores.csv)

We checked the upstream entry point on one normal and one defective cashew using the seed-0 reference and the experiment's rotation sequence. Both raw 32×32 grids and image scores matched exactly. [Upstream spot check](../results/tables/subspacead_small_one_shot/upstream_matched_rotations.json)

## Reproduce

Use the CUDA environment, course manifest, and read-only data paths from the [main reproduction guide](21_final_reproduction.md). Install `transformers==4.56.2` in the experiment environment. From the repository root, run the following commands with the pinned upstream checkout:

```bash
git clone https://github.com/CLendering/SubspaceAD.git third_party/SubspaceAD
git -C third_party/SubspaceAD checkout ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7
hf download facebook/dinov2-small \
  --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 \
  --include config.json preprocessor_config.json model.safetensors \
  --local-dir weights/subspacead-small
python scripts/run_subspacead.py --backbone small --upstream third_party/SubspaceAD \
  --checkpoint weights/subspacead-small --data-root "$VISA_1CLS" \
  --allow-image-root "$VISA_ORIGINAL_ROOT" --output runs/subspacead_small_one_shot \
  --seeds 0 1 2 --gpu-memory-fraction 0.20
python scripts/compare_subspacead.py --external-run runs/subspacead_small_one_shot \
  --fusion-predictions runs/part3_fusion448_672_v1/predictions.csv \
  --output results/tables/subspacead_small_one_shot/comparison.json
```

Omit `--allow-image-root` when the prepared dataset contains no links to the original data tree. The runner checks the checkpoint SHA-256 and writes reference paths, timings, scores, calibration thresholds, raw patch grids and exact original-size pixel AUROC. The paired analysis validates identities against the manifest and uses 4,000 image bootstrap draws, stratified by category and label and shared across both methods and all three reference selections.
