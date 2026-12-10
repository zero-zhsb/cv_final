# Local patch pooling

This exploratory 1-shot run uses the six shared VisA categories and three reference seeds. The export covers 18 configurations and 2,880 test predictions.

Run directory: `one_shot_20261210_005107`. Experiment code: 503850f.

`summary.json` reports the 2×2 pooling comparison and paired bootstrap. `paired_scores.csv` contains the original top-1% and local 2×2 image scores.

Original patch-map arrays used in evaluation are stored with the server runs. Any `map_path` in the prediction CSV is relative to its original run directory.
