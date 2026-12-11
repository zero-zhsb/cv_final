# Additive local scoring

This exploratory 1-shot run uses the six shared VisA categories and three reference seeds. The export covers 18 configurations and 2,880 test predictions.

Run directory: `one_shot_20261210_014334/full`. Experiment code: 9ec7cb6.

`summary.json` compares the fixed additive score with the geometric score. `protocol.json` records the evaluation settings. Category and seed directories contain the metrics and predictions.

Original patch-map arrays used in evaluation are stored with the server runs. Any `map_path` in the prediction CSV is relative to its original run directory.
