# ANoCo-inspired scoring

This exploratory 1-shot run uses the six shared VisA categories and three reference seeds. The export covers 18 configurations and 2,880 test predictions.

Run directory: `one_shot_20261210_182522/full`. Experiment code: 4e84e10 and 3c24f44.

`summary.json` compares the frozen 1-NN fusion, mean 5-NN, and ANoCo-inspired score. The first seven configurations completed at `4e84e10`. The remaining eleven ran at `3c24f44`, which adds resumption and an exact CPU pixel AUROC fallback. Category and seed directories contain the metrics and predictions.

Original patch-map arrays used in evaluation are stored with the server runs. Any `map_path` in the prediction CSV is relative to its original run directory.
