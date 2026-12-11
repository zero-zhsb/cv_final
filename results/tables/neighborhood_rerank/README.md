# Neighborhood reranking

This exploratory 1-shot run uses the six shared VisA categories and three reference seeds. The export covers 18 configurations and 2,880 test predictions.

Run directory: `one_shot_20261210_010015`. Experiment code: 56331b3.

`tables/` contains image and pixel AUROC at three levels of aggregation. `rerank/` contains the inference metadata, predictions, and calibration. `figures/` contains the exported evaluation plots.

Original patch-map arrays used in evaluation are stored with the server runs. Any `map_path` in the prediction CSV is relative to its original run directory.
