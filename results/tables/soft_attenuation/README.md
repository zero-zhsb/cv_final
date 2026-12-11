# Soft attenuation

This exploratory 1-shot run uses the six shared VisA categories and three reference seeds. The export covers 18 configurations and 2,880 test predictions.

Run directory: `one_shot_20261210_131252/full`. Experiment code: 8995c13.

`comparison.json` compares soft attenuation with the frozen fusion and OAS controls. `run.json`, `predictions.csv`, `calibration.json`, and `thresholds.json` record the run.

Original patch-map arrays used in evaluation are stored with the server runs. Any `map_path` in the prediction CSV is relative to its original run directory.
