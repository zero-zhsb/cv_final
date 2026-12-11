# SubspaceAD-G matched few-shot results

The server run completed on 2026-12-11 at 19:17:49 UTC+8. It uses six VisA categories, three fixed reference sets per shot, 20 independent normal calibration images per category, and 960 distinct test images. Each shot contributes 18 configurations and 2,880 paired test predictions. The inference and comparison scripts are at `51d6772`.

| Shot | Comparison and paired image AUROC interval | Paired test scores | Run protocol |
| --- | --- | --- | --- |
| 2 | [Comparison](shot_2/paired/comparison.json) | [Scores](shot_2/paired/paired_scores.csv) | [Protocol](shot_2/protocol.json) |
| 4 | [Comparison](shot_4/paired/comparison.json) | [Scores](shot_4/paired/paired_scores.csv) | [Protocol](shot_4/protocol.json) |
| 8 | [Comparison](shot_8/paired/comparison.json) | [Scores](shot_8/paired/paired_scores.csv) | [Protocol](shot_8/protocol.json) |

The comparison files contain the calibrated false-positive and false-negative rates and the empirical test miss rates under a per-configuration 5% false-alarm cap. The latter produced a mean false-alarm rate of 4.33% for both methods at each shot. Category and seed directories contain the original metrics, predictions, and calibration scores. Raw patch maps are stored with the server run.

[Previous 1-shot results](../subspacead_one_shot/comparison.json) · [1-shot setup and comparison protocol](../../../docs/26_subspacead_one_shot.md)
