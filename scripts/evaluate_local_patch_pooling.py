"""Replay the frozen fusion patch maps with a fixed 2×2 image-scoring rule."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from run_part2 import ROOT, digest, manifest_path
from paired_image_auc import np
from PIL import Image
from sklearn.metrics import roc_auc_score


def local_score(path, expected_top1):
    with np.load(path, allow_pickle=False) as archive:
        grid = archive["patch_map"].astype(np.float64)
    if grid.ndim != 2 or min(grid.shape) < 2 or not np.isfinite(grid).all():
        raise ValueError(f"Invalid patch grid: {path}")
    flat = grid.ravel()
    count = max(1, int(flat.size * 0.01))
    top1 = np.partition(flat, -count)[-count:].mean()
    if not np.isclose(top1, expected_top1, atol=1e-7, rtol=0):
        raise ValueError(f"Patch grid and saved top-1% score differ: {path}")
    windows = grid[:-1, :-1] + grid[1:, :-1] + grid[:-1, 1:] + grid[1:, 1:]
    return float(windows.max() / 4.0)


def operating_point(scores, normal, tiny, cutoff_index, sampled_normal, sampled_tiny):
    normal_scores = scores[normal]
    tiny_scores = scores[tiny]
    threshold = np.partition(normal_scores, cutoff_index)[cutoff_index]
    boot_threshold = np.partition(normal_scores[sampled_normal], cutoff_index, axis=1)[:, cutoff_index]
    boot_misses = (tiny_scores[sampled_tiny] <= boot_threshold[:, None]).mean(axis=1)
    return float((normal_scores > threshold).mean()), float((tiny_scores <= threshold).mean()), boot_misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--allow-image-root", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads((ROOT / "manifests/visa_1cls.json").read_text(encoding="utf-8"))
    settings = json.loads((ROOT / "configs/part3_multiscale_protocol.json").read_text(encoding="utf-8"))
    predictions = args.run / "predictions.csv"
    groups = defaultdict(dict)
    with predictions.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["shot"] != "1":
                continue
            key = (row["category"], int(row["seed"]))
            name = row["image_path"]
            if (row["method"] != "anomalydino_fusion448_672"
                    or row["manifest_id"] != manifest["manifest_id"] or name in groups[key]):
                raise ValueError(f"Unexpected run, manifest, or duplicate row: {row}")
            groups[key][name] = row
    categories = manifest["categories"]
    if set(groups) != {(category, seed) for category in categories for seed in (0, 1, 2)}:
        raise ValueError("Expected all 18 one-shot configurations")

    cap = settings["matched_test_fpr"]
    tiny_limit = settings["tiny_defect_mask_fraction_max"]
    rng = np.random.default_rng(2618)
    repeats = 4000
    configurations = []
    score_rows = []
    auc_draws = np.zeros(repeats)
    tiny_draws = np.zeros(repeats)
    tiny_count = 0
    for category, section in sorted(categories.items()):
        tests = sorted(section["tests"], key=lambda t: t["image_path"])
        labels = np.array([t["label"] for t in tests])
        normal = labels == 0
        tiny = np.zeros(len(tests), dtype=bool)
        for i, sample in enumerate(tests):
            if sample["mask_path"]:
                path = manifest_path(args.data_root, sample["mask_path"], args.allow_image_root)
                with Image.open(path) as mask:
                    fraction = (np.asarray(mask.convert("L")) > 0).mean()
                tiny[i] = 0 < fraction <= tiny_limit
        p, n, small = int((~normal).sum()), int(normal.sum()), int(tiny.sum())
        if min(p, n, small) < 1:
            raise ValueError(f"Missing normal, anomalous, or tiny examples: {category}")
        tiny_count += small
        sampled_normal = rng.integers(n, size=(repeats, n))
        sampled_tiny = rng.integers(small, size=(repeats, small))
        weights_pos = rng.multinomial(p, np.full(p, 1 / p), size=repeats).astype(np.float32)
        weights_neg = rng.multinomial(n, np.full(n, 1 / n), size=repeats).astype(np.float32)
        cutoff_index = n - 1 - int(n * cap)
        for seed in (0, 1, 2):
            rows = groups[category, seed]
            if set(rows) != {s["image_path"] for s in tests}:
                raise ValueError(f"Incomplete test list for {category}, seed {seed}")
            paired = np.empty((len(tests), 2))
            for i, sample in enumerate(tests):
                row = rows[sample["image_path"]]
                if int(row["label"]) != sample["label"] or (row["mask_path"] or None) != sample["mask_path"]:
                    raise ValueError(f"Test labels or masks differ for {row['image_path']}")
                old = float(row["score"])
                new = local_score(manifest_path(args.run, row["map_path"]), old)
                paired[i] = old, new
                score_rows.append(dict(category=category, seed=seed, image_path=row["image_path"],
                                       label=sample["label"], tiny=bool(tiny[i]), top1_score=old, local2x2_score=new))
            row_summary = dict(category=category, seed=seed, tiny_count=small)
            wins, boot_misses = [], []
            for name, scores in zip(("top1", "local2x2"), paired.T, strict=True):
                fpr, fnr, boot = operating_point(scores, normal, tiny, cutoff_index, sampled_normal, sampled_tiny)
                row_summary[f"{name}_image_auroc"] = roc_auc_score(labels, scores)
                row_summary[f"{name}_test_fpr"] = fpr
                row_summary[f"{name}_tiny_fnr"] = fnr
                differences = scores[~normal, None] - scores[normal][None, :]
                wins.append((differences > 0).astype(np.float32) + 0.5 * (differences == 0))
                boot_misses.append(boot)
            auc_draws += ((weights_pos @ (wins[1] - wins[0])) * weights_neg).sum(axis=1, dtype=np.float64) / (p * n)
            tiny_draws += boot_misses[1] - boot_misses[0]
            configurations.append(row_summary)
        print(f"Completed {category}: {len(tests)} test images, {small} with tiny defects", flush=True)

    summary = {key: float(np.mean([row[key] for row in configurations])) for key in configurations[0]
               if key.startswith(("top1_", "local2x2_"))}
    for metric, draws in (("image_auroc", auc_draws), ("tiny_fnr", tiny_draws)):
        summary[f"{metric}_delta_pp"] = 100 * (summary[f"local2x2_{metric}"] - summary[f"top1_{metric}"])
        summary[f"{metric}_paired_ci95_pp"] = np.quantile(100 * draws / len(configurations), [.025, .975]).tolist()
    result = dict(exploratory=True, score_rule="max mean of four adjacent raw patch scores in a 2x2 window",
                  operating_point="empirical test FPR cap; no deployment threshold fitted",
                  manifest_id=manifest["manifest_id"], frozen_predictions_sha256=digest(predictions),
                  test_fpr_cap=cap, tiny_mask_fraction_max=tiny_limit, distinct_tiny_images=tiny_count,
                  n_configurations=len(configurations), n_predictions=len(score_rows), bootstrap_repeats=repeats,
                  summary=summary, by_configuration=configurations)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "paired_scores.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    pending = args.output / "summary.json.tmp"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(args.output / "summary.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
