"""Summarize frozen fusion, published OAS, and soft attenuation under the course split."""
import argparse
import csv
import json
from pathlib import Path

from paired_image_auc import load_predictions, np
from run_part2 import ROOT, manifest_path
from PIL import Image
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "fusion-run", "data-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--allow-image-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifests/visa_1cls.json").read_text())
    rules = json.loads((ROOT / "configs/part3_multiscale_protocol.json").read_text())
    meta = json.loads((args.run / "run.json").read_text())
    if (meta["manifest_id"] != manifest["manifest_id"] or meta["status"] != "completed"
            or meta["partial_smoke_test"] or meta["variant"] != "soft_attenuation"):
        raise ValueError("Need the complete soft attenuation run for the course manifest")
    methods = {name: load_predictions(path / "predictions.csv")
               for name, path in [("fusion", args.fusion_run), ("soft_attenuation", args.run)]}
    with (ROOT / "results/tables/part3_multiscale/per_configuration.csv").open(newline="") as file:
        old_metrics = {(r["category"], int(r["seed"])): r for r in csv.DictReader(file)
                       if r["variant"] == "fusion448_672" and r["shot"] == "1"}
    with (ROOT / "results/tables/multiscale_oas/full_per_configuration.csv").open(newline="") as file:
        oas = {(r["category"], int(r["seed"])): r for r in csv.DictReader(file) if r["shot"] == "1"}
    rng = np.random.default_rng(2618)
    small_delta = np.zeros(4000)
    tiny_count = 0
    rows = []
    for category, section in sorted(manifest["categories"].items()):
        tests = section["tests"]
        identities = [(t["image_path"], t["mask_path"] or "", str(t["label"]), manifest["manifest_id"]) for t in tests]
        labels = np.array([t["label"] for t in tests])
        normal = labels == 0
        tiny = np.zeros(len(tests), dtype=bool)
        for i, test in enumerate(tests):
            if test["mask_path"]:
                path = manifest_path(args.data_root, test["mask_path"], args.allow_image_root)
                with Image.open(path) as mask:
                    fraction = (np.asarray(mask.convert("L")) > 0).mean()
                tiny[i] = 0 < fraction <= rules["tiny_defect_mask_fraction_max"]
        n, t = int(normal.sum()), int(tiny.sum())
        tiny_count += t
        cutoff_index = n - 1 - int(n * rules["matched_test_fpr"])
        ni = rng.integers(n, size=(4000, n))
        ti = rng.integers(t, size=(4000, t))
        for seed in (0, 1, 2):
            metrics = json.loads((args.run / "metrics" / f"{category}__shot_1__seed_{seed}.json").read_text())
            row = dict(category=category, seed=seed, tiny_count=t, methods={})
            for name, scores_by_key in methods.items():
                group = scores_by_key[category, 1, seed]
                if set(group) != set(identities):
                    raise ValueError(f"Unmatched test images or masks: {name}, {category}, {seed}")
                scores = np.array([group[i] for i in identities])
                truth = old_metrics[category, seed] if name == "fusion" else metrics
                auc = float(roc_auc_score(labels, scores))
                if abs(auc - float(truth["image_auroc"])) > 1e-10:
                    raise ValueError(f"Mismatch with saved image AUROC: {name}, {category}, {seed}")
                ns, ts = scores[normal], scores[tiny]
                cutoff = np.partition(ns, cutoff_index)[cutoff_index]
                boot_cutoff = np.partition(ns[ni], cutoff_index, axis=1)[:, cutoff_index]
                boot = (ts[ti] <= boot_cutoff[:, None]).mean(axis=1)
                small_delta += -boot if name == "fusion" else boot
                row["methods"][name] = dict(image_auroc=auc, pixel_auroc=float(truth["pixel_auroc"]),
                                            test_fpr=float((ns > cutoff).mean()),
                                            test_fnr=float((scores[~normal] <= cutoff).mean()),
                                            tiny_fnr=float((ts <= cutoff).mean()))
            row["methods"]["oas_published"] = {k: float(oas[category, seed][k])
                                                for k in ("image_auroc", "pixel_auroc")}
            rows.append(row)
    summary = {name: {k: float(np.mean([r["methods"][name][k] for r in rows])) for k in metrics}
               for name, metrics in rows[0]["methods"].items()}
    result = dict(configurations=len(rows), distinct_tiny_images=tiny_count,
                  matched_test_fpr_cap=rules["matched_test_fpr"],
                  tiny_fnr_delta_soft_minus_fusion_pp=100 * (
                      summary["soft_attenuation"]["tiny_fnr"] - summary["fusion"]["tiny_fnr"]),
                  tiny_fnr_delta_paired_ci95_pp=np.quantile(100 * small_delta / len(rows), [.025, .975]).tolist(),
                  bootstrap_repeats=4000, summary=summary, by_configuration=rows)
    tmp = args.run / "comparison.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.run / "comparison.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
