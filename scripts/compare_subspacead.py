"""Compare few-shot predictions on identical course examples and fixed reference sets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from run_part2 import ROOT
from paired_image_auc import load_predictions


def compare(run, fusion_predictions, repetitions=4000, shot=1):
    manifest = json.loads((ROOT / "manifests/visa_1cls.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    if protocol["manifest_id"] != manifest["manifest_id"]:
        raise ValueError("External run used a different course manifest")
    if protocol.get("shot", 1) != shot:
        raise ValueError("External run has a different shot count")
    fusion = load_predictions(fusion_predictions)
    with (ROOT / "results/tables/part3_multiscale/per_configuration.csv").open(newline="") as handle:
        frozen = {(r["category"], int(r["seed"])): r for r in csv.DictReader(handle)
                  if r["variant"] == "fusion448_672" and int(r["shot"]) == shot}
    rows = []
    paired_scores = []
    delta_draws = np.zeros(repetitions)
    rng = np.random.default_rng(6412)
    for category, group in sorted(manifest["categories"].items()):
        tests = group["tests"]
        names = [t["image_path"] for t in tests]
        labels = np.array([t["label"] for t in tests], dtype=int)
        positive = labels == 1
        p, n = int(positive.sum()), int((~positive).sum())
        pw = rng.multinomial(p, np.full(p, 1 / p), size=repetitions).astype(np.float32)
        nw = rng.multinomial(n, np.full(n, 1 / n), size=repetitions).astype(np.float32)
        for seed in (0, 1, 2):
            source = run / category / f"shot_{shot}" / f"seed_{seed}"
            result = json.loads((source / "metrics.json").read_text())
            if result["references"] != group["references"][str(shot)][str(seed)]:
                raise ValueError(f"Reference mismatch at {category}, seed {seed}")
            with (source / "predictions.csv").open(newline="") as handle:
                pred = list(csv.DictReader(handle))
            by_path = {r["image_path"]: r for r in pred}
            if len(by_path) != len(pred) or set(by_path) != set(names):
                raise ValueError(f"External predictions differ from manifest at {category}, seed {seed}")
            identities = [(t["image_path"], t["mask_path"] or "", str(t["label"]), manifest["manifest_id"]) for t in tests]
            old = fusion[(category, shot, seed)]
            if set(old) != set(identities):
                raise ValueError(f"Fusion predictions differ from manifest at {category}, seed {seed}")
            ordered = [by_path[k] for k in names]
            for row, (path, mask, label, _) in zip(ordered, identities, strict=True):
                if (row["category"], row["shot"], row["seed"], row["mask_path"], row["label"]) != (
                        category, str(shot), str(seed), mask, label):
                    raise ValueError(f"External prediction does not match manifest for {path}")
            scores = [np.array([old[i] for i in identities]), np.array([float(r["score"]) for r in ordered])]
            for r, fusion_score in zip(ordered, scores[0], strict=True):
                paired_scores.append(dict(category=category, seed=seed, reference=";".join(result["references"]),
                                          image_path=r["image_path"], mask_path=r["mask_path"], label=r["label"],
                                          fusion_score=fusion_score, subspacead_score=r["score"]))
            aucs = [roc_auc_score(labels, s) for s in scores]
            baseline = frozen[category, seed]
            if not np.allclose(aucs, [float(baseline["image_auroc"]), result["image_auroc"]], rtol=0, atol=1e-10):
                raise ValueError(f"Saved and recomputed image metrics differ at {category}, seed {seed}")
            pairs = []
            for s in scores:
                margins = s[positive, None] - s[~positive][None, :]
                pairs.append((margins > 0).astype(np.float32) + 0.5 * (margins == 0))
            points = {}
            for name, values in zip(("fusion", "external"), scores, strict=True):
                normals = values[~positive]
                index = n - 1 - n // 20
                cutoff = np.partition(normals, index)[index]
                points[f"{name}_test_fpr_at_5pct_cap"] = float((normals > cutoff).mean())
                points[f"{name}_test_fnr_at_5pct_cap"] = float((values[positive] <= cutoff).mean())
            delta_draws += ((pw @ (pairs[0] - pairs[1])) * nw).sum(axis=1) / (p * n)
            tn, fp, fn, tp = confusion_matrix(labels, [r["decision"] == "NG" for r in ordered], labels=[0, 1]).ravel()
            rows.append(dict(category=category, seed=seed, references=result["references"], n=p+n,
                             fusion_image=aucs[0], subspace_image=aucs[1], fusion_pixel=float(baseline["pixel_auroc"]),
                             subspace_pixel=result["pixel_auroc"], external_fp=int(fp), external_fn=int(fn),
                             fusion_fpr=float(baseline["normal_fpr"]), fusion_fnr=float(baseline["anomaly_fnr"]),
                             external_calibration_threshold=result["threshold"],
                             external_fpr=fp / (tn + fp), external_fnr=fn / (tp + fn),
                             external_ms=result["mean_inference_ms"], external_peak_mib=result["peak_gpu_memory_mib"],
                             **points))
    keys = ("fusion_image", "subspace_image", "fusion_pixel", "subspace_pixel",
            "fusion_fpr", "fusion_fnr", "external_fpr", "external_fnr", "external_ms",
            "fusion_test_fpr_at_5pct_cap", "fusion_test_fnr_at_5pct_cap",
            "external_test_fpr_at_5pct_cap", "external_test_fnr_at_5pct_cap")
    summary = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    summary["external_max_peak_mib"] = max(r["external_peak_mib"] for r in rows)
    summary["image_delta_pp_fusion_minus_subspace"] = 100 * (summary["fusion_image"] - summary["subspace_image"])
    summary["paired_95pct_interval_pp"] = np.quantile(100 * delta_draws / len(rows), [.025, .975]).tolist()
    return dict(summary=summary, by_configuration=rows, external_protocol=protocol,
                fusion_predictions_sha256=hashlib.sha256(fusion_predictions.read_bytes()).hexdigest(),
                shot=shot, n_configurations=len(rows), n_resamples=repetitions, resampling_seed=6412), paired_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-run", required=True, type=Path)
    parser.add_argument("--fusion-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shot", type=int, choices=(1, 2, 4, 8), default=1)
    args = parser.parse_args()
    report, pairs = compare(args.external_run, args.fusion_predictions, shot=args.shot)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (args.output.parent / "paired_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))
