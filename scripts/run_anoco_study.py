"""Compare fixed multi-neighbor scoring rules on cached-in-memory fusion features."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter

from paired_image_auc import load_predictions, np
from run_part2 import ROOT, digest, git_commit, manifest_path


def publish(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def operating_points(labels, tiny, scores, cap, normal_draws, tiny_draws):
    normal = scores[labels == 0]
    i = len(normal) - 1 - int(cap * len(normal))
    threshold = np.partition(normal, i)[i]
    cutoffs = np.partition(normal[normal_draws], i, axis=1)[:, i]
    result = dict(test_fpr=float((normal > threshold).mean()),
                  test_fnr=float((scores[labels == 1] <= threshold).mean()),
                  tiny_fnr=float((scores[tiny] <= threshold).mean()))
    return result, (scores[tiny][tiny_draws] <= cutoffs[:, None]).mean(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "dinov2-repo", "weights", "data-root", "fusion-run", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--allow-image-root", type=Path, action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from src.part2.gpu_metrics import gpu_pixel_auc_positive_keys
    from src.part2.inspector import UPSTREAM_COMMIT
    from src.part2.maps import reconstruct_map
    from src.part3.anoco import ANCHOR_WEIGHT, METHODS, NEIGHBORS, PairedInspector

    if (git_commit(args.upstream) != UPSTREAM_COMMIT
            or git_commit(args.dinov2_repo) != "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
            or digest(args.weights) != "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"):
        parser.error("Upstream code and weights must match the course pins")

    manifest = json.loads((ROOT / "manifests/visa_1cls.json").read_text(encoding="utf-8"))
    manifest_id = manifest["manifest_id"]
    protocol = json.loads((ROOT / "configs/part3_multiscale_protocol.json").read_text(encoding="utf-8"))
    cap, area_limit = protocol["matched_test_fpr"], protocol["tiny_defect_mask_fraction_max"]
    baseline = load_predictions(args.fusion_run / "predictions.csv")
    with (ROOT / "results/tables/part3_multiscale/per_configuration.csv").open(newline="") as handle:
        existing = {(r["category"], int(r["seed"])): r for r in csv.DictReader(handle)
                    if r["variant"] == "fusion448_672" and r["shot"] == "1"}

    args.output.mkdir(parents=True, exist_ok=False)
    publish(args.output / "protocol.json", dict(manifest_id=manifest_id, code_commit=git_commit(ROOT),
            shot=1, seeds=[0] if args.smoke else [0, 1, 2], query_candidates=NEIGHBORS,
            anchor_weight=ANCHOR_WEIGHT, test_fpr_cap=cap, tiny_mask_fraction_max=area_limit,
            smoke=args.smoke, exploratory=True))
    torch.cuda.set_per_process_memory_fraction(.15)
    inspector = PairedInspector(args.upstream, args.dinov2_repo, args.weights, "cuda:0")
    rng = np.random.default_rng(2618)
    names = ("fusion_1nn", *METHODS)
    bootstrap = {m: np.zeros(4000) for m in names}
    completed = []

    def checked(path):
        return manifest_path(args.data_root, path, args.allow_image_root)

    for category, item in sorted(manifest["categories"].items()):
        if args.smoke and category != "cashew":
            continue
        tests = item["tests"]
        masks = [checked(t["mask_path"]) if t["mask_path"] else None for t in tests]
        labels = np.array([t["label"] for t in tests])
        tiny = np.zeros(len(tests), dtype=bool)
        for i, mask in enumerate(masks):
            if mask is not None:
                with Image.open(mask) as image:
                    fraction = float((np.asarray(image.convert("L")) > 0).mean())
                tiny[i] = 0 < fraction <= area_limit
        if args.smoke:
            keep = [int(np.flatnonzero(labels == 0)[0]), int(np.flatnonzero(tiny)[0])]
            tests, masks = [tests[i] for i in keep], [masks[i] for i in keep]
            labels, tiny = labels[keep], tiny[keep]
        n, t = int((labels == 0).sum()), int(tiny.sum())
        if min(n, t) < 1:
            raise ValueError(f"Missing normal or tiny-defect samples: {category}")
        normal_draws, tiny_draws = rng.integers(n, size=(4000, n)), rng.integers(t, size=(4000, t))
        ids = [(s["image_path"], s["mask_path"] or "", str(s["label"]), manifest_id) for s in tests]
        for seed in ([0] if args.smoke else [0, 1, 2]):
            start = perf_counter()
            if shutil.disk_usage(args.output).free < 1024**3:
                raise RuntimeError("Less than 1 GiB free on output filesystem")
            reference, = item["references"]["1"][str(seed)]
            if len(item["calibration"]) != 20 or reference in item["calibration"]:
                raise ValueError("Normal reference and calibration images must be disjoint")
            old = baseline[category, 1, seed]
            if (not args.smoke and set(ids) != set(old)) or not set(ids) <= set(old):
                raise ValueError(f"Baseline identities differ: {category} seed {seed}")
            print(f"START {category} seed {seed}, {len(tests)} images", flush=True)
            inspector.fit_references([checked(reference)], seed)
            pca_rng = np.random.get_state()
            calibrations = [inspector.predict_both(checked(p))[1] for p in item["calibration"]]
            np.random.set_state(pca_rng)
            thresholds = np.quantile(calibrations, .95, axis=0)
            infer_start = perf_counter()
            predictions = [inspector.predict_both(checked(i[0])) for i in ids]
            infer_ms = (perf_counter() - infer_start) * 1000 / len(ids)
            target = args.output / category / f"seed_{seed}"
            target.mkdir(parents=True)
            scores = np.column_stack(([old[i] for i in ids], np.array([p[1] for p in predictions])))
            with (target / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("image_path", "mask_path", "label", "tiny", *names))
                for identity, flag, pair in zip(ids, tiny, scores, strict=True):
                    writer.writerow((*identity[:3], int(flag), *pair))
            np.savez_compressed(target / "patch_maps.npz", maps=np.stack([p[0] for p in predictions]))
            results = {}
            for j, name in enumerate(names):
                values = scores[:, j]
                metrics, samples = operating_points(labels, tiny, values, cap, normal_draws, tiny_draws)
                bootstrap[name] += samples
                metrics["image_auroc"] = float(roc_auc_score(labels, values))
                if j == 0:
                    if not args.smoke:
                        published = existing[category, seed]
                        if abs(float(published["image_auroc"]) - metrics["image_auroc"]) > 1e-10:
                            raise ValueError("Published fusion and saved predictions disagree")
                        metrics.update(pixel_auroc=float(published["pixel_auroc"]),
                                       calibrated_fpr=float(published["normal_fpr"]),
                                       calibrated_fnr=float(published["anomaly_fnr"]))
                else:
                    def pairs():
                        for (maps, _, shape), mask in zip(predictions, masks, strict=True):
                            anomaly_map = reconstruct_map(maps[j - 1], shape)
                            if mask is None:
                                yield anomaly_map, np.zeros(shape[:2], dtype=bool)
                            else:
                                with Image.open(mask) as image:
                                    yield anomaly_map, np.asarray(image) > 0
                    pixel, _ = gpu_pixel_auc_positive_keys(pairs, "cuda:0", .15)
                    detected = values > thresholds[j - 1]
                    metrics.update(pixel_auroc=pixel, calibrated_fpr=float(detected[labels == 0].mean()),
                                   calibrated_fnr=float((~detected[labels == 1]).mean()))
                results[name] = metrics
            result = dict(category=category, seed=seed, reference=reference, n=len(tests), n_tiny=t,
                          shared_inference_ms=infer_ms, elapsed_s=perf_counter() - start,
                          thresholds=dict(zip(METHODS, thresholds.tolist())), metrics=results)
            publish(target / "metrics.json", result)
            completed.append(result)
            print(f"COMPLETE {category} seed {seed}", flush=True)
    summary = {m: {key: float(np.mean([r["metrics"][m][key] for r in completed]))
                   for key in completed[0]["metrics"][m]} for m in names}
    ci = {control: np.quantile(100 * (bootstrap["anoco_adapted"] - bootstrap[control]) /
                               len(completed), [.025, .975]).tolist() for control in names[:-1]}
    publish(args.output / "summary.json", dict(smoke=args.smoke, configurations=len(completed), summary=summary,
            anoco_minus_control_tiny_fnr_paired_ci95_pp=ci, bootstrap_repeats=4000, by_configuration=completed))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
