"""Compare additive and geometric combination of the same 1-shot patch evidence."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from run_part2 import ROOT, digest, git_commit, manifest_path
from paired_image_auc import np


def fit_scales(inspector, reference, seed):
    """Fit component scales on the zero-degree view held out of a temporary bank."""
    import torch
    from src.part2.gpu_index import ExactGPUIndex
    from src.part3.local_inspector import component_evidence
    from src.part3.local_statistics import fit_local_statistics

    inspector.fit_references([reference], seed)
    views = inspector.utils.augment_image(inspector.read_rgb(reference))
    features, _, (height, width), _ = inspector.prepare_query(views[0])
    bank = inspector.index.bank.detach().cpu().numpy()
    view_size = height * width
    if len(bank) != len(views) * view_size or not len(features):
        raise ValueError("Inconsistent rotation bank or empty normal foreground")
    # The agnostic bank contains the original view followed by seven rotations.
    reduced_bank = bank[view_size:]
    model = fit_local_statistics(reduced_bank, seed)
    index = ExactGPUIndex(reduced_bank, inspector.device)
    centers = torch.as_tensor(model["centers"], device=inspector.device)
    bases = [(torch.as_tensor(m, device=inspector.device), torch.as_tensor(v, device=inspector.device))
             for m, v in model["bases"]]
    distance, residual, radius = component_evidence(features, index, centers, bases, model["radii"], inspector.device)
    scales = np.quantile([distance / radius, residual / 2], .95, axis=1)
    if not np.isfinite(scales).all():
        raise ValueError("Invalid reference-only score scales")
    return np.maximum(scales, 1e-6)


def score_maps(inspector, path, scales):
    from src.part3.local_statistics import compose_score

    image = inspector.read_rgb(path)
    features, mask, grid, _ = inspector.prepare_query(image)
    distance, residual, radius = inspector.score_components(features)
    maps = np.zeros((2, len(mask)), dtype=np.float32)
    maps[0, mask] = compose_score(distance, residual, radius, "joint_density")
    maps[1, mask] = .5 * ((distance / radius) / scales[0] + (residual / 2) / scales[1])
    if not np.isfinite(maps).all():
        raise ValueError(f"Non-finite patch scores: {path}")
    return maps.reshape((2, *grid)), image.shape


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "dinov2-repo", "weights", "data-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--allow-image-root", type=Path, action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")

    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from src.part2.inspector import UPSTREAM_COMMIT, image_score
    from src.part2.gpu_metrics import gpu_pixel_auc_positive_keys
    from src.part3.local_inspector import LocalStatisticsInspector

    if (git_commit(args.upstream) != UPSTREAM_COMMIT
            or git_commit(args.dinov2_repo) != "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
            or digest(args.weights) != "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"):
        parser.error("Upstream code and checkpoint must match the frozen course pins")
    manifest = json.loads((ROOT / "manifests/visa_1cls.json").read_text())
    settings = json.loads((ROOT / "configs/part3_multiscale_protocol.json").read_text())
    cap, tiny_limit = settings["matched_test_fpr"], settings["tiny_defect_mask_fraction_max"]
    modes = ("geometric", "additive")
    args.output.mkdir(parents=True)
    write_json(args.output / "protocol.json", dict(
        manifest_id=manifest["manifest_id"], code_commit=git_commit(ROOT), shot=1, seeds=[0, 1, 2],
        scales="component 95th percentiles from held-out 0-degree reference view",
        weights=[.5, .5], test_fpr_cap=cap, tiny_mask_fraction_max=tiny_limit, smoke=args.smoke,
        primary="tiny-defect FNR at <=5% empirical test FPR", exploratory=True
    ))
    torch.cuda.set_per_process_memory_fraction(.15)
    inspector = LocalStatisticsInspector(args.upstream, args.dinov2_repo, args.weights,
                                         "cuda:0", knn_backend="torch-gpu")
    def checked(path):
        return manifest_path(args.data_root, path, args.allow_image_root)

    groups = []
    for category, item in manifest["categories"].items():
        if args.smoke and category != "cashew":
            continue
        tests = item["tests"]
        labels = np.array([t["label"] for t in tests])
        masks = [checked(t["mask_path"]) if t["mask_path"] else None for t in tests]
        tiny = np.zeros(len(tests), dtype=bool)
        for i, path in enumerate(masks):
            if path is not None:
                with Image.open(path) as mask:
                    fraction = float((np.asarray(mask.convert("L")) > 0).mean())
                tiny[i] = 0 < fraction <= tiny_limit
        if not tiny.any():
            raise ValueError(f"No tiny-defect examples in {category}")
        if args.smoke:
            keep = [int(np.flatnonzero(labels == 0)[0]), int(np.flatnonzero(tiny)[0])]
            tests, masks = [tests[i] for i in keep], [masks[i] for i in keep]
            labels, tiny = labels[keep], tiny[keep]
        for seed in ([0] if args.smoke else [0, 1, 2]):
            begin = perf_counter()
            ref, = item["references"]["1"][str(seed)]
            if ref in item["calibration"] or len(item["calibration"]) != 20:
                raise ValueError("Normal reference and calibration images must be disjoint")
            target = args.output / category / f"seed_{seed}"
            target.mkdir(parents=True)
            print(f"FIT {category} seed {seed}", flush=True)
            with torch.inference_mode():
                scales = fit_scales(inspector, checked(ref), seed)
                saved_rng = np.random.get_state()
                calibration = [[image_score(g) for g in score_maps(inspector, checked(p), scales)[0]]
                               for p in item["calibration"]]
                np.random.set_state(saved_rng)
                thresholds = np.quantile(calibration, .95, axis=0)
                test_started = perf_counter()
                maps, shapes, paired = [], [], []
                for i, test in enumerate(tests, 1):
                    grid, shape = score_maps(inspector, checked(test["image_path"]), scales)
                    maps.append(grid)
                    shapes.append(shape)
                    paired.append([image_score(g) for g in grid])
                    if i % 25 == 0:
                        print(f"SCORED {category} seed {seed}: {i}/{len(tests)}", flush=True)
                inference_ms = (perf_counter() - test_started) * 1000 / len(tests)
            with (target / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image_path", "label", "tiny", *modes])
                for test, selected, scores in zip(tests, tiny, paired, strict=True):
                    writer.writerow([test["image_path"], test["label"], int(selected), *scores])
            np.savez_compressed(target / "patch_maps.npz", patch_maps=np.stack(maps))
            metrics = {}
            for i, mode in enumerate(modes):
                scores = np.array(paired)[:, i]
                normal = scores[labels == 0]
                rank = len(normal) - 1 - int(len(normal) * cap)
                cutoff = np.partition(normal, rank)[rank]
                def pixel_pairs():
                    for grid, shape, mask in zip(maps, shapes, masks, strict=True):
                        anomaly_map = inspector.utils.dists2map(grid[i], shape).astype(np.float32)
                        if mask is None:
                            yield anomaly_map, np.zeros(shape[:2], dtype=bool)
                        else:
                            with Image.open(mask) as image:
                                yield anomaly_map, np.asarray(image) > 0
                pixel_auc, _ = gpu_pixel_auc_positive_keys(pixel_pairs, "cuda:0", .15)
                metrics[mode] = dict(image_auroc=float(roc_auc_score(labels, scores)), pixel_auroc=pixel_auc,
                                     test_fpr=float(np.mean(normal > cutoff)),
                                     test_fnr=float(np.mean(scores[labels == 1] <= cutoff)),
                                     tiny_fnr=float(np.mean(scores[tiny] <= cutoff)),
                                     calibrated_fpr=float(np.mean(normal > thresholds[i])),
                                     calibrated_fnr=float(np.mean(scores[labels == 1] <= thresholds[i])))
            result = dict(category=category, seed=seed, reference=ref, n=len(tests), n_tiny=int(tiny.sum()),
                          component_scales=scales.tolist(), normal_thresholds=thresholds.tolist(),
                          paired_inference_ms=inference_ms, elapsed_s=perf_counter() - begin, metrics=metrics)
            groups.append(result)
            write_json(target / "metrics.json", result)
            print(f"COMPLETE {category} seed {seed}", flush=True)
    summary = {mode: {key: float(np.mean([g["metrics"][mode][key] for g in groups]))
                      for key in groups[0]["metrics"][mode]} for mode in modes}
    write_json(args.output / "summary.json", dict(configurations=len(groups), smoke=args.smoke,
                                                 summary=summary, by_configuration=groups))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
