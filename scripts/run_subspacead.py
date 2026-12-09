"""Run the pinned SubspaceAD VisA few-shot model on the course's 1-shot splits."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

from run_part2 import ROOT, digest, git_commit, manifest_path

UPSTREAM = "ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7"
AUGMENTATION_SEED = 42


@dataclass(frozen=True)
class Backbone:
    name: str
    weights_sha256: str
    resolution: int
    layers: tuple[int, ...]
    width: int

    @property
    def grid_edge(self):
        return self.resolution // 14


BACKBONES = {
    "giant": Backbone("facebook/dinov2-with-registers-giant",
                      "c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051",
                      672, (-12, -13, -14, -15, -16, -17, -18), 1536),
    "small": Backbone("facebook/dinov2-small",
                      "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
                      448, (-4, -5), 384),
}


def write_json(path, content):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_rgb(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert("RGB")


def extract(extractor, image, backbone):
    tokens, grid, _ = extractor.extract_tokens(
        [image], backbone.resolution, list(backbone.layers), "mean", dino_saliency_layer=6
    )
    edge = backbone.grid_edge
    if grid != (edge, edge) or tokens.shape != (1, edge, edge, backbone.width):
        raise ValueError(f"Unexpected {backbone.name} feature shape: {tokens.shape}, {grid}")
    return tokens.reshape(-1, backbone.width)


def fit(extractor, reference, backbone):
    import numpy as np
    import torch
    from subspacead.core.pca import PCAModel
    from subspacead.data.transforms import get_augmentation_transform
    # Fix the augmentation draws across support selections. As in upstream main.py,
    # the two PCA passes generate their own augmented views in sequence.
    torch.manual_seed(AUGMENTATION_SEED)
    random.seed(AUGMENTATION_SEED)
    np.random.seed(AUGMENTATION_SEED)
    rotate = get_augmentation_transform(["rotate"], backbone.resolution)
    image = read_rgb(reference)

    def features():
        yield extract(extractor, image, backbone)
        for _ in range(30):
            yield extract(extractor, rotate(image), backbone)

    return PCAModel(ev=0.99).fit(features, backbone.width, 31 * backbone.grid_edge**2, 31)


def evaluate_pixels(grids, rows, checked, memory_fraction, resolution):
    import cv2
    import numpy as np
    from PIL import Image
    from subspacead.post_process.scoring import post_process_map
    from src.part2.gpu_metrics import gpu_pixel_auc_positive_keys

    def pairs():
        for grid, row in zip(grids, rows, strict=True):
            raw = post_process_map(grid, resolution)
            with Image.open(checked(row["image_path"])) as image:
                size = image.size
            # Course metric operates in original coordinates. Upstream uses a square
            # resize without cropping; map back with the same half-pixel convention.
            aligned = cv2.resize(raw, size, interpolation=cv2.INTER_LINEAR)
            if row["mask_path"]:
                with Image.open(checked(row["mask_path"])) as truth:
                    mask = np.asarray(truth) > 0
            else:
                mask = np.zeros(aligned.shape, dtype=bool)
            yield aligned, mask

    return gpu_pixel_auc_positive_keys(pairs, "cuda:0", memory_fraction)


def run_category(args, category, item, checked, extractor, backbone):
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    from subspacead.post_process.scoring import (
        aggregate_image_score, calculate_anomaly_scores, post_process_map,
    )

    directories = {s: args.output / category / "shot_1" / f"seed_{s}" for s in args.seeds}
    pending = [s for s in args.seeds if not (directories[s] / "metrics.json").exists()]
    if not pending:
        return
    tests = item["tests"]
    calibrations = item["calibration"]
    if len(set(calibrations)) != 20 or len(set(t["image_path"] for t in tests)) != len(tests):
        raise ValueError("Unexpected number of calibration images or duplicate test image")
    params, fit_ms = {}, {}
    ref_lists = item["references"]["1"]
    for seed in pending:
        ref, = ref_lists[str(seed)]
        if ref in calibrations or not ref.startswith(f"{category}/train/good/"):
            raise ValueError(f"Invalid normal training reference: {ref}")
        print(f"FIT {category} seed {seed} {ref}", flush=True)
        torch.cuda.synchronize()
        start = perf_counter()
        params[seed] = fit(extractor, checked(ref), backbone)
        torch.cuda.synchronize()
        fit_ms[seed] = (perf_counter() - start) * 1000

    raw_scores = {s: [] for s in pending}
    grids = {s: [] for s in pending}
    rows = {s: [] for s in pending}
    torch.cuda.reset_peak_memory_stats()
    # Extraction for a query is independent of all reference lists, labels and other
    # queries. Each score below uses only that seed's normal-reference PCA.
    for i, path in enumerate([*calibrations, *(t["image_path"] for t in tests)]):
        start = perf_counter()
        tokens = extract(extractor, read_rgb(checked(path)), backbone)
        torch.cuda.synchronize()
        feature_ms = (perf_counter() - start) * 1000
        for seed in pending:
            start = perf_counter()
            scores = calculate_anomaly_scores(tokens, params[seed], "reconstruction")
            grid = scores.reshape(backbone.grid_edge, backbone.grid_edge)
            score = aggregate_image_score(post_process_map(grid, backbone.resolution), "mtop1p")
            latency = feature_ms + (perf_counter() - start) * 1000
            if not np.isfinite(score) or not np.isfinite(grid).all():
                raise ValueError(f"Non-finite prediction: {category} {seed} {path}")
            if i < len(calibrations):
                raw_scores[seed].append(score)
                continue
            sample = tests[i - len(calibrations)]
            rows[seed].append(dict(category=category, shot=1, seed=seed,
                                   image_path=path, mask_path=sample["mask_path"], label=sample["label"],
                                   score=score, inference_ms=latency))
            grids[seed].append(grid)
        if (i + 1) % 25 == 0:
            print(f"SCORED {category} {i + 1}/{len(tests) + len(calibrations)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1024**2
    for seed in pending:
        directory = directories[seed]
        directory.mkdir(exist_ok=True, parents=True)
        threshold = float(np.quantile(raw_scores[seed], 0.95, method="linear"))
        predictions = rows[seed]
        for row in predictions:
            row["threshold"] = threshold
            row["decision"] = "NG" if row["score"] > threshold else "OK"
        write_csv(directory / "predictions.csv", predictions)
        write_csv(directory / "calibration.csv", [
            {"image_path": p, "score": s} for p, s in zip(calibrations, raw_scores[seed], strict=True)
        ])
        patch_maps = np.stack(grids.pop(seed))
        with (directory / "patch_maps.tmp").open("wb") as handle:
            np.save(handle, patch_maps, allow_pickle=False)
        (directory / "patch_maps.tmp").replace(directory / "patch_maps.npy")
        pixel_auc, details = evaluate_pixels(
            patch_maps, predictions, checked, args.gpu_memory_fraction, backbone.resolution
        )
        labels = [r["label"] for r in predictions]
        result = dict(configuration=f"{category}/shot_1/seed_{seed}", category=category,
                      seed=seed, shot=1, references=ref_lists[str(seed)], threshold=threshold,
                      test_count=len(labels), normal_count=labels.count(0), anomaly_count=labels.count(1),
                      pca_components=params[seed]["k"], memory_bank_ms=fit_ms[seed],
                      image_auroc=float(roc_auc_score(labels, [r["score"] for r in predictions])),
                      pixel_auroc=pixel_auc, pixel_backend_details=details, peak_gpu_memory_mib=peak,
                      mean_inference_ms=float(np.mean([r["inference_ms"] for r in predictions])))
        write_json(directory / "metrics.json", result)
        print(f"COMPLETE {category} seed {seed} image {result['image_auroc']:.5f} pixel {pixel_auc:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="giant")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Pinned local Hugging Face snapshot")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--allow-image-root", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/visa_1cls.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.72)
    args = parser.parse_args()
    backbone = BACKBONES[args.backbone]
    if not 0 < args.gpu_memory_fraction <= 1:
        parser.error("Invalid GPU cap")
    if set(args.seeds) - {0, 1, 2} or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique course seeds from 0, 1, 2")
    if git_commit(args.upstream) != UPSTREAM or subprocess.check_output(
            ["git", "-C", str(args.upstream), "status", "--porcelain", "--untracked-files=no"]).strip():
        parser.error("Clean tracked files at the pinned SubspaceAD revision are required")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "2"
    sys.path.insert(0, str(args.upstream.resolve() / "src"))
    import cv2
    import fcntl
    import numpy as np
    import torch
    import transformers
    from subspacead.core.extractor import FeatureExtractor
    from PIL import __version__ as pil_version
    if not torch.cuda.is_available():
        parser.error("This matrix uses the CUDA reference implementation")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    identity = manifest.pop("manifest_id")
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != identity:
        parser.error("Manifest checksum mismatch")
    categories = args.categories or list(manifest["categories"])
    if set(categories) - set(manifest["categories"]) or len(categories) != len(set(categories)):
        parser.error("Unknown or duplicate categories")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if digest(args.checkpoint / "model.safetensors") != backbone.weights_sha256:
            parser.error("Unexpected weights checksum")
        metadata = dict(method="SubspaceAD", upstream=UPSTREAM, manifest_id=identity,
                        weight_sha256=backbone.weights_sha256, pretrained_model=backbone.name,
                        checkpoint_config_sha256=digest(args.checkpoint / "config.json"),
                        processor_sha256=digest(args.checkpoint / "preprocessor_config.json"),
                        script_sha256=digest(Path(__file__)), gpu=torch.cuda.get_device_name(),
                        torch=str(torch.__version__), transformers=transformers.__version__,
                        opencv=cv2.__version__, numpy=np.__version__, pillow=pil_version,
                        resolution=backbone.resolution, layers=list(backbone.layers),
                        aug_count=30, augmentation_seed=AUGMENTATION_SEED,
                        batch_size=1, pca_ev=0.99, score_method="reconstruction", image_aggregation="mtop1p",
                        inference_ms_scope="RGB decode, shared same-image extraction + individual PCA score, official map, aggregation",
                        peak_gpu_scope="PyTorch allocated during calibration and test, before pixel evaluation",
                        pixel_geometry=f"official {backbone.resolution} square map -> bilinear original size; all tests; raw float32")
        meta = args.output / "protocol.json"
        if meta.exists() and json.loads(meta.read_text()) != metadata:
            parser.error("Run provenance differs; choose a separate output")
        write_json(meta, metadata)
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        extractor = FeatureExtractor(str(args.checkpoint))
        def checked(path):
            return manifest_path(args.data_root, path, args.allow_image_root)
        for category in categories:
            run_category(args, category, manifest["categories"][category], checked, extractor, backbone)


if __name__ == "__main__":
    main()
