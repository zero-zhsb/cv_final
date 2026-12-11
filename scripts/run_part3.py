"""Preregistered Part 3 layer ablation with unchanged Part 2 preprocessing and evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
from datetime import datetime, timezone

# Set before importing numerical libraries; these apply only to this process.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def git_commit(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def manifest_path(root: Path, relative: str, allowed_roots=()) -> Path:
    path = (root / relative).resolve(strict=True)
    if not any(path.is_relative_to(base.resolve(strict=True)) for base in [root, *allowed_roots]):
        raise ValueError(f"Image escapes approved roots: {relative}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True,
                        choices=["layer12", "layer6", "fusion6_12", "scale672", "fusion448_672", "fusion448_672_neighborhood"])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/visa_1cls.json")
    parser.add_argument("--upstream", type=Path, default=ROOT / "third_party/AnomalyDINO")
    parser.add_argument("--dinov2-repo", type=Path, default=ROOT / "third_party/dinov2")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/dinov2_vits14_pretrain.pth")
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing runs are never overwritten")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--shots", type=int, nargs="+", default=[1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--map-storage", choices=["full", "patch"], default="full")
    parser.add_argument("--knn-backend", choices=["cpu-faiss", "torch-gpu"], default="cpu-faiss")
    parser.add_argument("--warmup-iters", type=int, default=25)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.15, help="Per-process PyTorch allocator cap; does not reserve this fraction")
    parser.add_argument("--allow-image-root", type=Path, action="append", default=[], help="Approved read-only image root when prepared data uses symlinks")
    parser.add_argument("--limit-per-class", type=int, help="Smoke test only: at most N normal + N abnormal test images; no AUROC claim")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new run directory")
    if args.threads < 1 or (args.limit_per_class is not None and args.limit_per_class < 1):
        parser.error("Threads and limits must be positive")
    if args.warmup_iters < 0 or not 0 < args.gpu_memory_fraction <= 1:
        parser.error("Invalid warmup count or GPU memory fraction")
    if args.knn_backend == "torch-gpu" and not args.device.startswith("cuda"):
        parser.error("torch-gpu search requires --device cuda:0")
    neighborhood = args.variant == "fusion448_672_neighborhood"
    if neighborhood and args.knn_backend != "torch-gpu":
        parser.error("Neighborhood reranking requires the exact GPU backend")
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[name] = str(args.threads)
    import numpy as np
    import torch
    from src.part2.inspector import AnomalyDINOInspector, UPSTREAM_COMMIT
    from src.part3.inspector import MultilayerInspector
    from src.part3.multiscale import attach_multiscale
    multiscale_study = args.variant in {"scale672", "fusion448_672"} or neighborhood
    protocol_path = ROOT / "configs" / (
        "part3_multiscale_protocol.json" if multiscale_study else "part3_protocol.json"
    )
    resolution = 672 if multiscale_study else 448
    sources = [
        ROOT / "scripts/run_part3.py", ROOT / "src/part3/inspector.py",
        ROOT / "src/part3/features.py", protocol_path, ROOT / "src/part2/inspector.py",
        ROOT / "src/part2/maps.py", ROOT / "src/part2/gpu_index.py",
    ]
    if multiscale_study:
        sources.append(ROOT / "src/part3/multiscale.py")
    if neighborhood:
        from src.part3.neighborhood import CANDIDATES, CONTEXT_WEIGHT, NeighborhoodInspector
        sources.append(ROOT / "src/part3/neighborhood.py")
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, args.device)
    def checked_image(relative):
        return manifest_path(args.data_root, relative, args.allow_image_root)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_id = manifest["manifest_id"]
    payload = {k: v for k, v in manifest.items() if k != "manifest_id"}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != manifest_id:
        parser.error("Manifest hash mismatch")
    if git_commit(args.upstream) != UPSTREAM_COMMIT:
        parser.error("AnomalyDINO must match the pinned upstream commit")
    if subprocess.check_output(["git", "-C", str(args.upstream), "status", "--porcelain"], text=True).strip():
        parser.error("Upstream checkout is modified; use the clean pinned source")
    categories = args.categories or list(manifest["categories"])
    if len(set(categories)) != len(categories) or len(set(args.shots)) != len(args.shots) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate categories/shots/seeds")
    if not set(categories) <= set(manifest["categories"]) or not set(args.shots) <= set(manifest["shots"]) or not set(args.seeds) <= set(manifest["seeds"]):
        parser.error("Requested configuration is outside the manifest")
    # Validate every requested reference/calibration path before loading weights.
    for category in categories:
        item = manifest["categories"][category]
        if len(item["calibration"]) != 20:
            parser.error("Each category needs exactly 20 calibration images")
        for shot in args.shots:
            for seed in args.seeds:
                refs = item["references"][str(shot)][str(seed)]
                if (len(refs) != shot or len(set(refs)) != shot
                        or set(refs) & set(item["calibration"])
                        or not set(refs) <= set(item["eligible_normal"])):
                    parser.error("Reference/calibration protocol violated")
                for relative in refs + item["calibration"]:
                    if not relative.startswith(f"{category}/train/good/"):
                        parser.error("References/calibration must be normal training images")
                    checked_image(relative)
    args.output.mkdir(parents=True)
    metadata = {"status": "running", "method": f"anomalydino_{args.variant}", "run_id": args.output.name,
                "manifest_id": manifest_id, "code_commit": git_commit(ROOT),
                "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
                "code_dirty": bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()),
                "upstream_commit": UPSTREAM_COMMIT, "dinov2_commit": git_commit(args.dinov2_repo),
                "weights_sha256": digest(args.weights), "device": args.device,
                "torch": torch.__version__, "cuda_build": torch.version.cuda,
                "variant": args.variant, "protocol": json.loads(protocol_path.read_text()), "model": "dinov2_vits14", "resolution": resolution, "preprocess": "agnostic",
                "precision": "float32", "faiss": "cpu" if args.knn_backend == "cpu-faiss" else "CPU normalization only",
                "knn_backend": args.knn_backend, "knn_search": "exhaustive squared L2, k=1, no approximate search", "threads": args.threads,
                "map_storage": args.map_storage, "warmup_iters": args.warmup_iters,
                "gpu_memory_fraction_cap": args.gpu_memory_fraction if args.device.startswith("cuda") else None,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "allowed_image_roots": [str(p.resolve()) for p in args.allow_image_root],
                "cache": "none", "categories": categories, "shots": args.shots, "seeds": args.seeds,
                "partial_smoke_test": args.limit_per_class is not None,
                "inference_time_scope": "synchronized RGB read, transforms, features, PCA mask, configured exact kNN; excludes map rendering/export",
                "peak_gpu_memory_scope": "peak PyTorch allocated bytes: model, CUDA bank/search if enabled, and inference; excludes driver/context allocations",
                "notes": "Shared GPU performance must be measured in a coordinated slot. Metrics are a separate evaluation step."}
    if neighborhood:
        metadata["knn_search"] = "exact appearance shortlist, then minimum combined squared-L2 distance"
        metadata["neighborhood_reranking"] = {"candidates": CANDIDATES, "context_window": [3, 3],
                                               "context_weight": CONTEXT_WEIGHT, "exploratory": True}
    run_path = args.output / "run.json"
    def write_json(path, value):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    def save_status():
        write_json(run_path, metadata)
    def observe_gpu(phase, configuration):
        if not args.device.startswith("cuda"):
            return
        observation = {"phase": phase, "configuration": configuration,
                       "at_utc": datetime.now(timezone.utc).isoformat()}
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=5)
            observation["device_snapshot"] = result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            observation["device_snapshot"] = "unavailable"
        metadata.setdefault("gpu_observations", []).append(observation)
    save_status()
    try:
        common = (args.upstream, args.dinov2_repo, args.weights, args.device)
        options = {"threads": args.threads, "knn_backend": args.knn_backend}
        if multiscale_study:
            inspector_class = NeighborhoodInspector if neighborhood else AnomalyDINOInspector
            inspector = inspector_class(*common, resolution=resolution, **options)
            inspector.backbone.model.requires_grad_(False)
            if args.variant != "scale672":
                attach_multiscale(inspector.backbone)
        else:
            inspector = MultilayerInspector(*common, variant=args.variant, **options)
        fields = ["run_id", "method", "manifest_id", "category", "shot", "seed", "image_path", "mask_path", "label", "score", "map_path", "threshold", "decision", "inference_ms"]
        with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            thresholds, calibration_rows, configurations = {}, [], []
            for category in categories:
                item = manifest["categories"][category]
                tests = item["tests"]
                if args.limit_per_class is not None:
                    tests = [x for label in [0, 1] for x in [t for t in tests if t["label"] == label][:args.limit_per_class]]
                for shot in args.shots:
                    for seed in args.seeds:
                        key = f"{category}/shot_{shot}/seed_{seed}"
                        if shutil.disk_usage(args.output).free < 1024**3:
                            raise RuntimeError("Less than 1 GiB free; safely stopping our run")
                        print(f"START {key}: {len(tests)} test images", flush=True)
                        observe_gpu("start", key)
                        if args.device.startswith("cuda"):
                            torch.cuda.reset_peak_memory_stats(args.device)
                        refs = item["references"][str(shot)][str(seed)]
                        # Warm up with a reference without accessing calibration/test labels.
                        for _ in range(args.warmup_iters):
                            tensor, _ = inspector.backbone.prepare_image(str(checked_image(refs[0])))
                            inspector.backbone.extract_features(tensor)
                        inspector.fit_references([checked_image(p) for p in refs], seed)
                        state = np.random.get_state()
                        scores = []
                        for path in item["calibration"]:
                            prediction = inspector.predict(checked_image(path), render_map=False)
                            scores.append(prediction["score"])
                            calibration_rows.append({"configuration": key, "image_path": path, "score": prediction["score"]})
                        # Calibration must not change the randomized PCA sequence for test maps.
                        np.random.set_state(state)
                        threshold = float(np.quantile(scores, 0.95, method="linear"))
                        thresholds[key] = {"threshold": threshold, "references": refs, "calibration": item["calibration"]}
                        for index, sample in enumerate(tests):
                            prediction = inspector.predict(checked_image(sample["image_path"]), render_map=args.map_storage == "full")
                            relative = Path("maps") / key / Path(sample["image_path"]).parent.name / (Path(sample["image_path"]).stem + ".npz")
                            output_map = args.output / relative
                            output_map.parent.mkdir(parents=True, exist_ok=True)
                            archive = {"patch_map": prediction["patch_map"], "image_shape": np.asarray(prediction["image_shape"], dtype=np.int32)}
                            if args.map_storage == "full":
                                archive["anomaly_map"] = prediction["anomaly_map"]
                            np.savez_compressed(output_map, **archive)
                            writer.writerow({"run_id": args.output.name, "method": f"anomalydino_{args.variant}", "manifest_id": manifest_id,
                                "category": category, "shot": shot, "seed": seed, "image_path": sample["image_path"],
                                "mask_path": sample["mask_path"] or "", "label": sample["label"], "score": prediction["score"],
                                "map_path": relative.as_posix(), "threshold": threshold,
                                "decision": "NG" if prediction["score"] > threshold else "OK", "inference_ms": prediction["inference_ms"]})
                            handle.flush()
                            if index % 25 == 0:
                                print(f"PROGRESS {key} {index+1}/{len(tests)}", flush=True)
                        configurations.append({"configuration": key, "memory_bank_ms": inspector.bank_ms,
                            "test_count": len(tests), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                            "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(args.device) / 1024**2 if args.device.startswith("cuda") else None})
                        metadata["configurations"] = configurations
                        observe_gpu("end", key)
                        write_json(args.output / "thresholds.json", thresholds)
                        write_json(args.output / "calibration.json", calibration_rows)
                        save_status()
            metadata["configurations"] = configurations
        metadata["status"] = "completed"
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_status()
    print(f"Completed {args.output}; evaluate with the shared course evaluator.", flush=True)


if __name__ == "__main__":
    main()
