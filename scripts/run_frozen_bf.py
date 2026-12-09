"""Fixed, normal-only B/C/E/F ablations on a frozen ViT-S/14 fusion backbone.

Local subspaces borrow the modeling idea of LocalSubspaceAD, not its exact setup.
CutPaste is used only to fit a small scoring head; no test labels enter fitting.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '2'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VARIANTS = ['fusion', 'foreground_bank', 'coreset', 'global_subspace',
            'local_subspaces', 'joint_nn_subspace', 'synthetic_head', 'density_normalized']


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def pca_fit(x, variance=.99):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    centered = x-mean
    covariance = centered.T @ centered / max(1, len(x)-1)
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values[::-1], 0)
    count = int(np.searchsorted(np.cumsum(values), variance*values.sum())+1)
    count = min(count, len(values)-1, len(x)-1)
    return mean.astype('float32'), vectors[:, ::-1][:, :max(1, count)].astype('float32')


def cutpaste(image, rng):
    """Synthetic rectangle and its exact pixel mask; no real defect is used."""
    import numpy as np
    height, width = image.shape[:2]
    h = int(rng.integers(max(14, height//30), max(15, height//8)))
    w = int(rng.integers(max(14, width//30), max(15, width//8)))
    sy, sx = int(rng.integers(height-h)), int(rng.integers(width-w))
    ty, tx = int(rng.integers(height-h)), int(rng.integers(width-w))
    out = image.copy()
    patch = image[sy:sy+h, sx:sx+w].astype(float)
    patch = np.clip(patch*rng.uniform(.65, 1.35)+rng.uniform(-30, 30), 0, 255)
    out[ty:ty+h, tx:tx+w] = patch.astype('uint8')
    mask = np.zeros((height, width), dtype='uint8')
    mask[ty:ty+h, tx:tx+w] = 1
    return out, mask


class Models:
    def __init__(self, inspector, paths, seed):
        import numpy as np
        import torch
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.linear_model import LogisticRegression
        from src.part2.gpu_index import ExactGPUIndex
        rng = np.random.default_rng(seed)
        self.inspector = inspector
        self.device = inspector.device
        self.bank = inspector.index.bank.detach().cpu().numpy()
        foreground = []
        for path in paths:
            rgb = inspector.read_rgb(path)
            for rotated in inspector.utils.augment_image(rgb):
                features, mask, _ = self.extract(rotated)
                foreground.append(features[mask])
        fg = np.concatenate(foreground)
        if not len(fg):
            raise ValueError('Foreground bank is empty')
        self.fg_index = ExactGPUIndex(fg, self.device)
        # Random projected farthest-point selection: fixed cap, no AUROC tuning.
        count = min(1024, max(1, len(self.bank)//10))
        projection = rng.normal(size=(self.bank.shape[1], 32)).astype('float32')/np.sqrt(32)
        projected = torch.as_tensor(self.bank @ projection, device=self.device)
        nearest = torch.full((len(projected),), torch.inf, device=self.device)
        chosen, current = [], 0
        for _ in range(count):
            chosen.append(current)
            distance = ((projected-projected[current])**2).sum(1)
            nearest = torch.minimum(nearest, distance)
            nearest[current] = -1
            current = int(nearest.argmax())
        self.core_index = ExactGPUIndex(self.bank[chosen], self.device)
        # Fit only reference features; the deterministic sample bounds CPU cost.
        subset = self.bank[rng.choice(len(self.bank), min(16000, len(self.bank)), replace=False)]
        clustering = MiniBatchKMeans(n_clusters=8, random_state=seed, n_init=3,
                                    batch_size=1024).fit(subset)
        assignments = clustering.predict(subset)
        self.centers = torch.as_tensor(clustering.cluster_centers_, device=self.device)
        radii = []
        self.local = []
        for i, center in enumerate(clustering.cluster_centers_):
            group = subset[assignments == i]
            radii.append(float(np.sqrt(np.mean(np.sum((group-center)**2, axis=1)))) if len(group) else 1.)
            if len(group) >= 4:
                self.local.append(self.to_device(pca_fit(group)))
        self.radii = np.maximum(radii, .01)
        self.global_model = self.to_device(pca_fit(subset))
        # Only the logistic head is fitted. Four image-space pseudo defects/ref.
        train_x, train_y = [], []
        for path in paths:
            rgb = inspector.read_rgb(path)
            for _ in range(4):
                synthetic, truth = cutpaste(rgb, rng)
                features, mask, grid = self.extract(synthetic)
                h, w = synthetic.shape[:2]
                from src.part3.multiscale import resize_shape
                import cv2
                shape = resize_shape(h, w, 672)
                labels = cv2.resize(truth.astype('float32'), (shape[1], shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
                labels = labels[:grid[0]*14, :grid[1]*14]
                labels = labels.reshape(grid[0], 14, grid[1], 14).mean((1, 3)).reshape(-1)
                for positive in [False, True]:
                    indices = np.flatnonzero((labels >= .5) if positive else ((labels == 0) & mask))
                    if len(indices):
                        selected = rng.choice(indices, min(128, len(indices)), replace=False)
                        train_x.append(features[selected])
                        train_y.extend([int(positive)]*len(selected))
        if len(set(train_y)) != 2:
            raise ValueError('Synthetic head lacks both training classes')
        head = LogisticRegression(C=1., class_weight='balanced', max_iter=500,
                                  random_state=seed).fit(np.concatenate(train_x), train_y)
        self.head_weight = torch.as_tensor(head.coef_[0].astype('float32'), device=self.device)
        self.head_bias = float(head.intercept_[0])
        self.details = {'references': len(paths), 'bank_patches': len(self.bank),
                        'foreground_patches': len(fg), 'coreset_patches': count,
                        'global_rank': self.global_model[1].shape[1],
                        'local_ranks': [p[1].shape[1] for p in self.local],
                        'synthetic_samples': len(train_y), 'synthetic_positive': sum(train_y),
                        'head_iterations': head.n_iter_.tolist()}

    def to_device(self, model):
        import torch
        return tuple(torch.as_tensor(x, device=self.device) for x in model)

    def extract(self, rgb):
        import numpy as np
        tensor, grid = self.inspector.backbone.prepare_image(rgb)
        features = self.inspector.backbone.extract_features(tensor).astype('float32')
        mask = np.asarray(self.inspector.backbone.compute_background_mask(
            features, grid, threshold=10, masking_type=True), dtype=bool).reshape(-1)
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        features = np.ascontiguousarray(features/np.maximum(norm, 1e-12))
        return features, mask, grid

    @staticmethod
    def residual(query, model):
        mean, vectors = model
        centered = query-mean
        # Orthogonal residual energy, bounded below to remove roundoff negatives.
        return ((centered*centered).sum(1)-((centered @ vectors)**2).sum(1)).clamp(min=0)

    def predict(self, path):
        import numpy as np
        import torch
        rgb = self.inspector.read_rgb(path)
        features, mask, grid = self.extract(rgb)
        query = torch.as_tensor(features[mask], device=self.device)
        base, matches = self.inspector.index.search(features[mask])
        base = base.reshape(-1)/2
        fg, _ = self.fg_index.search(features[mask])
        core, _ = self.core_index.search(features[mask])
        distances = torch.cdist(query, self.centers)
        clusters = distances.argmin(1).cpu().numpy()
        local = torch.stack([self.residual(query, p) for p in self.local]).min(0).values
        head = torch.sigmoid(query @ self.head_weight+self.head_bias)
        outputs = {'fusion': base, 'foreground_bank': fg.reshape(-1)/2,
                   'coreset': core.reshape(-1)/2,
                   'global_subspace': self.residual(query, self.global_model).cpu().numpy(),
                   'local_subspaces': local.cpu().numpy(),
                   'joint_nn_subspace': np.sqrt(base*local.cpu().numpy()/2),
                   'synthetic_head': head.cpu().numpy(),
                   'density_normalized': base/self.radii[clusters]}
        result = {}
        for name, values in outputs.items():
            out = np.zeros(len(features), dtype='float32')
            out[mask] = values
            if not np.isfinite(out).all() or np.any(out < 0):
                raise ValueError('Invalid scores '+name)
            result[name] = out.reshape(grid)
        return result


def wait_capacity():
    import subprocess
    while True:
        snapshot = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free,utilization.gpu',
                                            '--format=csv,noheader,nounits'], text=True).strip()
        if int(snapshot.splitlines()[0].split(',')[0]) >= 8192:
            return snapshot
        print('WAIT_GPU', snapshot, flush=True)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['data-root', 'upstream', 'dinov2', 'weights', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--shots', type=int, nargs='+', default=[1, 8])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--categories', nargs='+')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from src.part2.inspector import AnomalyDINOInspector, image_score
    from src.part2.gpu_metrics import gpu_pixel_auc_positive_keys
    from src.part3.multiscale import attach_multiscale
    import fcntl
    import subprocess
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((ROOT/'manifests/visa_1cls.json').read_text())
    from scripts.run_part2 import manifest_path
    def checked(relative):
        return manifest_path(args.data_root, relative, [Path('/data/disk1/shared/aiaa3201')])
    source = json.loads((ROOT/'results/tables/part3_multiscale/sources.json').read_text())['fusion448_672']
    for folder, expected in [(args.upstream, source['upstream_commit']), (args.dinov2, source['dinov2_commit'])]:
        actual = subprocess.check_output(['git', '-c', f'safe.directory={folder.resolve()}', '-C', str(folder),
                                          'rev-parse', 'HEAD'], text=True).strip()
        if actual != expected:
            raise ValueError('Unexpected upstream revision')
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != source['weights_sha256']:
        raise ValueError('Unexpected weights')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    inspector = AnomalyDINOInspector(args.upstream, args.dinov2, args.weights, 'cuda:0',
                                     resolution=672, knn_backend='torch-gpu')
    attach_multiscale(inspector.backbone)
    inspector.backbone.model.requires_grad_(False)
    assert not any(p.requires_grad for p in inspector.backbone.model.parameters())
    protocol = {'backbone': 'frozen dinov2_vits14', 'resolution': [448, 672],
                'variants': VARIANTS, 'shots': args.shots, 'seeds': args.seeds,
                'smoke': args.smoke, 'manifest_id': manifest['manifest_id'],
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'selection': 'fixed methods before new test evaluation; no automatic winner selection',
                'calibration': '20 normal training images used only for thresholds and selective decisions',
                'fixed_design': {'local_clusters': 8, 'pca_variance': .99, 'coreset_cap': 1024,
                                 'coreset_fraction': .1, 'synthetic_per_ref': 4, 'head_C': 1.},
                'test_use': 'post-development evaluation; familiar categories, not an independent holdout',
                'D_status': 'not implemented; requires external AnomalyCLIP weights; no visual proxy called text fusion',
                'device': torch.cuda.get_device_name(), 'started_utc': __import__('datetime').datetime.now(
                    __import__('datetime').timezone.utc).isoformat(),
                'upstream_commit': source['upstream_commit'], 'dinov2_commit': source['dinov2_commit'],
                'weights_sha256': source['weights_sha256'],
                'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((ROOT/'src').rglob('*.py'))}}
    old = args.output/'protocol.json'
    if old.exists() and json.loads(old.read_text())['script_sha256'] != protocol['script_sha256']:
        raise ValueError('Different script in existing output')
    save(old, protocol)
    all_results = []
    for category in args.categories or manifest['categories']:
        item = manifest['categories'][category]
        for shot in args.shots:
            for seed in args.seeds:
                directory = args.output/category/f'shot_{shot}'/f'seed_{seed}'
                if (directory/'metrics.json').exists():
                    all_results.extend(json.loads((directory/'metrics.json').read_text()))
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                before = wait_capacity()
                np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
                refs = item['references'][str(shot)][str(seed)]
                assert len(refs) == shot and not set(refs) & set(item['calibration'])
                print('FIT', category, shot, seed, flush=True)
                torch.cuda.reset_peak_memory_stats()
                inspector.fit_references([checked(x) for x in refs], seed)
                models = Models(inspector, [checked(x) for x in refs], seed)
                calibration = {v: [] for v in VARIANTS}
                for relative in item['calibration']:
                    for name, patch in models.predict(checked(relative)).items():
                        calibration[name].append(image_score(patch))
                save(directory/'fit.json', dict(models.details, references=refs, calibration=calibration,
                                                gpu_before=before))
                tests = item['tests']
                if args.smoke:
                    tests = [next(x for x in tests if x['label'] == label) for label in [0, 1]]
                grids, predictions = {v: [] for v in VARIANTS}, []
                for n, test in enumerate(tests):
                    torch.cuda.synchronize(); start = time.perf_counter()
                    state = np.random.get_state()
                    outputs = models.predict(checked(test['image_path']))
                    torch.cuda.synchronize()
                    if n == 0:
                        after = np.random.get_state()
                        np.random.set_state(state)
                        baseline = inspector.predict(checked(test['image_path']), render_map=False)
                        np.random.set_state(after)
                        delta = float(np.max(np.abs(outputs['fusion']-baseline['patch_map'])))
                        if delta > 2e-6:
                            raise ValueError('Unchanged fusion parity failed: '+str(delta))
                        save(directory/'baseline_parity.json', {'max_patch_delta': delta})
                    for name, patch in outputs.items():
                        score = image_score(patch)
                        threshold = float(np.quantile(calibration[name], .95))
                        predictions.append(dict(method=name, image_path=test['image_path'],
                                                label=test['label'], score=score, threshold=threshold,
                                                decision='NG' if score > threshold else 'OK'))
                        grids[name].append(patch)
                    if n % 25 == 0:
                        print('SCORED', category, shot, seed, n+1, len(tests), flush=True)
                with (directory/'predictions.csv').open('w', newline='') as out:
                    writer = csv.DictWriter(out, fieldnames=list(predictions[0]))
                    writer.writeheader(); writer.writerows(predictions)
                np.savez_compressed(directory/'patch_maps.npz', **{k: np.stack(v) for k, v in grids.items()})
                shared_peak = torch.cuda.max_memory_allocated()/2**20
                rows = []
                for name in VARIANTS:
                    selected = [p for p in predictions if p['method'] == name]
                    def pairs():
                        for patch, test in zip(grids[name], tests):
                            with Image.open(checked(test['image_path'])) as im:
                                height, width = im.height, im.width
                            scores = inspector.utils.dists2map(patch, (height, width, 3)).astype('float32')
                            if test['mask_path']:
                                with Image.open(checked(test['mask_path'])) as im:
                                    truth = np.asarray(im) > 0
                            else:
                                truth = np.zeros((height, width), dtype=bool)
                            yield scores, truth
                    pixel, _ = gpu_pixel_auc_positive_keys(pairs, 'cuda:0', .15)
                    scores = np.array([p['score'] for p in selected])
                    labels = np.array([p['label'] for p in selected])
                    threshold = float(np.quantile(calibration[name], .95))
                    margin_scale = max(float(np.subtract(*np.quantile(calibration[name], [.75, .25]))), 1e-8)
                    selective = []
                    for band in [0., .5, 1.]:
                        accepted = abs(scores-threshold) >= band*margin_scale
                        selective.append({'normal_IQR_band': band, 'coverage': float(accepted.mean()),
                                          'error_on_accepted': float(((scores[accepted] > threshold) != labels[accepted]).mean())
                                          if accepted.any() else None})
                    row = dict(category=category, shot=shot, seed=seed, method=name, test_count=len(tests),
                               image_auroc=float(roc_auc_score(labels, scores)), pixel_auroc=pixel,
                               fpr=float((scores[labels == 0] > threshold).mean()),
                               fnr=float((scores[labels == 1] <= threshold).mean()), selective=selective,
                               shared_all_methods_peak_before_evaluation_mib=shared_peak)
                    rows.append(row)
                    print('RESULT', json.dumps(row), flush=True)
                save(directory/'metrics.json', rows)
                all_results.extend(rows)
                save(args.output/'completed.json', all_results)
                del models
                gc.collect(); torch.cuda.empty_cache()
    summary = []
    for shot in args.shots:
        for name in VARIANTS:
            group = [r for r in all_results if r['shot'] == shot and r['method'] == name]
            seed_means = {}
            for metric in ['image_auroc', 'pixel_auroc', 'fpr', 'fnr']:
                values = [float(np.mean([r[metric] for r in group if r['seed'] == s])) for s in args.seeds]
                seed_means[metric] = {'mean': float(np.mean(values)), 'population_sd': float(np.std(values)),
                                      'per_seed_category_macro': values}
            summary.append(dict(shot=shot, method=name, configurations=len(group), metrics=seed_means))
    save(args.output/'summary.json', summary)
    save(args.output/'status.json', {'status': 'completed', 'configurations': len(all_results)//len(VARIANTS),
                                     'variant_results': len(all_results), 'smoke': args.smoke})
    print('COMPLETED', len(all_results), flush=True)


if __name__ == '__main__':
    main()
