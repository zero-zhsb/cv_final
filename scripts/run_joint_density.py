"""Test fixed density correction of joint NN/subspace scores using saved maps.

The three single-module controls are carried forward from a verified full run.
Only normal-reference fits and 20 normal calibration predictions are repeated.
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

for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '2'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_frozen_bf import Models, save, wait_capacity

CONTROLS = ['fusion', 'joint_nn_subspace', 'density_normalized']
METHOD = 'joint_density'


def combine(base, joint, density):
    """sqrt((d_nn / radius) * residual / 2), reconstructed from stored scores."""
    import numpy as np
    base, joint, density = [np.asarray(x, dtype=np.float64) for x in (base, joint, density)]
    if not (base.shape == joint.shape == density.shape):
        raise ValueError('Different patch grids')
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (base, joint, density)):
        raise ValueError('Invalid component map')
    factor = np.divide(density, base, out=np.zeros_like(base), where=base > 0)
    return (joint*np.sqrt(factor)).astype('float32')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source-run', 'output', 'data-root', 'upstream', 'dinov2', 'weights']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    import fcntl
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from src.part2.inspector import AnomalyDINOInspector, image_score
    from src.part2.gpu_metrics import gpu_pixel_auc_positive_keys
    from src.part3.multiscale import attach_multiscale
    from scripts.run_part2 import manifest_path

    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = json.loads((args.source_run/'protocol.json').read_text())
    status = json.loads((args.source_run/'status.json').read_text())
    assert status['status'] == 'completed' and status['configurations'] == 36 and not status['smoke']
    previous = ROOT/'scripts/run_frozen_bf.py'
    assert hashlib.sha256(previous.read_bytes()).hexdigest() == source['script_sha256']
    for relative, expected in source['source_sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected
    assert hashlib.sha256(args.weights.read_bytes()).hexdigest() == source['weights_sha256']
    manifest = json.loads((ROOT/'manifests/visa_1cls.json').read_text())
    assert manifest['manifest_id'] == source['manifest_id']
    def checked(relative):
        return manifest_path(args.data_root, relative, [Path('/data/disk1/shared/aiaa3201')])
    protocol = {'method': METHOD, 'controls': CONTROLS, 'source_run': str(args.source_run.resolve()),
                'source_protocol_sha256': hashlib.sha256((args.source_run/'protocol.json').read_bytes()).hexdigest(),
                'manifest_id': manifest['manifest_id'], 'backbone': 'frozen dinov2_vits14',
                'resolution': [448, 672], 'shots': [1, 8], 'seeds': [0, 1, 2], 'smoke': args.smoke,
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'formula': 'joint_score * sqrt(density_score / original_nn_score); zero where nn=0',
                'fixed_before_run': True, 'parameter_search': False,
                'calibration': '20 normal images, threshold only; repeated component scores checked against source',
                'controls_evaluation': 'carried forward, not independently remeasured',
                'new_test_maps': 'algebraic composition of original-resolution-independent float32 patch scores',
                'test_role': 'exploratory follow-up on familiar test set; not independent confirmation'}
    if (args.output/'protocol.json').exists():
        assert json.loads((args.output/'protocol.json').read_text()) == protocol
    save(args.output/'protocol.json', protocol)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    inspector = AnomalyDINOInspector(args.upstream, args.dinov2, args.weights, 'cuda:0',
                                     resolution=672, knn_backend='torch-gpu')
    attach_multiscale(inspector.backbone)
    inspector.backbone.model.requires_grad_(False)
    assert not any(p.requires_grad for p in inspector.backbone.model.parameters())
    all_rows = []
    keys = [(c, shot, seed) for c in manifest['categories'] for shot in [1, 8] for seed in range(3)]
    if args.smoke:
        keys = [('cashew', 1, 0)]
    for category, shot, seed in keys:
        target = args.output/category/f'shot_{shot}'/f'seed_{seed}'
        if (target/'metrics.json').exists():
            all_rows.extend(json.loads((target/'metrics.json').read_text()))
            continue
        print('FIT', category, shot, seed, flush=True)
        wait_capacity()
        np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
        item = manifest['categories'][category]
        refs = item['references'][str(shot)][str(seed)]
        assert len(refs) == shot and not set(refs) & set(item['calibration'])
        source_dir = args.source_run/category/f'shot_{shot}'/f'seed_{seed}'
        fit = json.loads((source_dir/'fit.json').read_text())
        assert fit['references'] == refs
        inspector.fit_references([checked(x) for x in refs], seed)
        models = Models(inspector, [checked(x) for x in refs], seed)
        calibration, component_scores = [], {name: [] for name in CONTROLS}
        for relative in item['calibration']:
            out = models.predict(checked(relative))
            calibration.append(image_score(combine(out['fusion'], out['joint_nn_subspace'], out['density_normalized'])))
            for name in CONTROLS:
                component_scores[name].append(image_score(out[name]))
        max_delta = max(float(np.max(np.abs(np.array(component_scores[name])-fit['calibration'][name])))
                        for name in CONTROLS)
        if max_delta > 2e-6:
            raise ValueError('Source calibration parity failed '+str(max_delta))
        threshold = float(np.quantile(calibration, .95))
        save(target/'fit.json', {'references': refs, 'calibration': calibration, 'threshold': threshold,
                                 'max_control_calibration_delta': max_delta})
        # No test-image features or defect masks are used to fit the new score.
        with np.load(source_dir/'patch_maps.npz') as cache:
            grids = combine(cache['fusion'], cache['joint_nn_subspace'], cache['density_normalized'])
        tests = item['tests']
        with (source_dir/'predictions.csv').open() as f:
            previous_rows = [r for r in csv.DictReader(f) if r['method'] == 'fusion']
        assert [r['image_path'] for r in previous_rows] == [r['image_path'] for r in tests]
        assert len(grids) == len(tests)
        selected = list(range(len(tests)))
        if args.smoke:
            selected = [next(i for i,t in enumerate(tests) if t['label'] == label) for label in [0, 1]]
        tests = [tests[i] for i in selected]
        grids = grids[selected]
        predictions = [dict(image_path=t['image_path'], label=t['label'], score=image_score(g),
                            threshold=threshold, decision='NG' if image_score(g)>threshold else 'OK')
                       for g,t in zip(grids, tests)]
        target.mkdir(parents=True, exist_ok=True)
        with (target/'predictions.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
            writer.writeheader(); writer.writerows(predictions)
        np.savez_compressed(target/'patch_maps.npz', joint_density=grids)
        # Release all experimental scoring models before exact full-image evaluation.
        del models
        gc.collect(); torch.cuda.empty_cache()
        def pairs():
            for grid, test in zip(grids, tests):
                with Image.open(checked(test['image_path'])) as im:
                    h,w = im.height, im.width
                scores = inspector.utils.dists2map(grid, (h,w,3)).astype('float32')
                if test['mask_path']:
                    with Image.open(checked(test['mask_path'])) as im:
                        truth = np.asarray(im)>0
                else:
                    truth = np.zeros((h,w), dtype=bool)
                yield scores, truth
        pixel, _ = gpu_pixel_auc_positive_keys(pairs, 'cuda:0', .15)
        scores = np.array([p['score'] for p in predictions])
        labels = np.array([p['label'] for p in predictions])
        row = {'category': category, 'shot': shot, 'seed': seed, 'method': METHOD,
               'test_count': len(tests), 'image_auroc': float(roc_auc_score(labels, scores)),
               'pixel_auroc': pixel, 'fpr': float((scores[labels==0]>threshold).mean()),
               'fnr': float((scores[labels==1]<=threshold).mean()), 'source': 'new_composed_scores'}
        rows = [row]
        if not args.smoke:
            controls = json.loads((source_dir/'metrics.json').read_text())
            rows.extend(dict(r, source='verified_previous_run') for r in controls if r['method'] in CONTROLS)
            assert len(rows) == 4
        save(target/'metrics.json', rows)
        all_rows.extend(rows)
        save(args.output/'completed.json', all_rows)
        print('RESULT', json.dumps(row), flush=True)
    summary = []
    for shot in sorted({r['shot'] for r in all_rows}):
        for name in [*CONTROLS, METHOD]:
            group = [r for r in all_rows if r['shot']==shot and r['method']==name]
            if not group:
                continue
            metrics = {}
            for metric in ['image_auroc', 'pixel_auroc', 'fpr', 'fnr']:
                values = [float(np.mean([r[metric] for r in group if r['seed']==s]))
                          for s in sorted({r['seed'] for r in group})]
                metrics[metric] = {'mean': float(np.mean(values)), 'population_sd': float(np.std(values)),
                                   'per_seed_category_macro': values}
            summary.append({'shot': shot, 'method': name, 'configurations': len(group), 'metrics': metrics})
    save(args.output/'summary.json', summary)
    save(args.output/'status.json', {'status': 'completed', 'configurations': len(keys),
                                     'method_results': len(all_rows), 'smoke': args.smoke})
    print('COMPLETED', len(keys), flush=True)


if __name__ == '__main__':
    main()
