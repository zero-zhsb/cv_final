"""Replay saved joint-density/peak maps with fixed top-1% and 2x2 scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from src.part3.extension_scores import local_window_score
from scripts.run_part2 import manifest_path


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=ROOT/'manifests/visa_1cls.json')
    p.add_argument('--allow-image-root', type=Path, action='append', default=[])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text())
    protocol = json.loads((args.run/'protocol.json').read_text())
    status = json.loads((args.run/'status.json').read_text())
    if status['status'] != 'completed' or protocol['smoke'] or protocol['manifest_id'] != manifest['manifest_id']:
        raise ValueError('Need a completed full study with the same manifest')
    original = json.loads((args.run/'completed.json').read_text())
    rows, predictions, sources = [], [], []
    for shot in [1, 8]:
        for category, item in manifest['categories'].items():
            tests = item['tests']
            labels = np.array([t['label'] for t in tests])
            tiny = []
            for t in tests:
                if t['mask_path']:
                    with Image.open(manifest_path(args.data_root, t['mask_path'], args.allow_image_root)) as im:
                        fraction = float((np.asarray(im) > 0).mean())
                    tiny.append(0 < fraction <= .001)
                else:
                    tiny.append(False)
            tiny = np.asarray(tiny)
            for seed in [0, 1, 2]:
                folder = args.run/category/f'shot_{shot}'/f'seed_{seed}'
                path = folder/'patch_maps.npz'
                saved = list(csv.DictReader((folder/'predictions.csv').open()))
                sources.append(dict(path=str(path.relative_to(args.run)), sha256=digest(path),
                                    predictions_sha256=digest(folder/'predictions.csv')))
                with np.load(path, allow_pickle=False) as archive:
                    for base in ['joint_density', 'peak_preserving_diffusion']:
                        maps = archive[base]
                        records = [r for r in saved if r['method'] == base]
                        if len(maps) != len(tests) or len(records) != len(tests):
                            raise ValueError('Saved map count mismatch')
                        if [r['image_path'] for r in records] != [t['image_path'] for t in tests]:
                            raise ValueError('Saved map order mismatch')
                        top = np.array([float(r['score']) for r in records])
                        replay = []
                        for grid in maps:
                            flat = grid.reshape(-1)
                            replay.append(float(np.sort(flat)[-max(1, int(len(flat)*.01)):].mean()))
                        delta = float(np.max(np.abs(top-replay)))
                        if delta > 2e-6:
                            raise ValueError('Saved map/score mismatch')
                        pixel = next(r['pixel_auroc'] for r in original if
                                     (r['shot'], r['category'], r['seed'], r['method']) == (shot, category, seed, base))
                        for rule, scores in [('top1', top), ('local2x2', np.array([local_window_score(g) for g in maps]))]:
                            normal = scores[labels == 0]
                            index = len(normal)-1-int(len(normal)*.05)
                            cutoff = float(np.partition(normal, index)[index])
                            row = dict(shot=shot, category=category, seed=seed, base=base, rule=rule,
                                       n=len(tests), n_tiny=int(tiny.sum()), image_auroc=float(roc_auc_score(labels, scores)),
                                       pixel_auroc=pixel, matched_fpr=float((normal > cutoff).mean()),
                                       matched_fnr=float((scores[labels == 1] <= cutoff).mean()),
                                       matched_tiny_fnr=float((scores[tiny] <= cutoff).mean()) if tiny.any() else None,
                                       saved_score_max_delta=delta)
                            rows.append(row)
                            predictions.extend(dict(shot=shot, category=category, seed=seed, base=base, rule=rule,
                                                    image_path=t['image_path'], label=int(label), tiny=bool(small), score=float(score))
                                               for t, label, small, score in zip(tests, labels, tiny, scores))
                print('DONE', shot, category, seed, flush=True)
    summary = []
    for shot in [1, 8]:
        for base in ['joint_density', 'peak_preserving_diffusion']:
            for rule in ['top1', 'local2x2']:
                group = [r for r in rows if (r['shot'], r['base'], r['rule']) == (shot, base, rule)]
                assert len(group) == 18
                metrics = {}
                for k in ['image_auroc', 'pixel_auroc', 'matched_fpr', 'matched_fnr', 'matched_tiny_fnr']:
                    seed_means = [float(np.mean([r[k] for r in group if r['seed'] == seed and r[k] is not None]))
                                  for seed in [0, 1, 2]]
                    metrics[k] = dict(mean=float(np.mean(seed_means)), population_sd=float(np.std(seed_means)))
                summary.append(dict(shot=shot, base=base, rule=rule, configurations=18, metrics=metrics))
    save(args.output/'completed.json', rows)
    save(args.output/'summary.json', summary)
    with (args.output/'predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader(); writer.writerows(predictions)
    save(args.output/'protocol.json', dict(manifest_id=manifest['manifest_id'], source_protocol_sha256=digest(args.run/'protocol.json'),
         source_code_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__), ROOT/'src/part3/extension_scores.py']},
         sources=sources, selection='exploratory fixed 2x2 rule; familiar test set',
         pixel_auroc='inherited unchanged maps, not re-evaluated', threshold='test FPR cap .05 for evaluation only; no deployment calibration',
         calibration='normal calibration patch maps were not saved; no new calibrated OK/NG threshold claimed'))
    save(args.output/'status.json', dict(status='completed', configurations=36, method_results=len(rows), predictions=len(predictions)))
    print('COMPLETED', len(rows), flush=True)


if __name__ == '__main__':
    main()
