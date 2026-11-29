"""Measure all report methods in one session and save matched diagnostic maps."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ['template', 'part2_448', 'scale672', 'fusion448_672', 'fusion448_672_oas']
CASES = {'candle': ['test/good/0427.JPG'], 'capsules': ['test/bad/066.JPG'],
         'cashew': ['test/bad/044.JPG', 'test/bad/069.JPG', 'test/bad/071.JPG'],
         'chewinggum': ['test/good/467.JPG'], 'pipe_fryum': ['test/good/400.JPG']}


def gpu_snapshot():
    return subprocess.check_output([
        'nvidia-smi', '--query-gpu=memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).strip()


def wait_for_capacity():
    for attempt in range(41):
        snapshot = gpu_snapshot()
        free, utilization = map(int, snapshot.splitlines()[0].split(','))
        if free >= 8192:
            return snapshot
        if attempt == 40:
            raise RuntimeError('Shared GPU remains busy; preserve results and retry later')
        print('WAIT_GPU', snapshot, flush=True)
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--dinov2', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from src.part1.inspector import TemplateInspector
    from src.part2.inspector import AnomalyDINOInspector
    from src.part3.multiscale import attach_multiscale
    from src.part3.oas import OASInspector

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15, 0)
    manifest = json.loads((ROOT/'manifests/visa_1cls.json').read_text())
    source = json.loads((ROOT/'results/tables/part3_multiscale/sources.json').read_text())['fusion448_672']
    for folder, expected in [(args.upstream, source['upstream_commit']), (args.dinov2, source['dinov2_commit'])]:
        actual = subprocess.check_output(['git', '-c', f'safe.directory={folder.resolve()}',
                                          '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != expected:
            raise ValueError('Source version differs from published study')
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != source['weights_sha256']:
        raise ValueError('Weights differ from published study')

    rows = []
    for category_index, (category, item) in enumerate(manifest['categories'].items()):
        images = [t['image_path'] for label in [0, 1]
                  for t in [x for x in item['tests'] if x['label'] == label][:2]]
        for shot_index, shot in enumerate([1, 8]):
            offset = (category_index*2+shot_index) % len(METHODS)
            order = METHODS[offset:]+METHODS[:offset]
            for method in order:
                key = f'{category}__{shot}__{method}'
                record = args.output/(key+'.json')
                if record.exists():
                    rows.append(json.loads(record.read_text()))
                    continue
                before = wait_for_capacity()
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                if method == 'template':
                    inspector = TemplateInspector()
                else:
                    common = (args.upstream, args.dinov2, args.weights, 'cuda:0')
                    if method == 'fusion448_672_oas':
                        inspector = OASInspector(*common, knn_backend='torch-gpu')
                    else:
                        inspector = AnomalyDINOInspector(*common, resolution=448 if method == 'part2_448' else 672,
                                                         knn_backend='torch-gpu')
                        inspector.backbone.model.requires_grad_(False)
                        if method == 'fusion448_672':
                            attach_multiscale(inspector.backbone)
                    for _ in range(25):
                        tensor, _ = inspector.backbone.prepare_image(str(args.data_root/item['references'][str(shot)]['0'][0]))
                        inspector.backbone.extract_features(tensor)
                    torch.cuda.synchronize()
                refs = item['references'][str(shot)]['0']
                inspector.fit_references([args.data_root/x for x in refs], seed=0)
                build_ms = inspector.bank_ms
                build_peak = None if method == 'template' else torch.cuda.max_memory_allocated()/2**20
                for _ in range(3):
                    inspector.predict(args.data_root/item['calibration'][0], render_map=False)
                torch.cuda.reset_peak_memory_stats()
                timings = []
                for repeat in range(3):
                    np.random.seed(700+repeat)
                    for image in images:
                        value = inspector.predict(args.data_root/image, render_map=False)
                        timings.append({'repeat': repeat, 'image_path': image, 'inference_ms': value['inference_ms']})
                row = {'category': category, 'shot': shot, 'seed': 0, 'method': method,
                       'backend': 'cpu' if method == 'template' else 'cuda:0',
                       'references': refs, 'order': order, 'timings': timings,
                       'mean_ms': float(np.mean([x['inference_ms'] for x in timings])),
                       'bank_ms': build_ms, 'build_peak_gpu_mib': build_peak,
                       'inference_peak_gpu_mib': None if method == 'template' else torch.cuda.max_memory_allocated()/2**20,
                       'gpu_before': before, 'gpu_after': gpu_snapshot()}
                record.write_text(json.dumps(row, indent=2)+'\n')
                rows.append(row)
                print('MEASURED', key, round(row['mean_ms'], 2), flush=True)
                if shot == 8 and category in CASES:
                    threshold = float(np.quantile([
                        inspector.predict(args.data_root/x, render_map=False)['score'] for x in item['calibration']], .95))
                    for relative in CASES[category]:
                        target = args.output/'qualitative'/category/Path(relative).stem
                        target.mkdir(parents=True, exist_ok=True)
                        np.random.seed(0)
                        value = inspector.predict(args.data_root/category/relative)
                        np.savez_compressed(target/(method+'.npz'), anomaly_map=value['anomaly_map'])
                        (target/(method+'.json')).write_text(json.dumps({'score': value['score'], 'threshold': threshold,
                            'decision': 'NG' if value['score'] > threshold else 'OK', 'image_path': category+'/'+relative}, indent=2))
                        image = args.data_root/category/relative
                        (target/'image.jpg').write_bytes(image.read_bytes())
                        mask = args.data_root/category/'ground_truth/bad'/(image.stem+'.png')
                        if '/bad/' in relative:
                            (target/'mask.png').write_bytes(mask.read_bytes())
                        else:
                            with Image.open(image) as im:
                                Image.new('L', im.size, 0).save(target/'mask.png')
                del inspector
                gc.collect()
                torch.cuda.empty_cache()
    summary = []
    for shot in [1, 8]:
        for method in METHODS:
            group = [x for x in rows if x['shot'] == shot and x['method'] == method]
            summary.append({'method': method, 'shot': shot, 'categories': len(group),
                'mean_inference_ms': float(np.mean([x['mean_ms'] for x in group])),
                'mean_bank_ms': float(np.mean([x['bank_ms'] for x in group])),
                'max_inference_gpu_mib': None if method == 'template' else max(x['inference_peak_gpu_mib'] for x in group),
                'max_build_gpu_mib': None if method == 'template' else max(x['build_peak_gpu_mib'] for x in group)})
    source_commit = ((ROOT/'SOURCE_COMMIT').read_text().strip() if (ROOT/'SOURCE_COMMIT').exists()
                     else subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    report = {'measured_at_utc': datetime.now(timezone.utc).isoformat(), 'manifest_id': manifest['manifest_id'],
        'code_commit': source_commit,
        'device': torch.cuda.get_device_name(), 'cpu': subprocess.check_output(['lscpu'], text=True),
        'python': sys.version, 'torch': torch.__version__, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'protocol': {'shots': [1, 8], 'seed': 0, 'categories': 6, 'images_per_category': 4, 'repeats': 3,
                     'threads': 2, 'model_warmup': 25, 'pipeline_warmup': 3,
                     'scope': 'RGB read, transforms, features (where applicable), masking and exact search; no map rendering or export',
                     'bank_scope': 'reference transforms, extraction and indexing, including covariance/whitening for OAS; excludes model loading',
                     'memory_scope': 'peak PyTorch allocated in prediction with resident model/bank; build peak recorded separately',
                     'order': 'cyclic rotation of five methods across category/shot blocks; shared GPU',
                     'admission': 'at least 8 GiB GPU memory free; utilization recorded without an exclusivity requirement'},
        'summary': summary, 'configurations': rows}
    (args.output/'efficiency.json').write_text(json.dumps(report, indent=2)+'\n')
    print('COMPLETED', len(rows), flush=True)


if __name__ == '__main__':
    main()
