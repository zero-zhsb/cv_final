"""Fixed four-shot ablation and normal calibration; reuse verified earlier maps."""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '2'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAPS = ['fusion', 'nn_subspace', 'density', 'joint_density', 'peak']
RULES = ['top1', 'local2x2']


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def wait_gpu():
    while True:
        value = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free,utilization.gpu',
                                         '--format=csv,noheader,nounits'], text=True).strip()
        if int(value.splitlines()[0].split(',')[0]) >= 8192: return value
        print('WAIT_GPU', value, flush=True); time.sleep(30)


class FixedMaps:
    def __init__(self, inspector): self.inspector = inspector

    def extract(self, rgb):
        import numpy as np
        tensor, grid = self.inspector.backbone.prepare_image(rgb)
        raw = self.inspector.backbone.extract_features(tensor).astype('float32')
        mask = np.asarray(self.inspector.backbone.compute_background_mask(
            raw, grid, threshold=10, masking_type=True), dtype=bool).reshape(-1)
        raw = np.ascontiguousarray(raw/np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12))
        return raw, mask, grid

    def replay_reference_mask_calls(self, paths):
        # Match original ExtensionModel construction; fitting remains reference-only.
        for path in paths:
            first = next(iter(self.inspector.utils.augment_image(self.inspector.read_rgb(path))))
            self.extract(first)

    def predict(self, path):
        import numpy as np
        import torch
        from src.part3.local_statistics import compose_score
        from src.part3.extension_scores import peak_preserving_diffusion
        ins = self.inspector
        raw, mask, grid = self.extract(ins.read_rgb(path))
        query = torch.as_tensor(raw[mask], device=ins.device)
        nearest, _ = ins.index.search(raw[mask], k=1)
        nearest = np.maximum(nearest.reshape(-1), 0)/2
        clusters = torch.cdist(query, ins.centers).argmin(1).cpu().numpy()
        energies = []
        for mean, basis in ins.bases:
            z = query-mean
            energies.append(((z*z).sum(1)-((z@basis)**2).sum(1)).clamp(min=0))
        residual = torch.stack(energies).min(0).values.cpu().numpy()
        radius = ins.statistics['radii'][clusters]
        values = dict(fusion=nearest, **{mode:compose_score(nearest, residual, radius, mode)
                      for mode in ['nn_subspace', 'density', 'joint_density']})
        output = {}
        for mode, score in values.items():
            flat = np.zeros(len(mask), dtype='float32'); flat[mask] = score
            output[mode] = flat.reshape(grid)
        output['peak'] = peak_preserving_diffusion(output['joint_density'], raw.reshape(*grid,-1), mask.reshape(grid))
        return output


def summarize(rows):
    import numpy as np
    result = []
    for shot in sorted({r['shot'] for r in rows}):
        for mode in MAPS:
            for rule in RULES:
                g = [r for r in rows if (r['shot'],r['map'],r['rule']) == (shot,mode,rule)]
                if not g: continue
                metrics = {}
                for key in ['image_auroc','pixel_auroc','calibrated_fpr','calibrated_fnr',
                            'matched_fpr','matched_fnr','matched_tiny_fnr']:
                    means = [np.mean([r[key] for r in g if r['seed']==s and r[key] is not None])
                             for s in sorted({r['seed'] for r in g})
                             if any(r['seed']==s and r[key] is not None for r in g)]
                    metrics[key] = dict(mean=float(np.mean(means)), population_sd=float(np.std(means))) if means else None
                result.append(dict(shot=shot,map=mode,rule=rule,configurations=len(g),complete=len(g)==18,metrics=metrics))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['data-root','upstream','dinov2','weights','output','extensions-run','frozen-run']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--shots', type=int, nargs='+', default=[1,2,4,8])
    p.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    p.add_argument('--categories', nargs='+')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    import fcntl
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from src.part3.local_inspector import LocalStatisticsInspector
    from src.part2.inspector import image_score
    from src.part3.extension_scores import local_window_score
    from src.part2.gpu_metrics import gpu_pixel_auc_positive_keys
    from scripts.run_part2 import manifest_path
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest = json.loads((ROOT/'manifests/visa_1cls.json').read_text())
    pins = json.loads((ROOT/'results/tables/part3_multiscale/sources.json').read_text())['fusion448_672']
    for path, target in [(args.upstream,pins['upstream_commit']),(args.dinov2,pins['dinov2_commit'])]:
        if subprocess.check_output(['git','-c',f'safe.directory={path.resolve()}','-C',str(path),'rev-parse','HEAD'],text=True).strip()!=target:
            raise ValueError('Source revision mismatch')
    if digest(args.weights)!=pins['weights_sha256']: raise ValueError('Checkpoint mismatch')
    if args.categories and not set(args.categories)<=set(manifest['categories']):raise ValueError('Unknown category')
    protocol = dict(manifest_id=manifest['manifest_id'],shots=args.shots,seeds=args.seeds,categories=args.categories,maps=MAPS,rules=RULES,
                    smoke=args.smoke,backbone='frozen ViT-S/14',scales=[448,672],
                    fixed=dict(clusters=8,pca_variance=.99,radius_floor=.01,diffusion_steps=2,restart=.5,temperature=.1,window=2),
                    calibration='20 normal training images, score-specific linear 95th percentile; excluded from model fitting',
                    selection='fixed completion of existing exploratory method; no retuning or new validation split',pins=pins,
                    source_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),*sorted((ROOT/'src').rglob('*.py'))]},
                    cache_protocols={str(r):digest(r/'protocol.json') for r in [args.extensions_run,args.frozen_run]})
    if (args.output/'protocol.json').exists() and json.loads((args.output/'protocol.json').read_text())!=protocol:
        raise ValueError('Existing protocol differs')
    save(args.output/'protocol.json',protocol)
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(.15)
    wait_gpu()
    ins = LocalStatisticsInspector(args.upstream,args.dinov2,args.weights,'cuda:0',knn_backend='torch-gpu')
    assert not any(t.requires_grad for t in ins.backbone.model.parameters())
    def checked(x): return manifest_path(args.data_root,x,[Path('/data/disk1/shared/aiaa3201')])
    score_functions = dict(top1=image_score,local2x2=local_window_score)
    rows = []
    for shot in args.shots:
        for category,item in manifest['categories'].items():
            if args.categories and category not in args.categories:continue
            if args.smoke and category!='cashew': continue
            for seed in args.seeds:
                out = args.output/category/f'shot_{shot}'/f'seed_{seed}'
                if (out/'metrics.json').exists():
                    rows.extend(json.loads((out/'metrics.json').read_text())); continue
                gpu = wait_gpu(); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
                refs = item['references'][str(shot)][str(seed)]
                if len(refs)!=shot or len(item['calibration'])!=20 or set(refs)&set(item['calibration']):
                    raise ValueError('Invalid reference/calibration split')
                print('FIT',category,shot,seed,flush=True)
                ins.fit_references([checked(x) for x in refs],seed)
                model = FixedMaps(ins); model.replay_reference_mask_calls([checked(x) for x in refs])
                calibration = {mode:[] for mode in MAPS}
                for path in item['calibration']:
                    for mode,grid in model.predict(checked(path)).items(): calibration[mode].append(grid)
                calibration_scores = {m:{r:[f(g) for g in grids] for r,f in score_functions.items()}
                                      for m,grids in calibration.items()}
                threshold = {m:{r:float(np.quantile(v,.95)) for r,v in rules.items()}
                             for m,rules in calibration_scores.items()}
                cache = args.extensions_run/category/f'shot_{shot}'/f'seed_{seed}'
                cached = shot in [1,8] and not args.smoke
                calibration_delta = None
                if (cache/'fit.json').exists():
                    old = json.loads((cache/'fit.json').read_text())['calibration']
                    calibration_delta = max(float(np.max(abs(np.array(calibration_scores[m]['top1'])-old[n])))
                                            for m,n in [('joint_density','joint_density'),('peak','peak_preserving_diffusion')])
                    if calibration_delta>2e-6: raise ValueError('Cached calibration parity failed '+str(calibration_delta))
                save(out/'fit.json',dict(references=refs,calibration_images=item['calibration'],calibration_scores=calibration_scores,
                     thresholds=threshold,calibration_parity_max_delta=calibration_delta,fit_details=ins.fit_details,gpu_before=gpu))
                np.savez_compressed(out/'calibration_maps.npz',**{m:np.stack(v) for m,v in calibration.items()})
                tests = item['tests'] if not args.smoke else [next(t for t in item['tests'] if t['label']==l) for l in [0,1]]
                grids = {}
                pixel = {}; provenance = []
                if cached:
                    frozen = args.frozen_run/category/f'shot_{shot}'/f'seed_{seed}'
                    for folder,mapping in [(cache,dict(joint_density='joint_density',peak='peak_preserving_diffusion')),
                                           (frozen,dict(fusion='fusion',nn_subspace='joint_nn_subspace',density='density_normalized'))]:
                        with np.load(folder/'patch_maps.npz',allow_pickle=False) as archive:
                            for mode, key in mapping.items(): grids[mode] = archive[key]
                        metadata = json.loads((folder/'metrics.json').read_text())
                        saved = list(csv.DictReader((folder/'predictions.csv').open()))
                        for mode,key in mapping.items():
                            records = [x for x in saved if x['method']==key]
                            if [x['image_path'] for x in records]!=[t['image_path'] for t in tests]:
                                raise ValueError('Cache identities/order differ')
                            delta = max(abs(image_score(g)-float(r['score'])) for g,r in zip(grids[mode],records))
                            if delta>2e-6: raise ValueError('Cache map/score mismatch')
                            pixel[mode] = next(x['pixel_auroc'] for x in metadata if x['method']==key)
                        provenance.append(dict(path=str(folder),patch_maps_sha256=digest(folder/'patch_maps.npz'),
                                               metrics_sha256=digest(folder/'metrics.json')))
                    state=np.random.get_state();ins.mode='joint_density_peak';ins.image_aggregation='local2x2'
                    live=ins.predict(checked(tests[0]['image_path']),render_map=False)
                    ins.mode='joint_density';ins.image_aggregation='top1';np.random.set_state(state)
                    delta=float(np.max(abs(live['patch_map']-grids['peak'][0])))
                    score_delta=abs(live['score']-local_window_score(grids['peak'][0]))
                    if max(delta,score_delta)>2e-6:raise ValueError('Live final/cache parity failed')
                    save(out/'parity.json',dict(max_patch_delta=delta,final_score_delta=score_delta))
                else:
                    lists = {m:[] for m in MAPS}
                    for i,test in enumerate(tests):
                        state = np.random.get_state(); outputs = model.predict(checked(test['image_path']))
                        if i==0:
                            after = np.random.get_state(); np.random.set_state(state)
                            baseline = ins.predict(checked(test['image_path']),render_map=False)['patch_map']
                            np.random.set_state(after)
                            delta = float(np.max(abs(baseline-outputs['joint_density'])))
                            if delta>2e-6: raise ValueError('Live baseline parity failed')
                            save(out/'parity.json',dict(max_patch_delta=delta))
                        for mode,g in outputs.items(): lists[mode].append(g)
                        if i%25==0: print('SCORED',category,shot,seed,i+1,len(tests),flush=True)
                    grids = {m:np.stack(v) for m,v in lists.items()}
                    np.savez_compressed(out/'patch_maps.npz',**grids)
                    for mode in MAPS:
                        def pairs():
                            for g,t in zip(grids[mode],tests):
                                with Image.open(checked(t['image_path'])) as im: shape=(im.height,im.width,3)
                                score = ins.utils.dists2map(g,shape).astype('float32')
                                if t['mask_path']:
                                    with Image.open(checked(t['mask_path'])) as im: truth=np.asarray(im)>0
                                else: truth=np.zeros(shape[:2],bool)
                                yield score,truth
                        pixel[mode],_ = gpu_pixel_auc_positive_keys(pairs,'cuda:0',.15)
                        print('PIXEL',category,shot,seed,mode,pixel[mode],flush=True)
                save(out/'map_sources.json',dict(cached=cached,sources=provenance,pixel_source='inherited verified maps' if cached else 'exact original-resolution evaluation'))
                labels = np.array([t['label'] for t in tests]); tiny=[]
                for t in tests:
                    if t['mask_path']:
                        with Image.open(checked(t['mask_path'])) as im: fraction=float((np.asarray(im)>0).mean())
                        tiny.append(0<fraction<=.001)
                    else: tiny.append(False)
                tiny=np.array(tiny); result=[]; predictions=[]
                for mode in MAPS:
                    for rule,fn in score_functions.items():
                        scores=np.array([fn(g) for g in grids[mode]]); normal=scores[labels==0]
                        cut=float(np.partition(normal,len(normal)-1-int(.05*len(normal)))[len(normal)-1-int(.05*len(normal))])
                        thr=threshold[mode][rule]
                        row=dict(category=category,shot=shot,seed=seed,map=mode,rule=rule,n=len(tests),n_tiny=int(tiny.sum()),
                                 image_auroc=float(roc_auc_score(labels,scores)),pixel_auroc=pixel[mode],
                                 calibrated_fpr=float((normal>thr).mean()),calibrated_fnr=float((scores[labels==1]<=thr).mean()),
                                 matched_fpr=float((normal>cut).mean()),matched_fnr=float((scores[labels==1]<=cut).mean()),
                                 matched_tiny_fnr=float((scores[tiny]<=cut).mean()) if tiny.any() else None)
                        result.append(row)
                        predictions.extend(dict(map=mode,rule=rule,image_path=t['image_path'],label=t['label'],score=float(s),
                                                threshold=thr,decision='NG' if s>thr else 'OK') for t,s in zip(tests,scores))
                with (out/'predictions.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
                save(out/'metrics.json',result);rows.extend(result)
                save(args.output/'completed.json',rows);save(args.output/'summary.json',summarize(rows))
                del grids,model,calibration;gc.collect();torch.cuda.empty_cache()
                print('CONFIG_DONE',category,shot,seed,flush=True)
    save(args.output/'completed.json',rows);save(args.output/'summary.json',summarize(rows))
    save(args.output/'status.json',dict(status='completed',smoke=args.smoke,configurations=len(rows)//10,method_results=len(rows)))
    print('COMPLETED',len(rows),flush=True)


if __name__=='__main__': main()
