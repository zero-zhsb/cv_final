"""Paired fixed extensions of the published joint-density model on our server."""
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

for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='2'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
METHODS=['joint_density','edge_diffusion','peak_preserving_diffusion','appearance_only','appearance_fusion']


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def capacity():
    import time
    while True:
        s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
        if int(s.splitlines()[0].split(',')[0])>=8192:return s
        print('WAIT_GPU',s,flush=True);time.sleep(30)


class ExtensionModel:
    def __init__(self,inspector,paths,seed):
        import numpy as np
        import torch
        from src.part2.gpu_index import ExactGPUIndex
        from src.part3.extension_scores import appearance_descriptors,appearance_distance
        self.inspector=inspector
        self.appearance_descriptors=appearance_descriptors
        self.appearance_distance=appearance_distance
        bank=inspector.index.bank.detach().cpu().numpy()
        descriptors=[];held=[];foreground=[];offset=0
        for path in paths:
            rgb=inspector.read_rgb(path)
            for i,rot in enumerate(inspector.utils.augment_image(rgb)):
                from src.part3.multiscale import resize_shape
                shape=resize_shape(*rot.shape[:2],672);grid=tuple(x//14 for x in shape)
                desc=appearance_descriptors(rot,grid);descriptors.append(desc)
                if i==0:
                    held.extend(range(offset,offset+len(desc)))
                    _,mask,_,_=self.extract(rot)
                    foreground.extend((offset+np.flatnonzero(mask)).tolist())
                offset+=len(desc)
        self.appearance_bank=np.concatenate(descriptors)
        if len(self.appearance_bank)!=len(bank):raise ValueError('Reference appearance bank misaligned')
        self.channel_scale=np.maximum(self.appearance_bank.std(0),1e-3)
        keep=np.ones(len(bank),dtype=bool);keep[held]=False
        remaining=np.flatnonzero(keep)
        rng=np.random.default_rng(seed)
        picked=rng.choice(foreground,min(2048,len(foreground)),replace=False)
        if not len(picked) or not len(remaining):raise ValueError('No held-out reference foreground')
        temporary=ExactGPUIndex(bank[keep],inspector.device)
        squared,match=temporary.search(bank[picked],k=1)
        residual,radii=self.residual_radius(bank[picked])
        normal_joint=np.sqrt((squared.reshape(-1)/2/radii)*residual/2)
        normal_appearance=appearance_distance(self.appearance_bank[picked],
                            self.appearance_bank[remaining[match.reshape(-1)]],self.channel_scale)
        self.scales=np.maximum([np.quantile(normal_joint,.95),np.quantile(normal_appearance,.95)],1e-6)
        self.details={'original_view_held_out_of_scale_search':True,'support_patches':len(picked),
                      'reference_count':len(paths),'appearance_channels':8,'channel_scale':self.channel_scale.tolist(),
                      'joint_scale':float(self.scales[0]),'appearance_scale':float(self.scales[1])}
        del temporary
        torch.cuda.empty_cache()

    def extract(self,rgb):
        import numpy as np
        tensor,grid=self.inspector.backbone.prepare_image(rgb)
        raw=self.inspector.backbone.extract_features(tensor).astype('float32')
        mask=np.asarray(self.inspector.backbone.compute_background_mask(raw,grid,threshold=10,masking_type=True),dtype=bool).reshape(-1)
        features=np.ascontiguousarray(raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-12))
        return features,mask,grid,tensor

    def residual_radius(self,features):
        import torch
        query=torch.as_tensor(features,device=self.inspector.device)
        clusters=torch.cdist(query,self.inspector.centers).argmin(1).cpu().numpy()
        energies=[]
        for mean,basis in self.inspector.bases:
            z=query-mean
            energies.append(((z*z).sum(1)-((z@basis)**2).sum(1)).clamp(min=0))
        return torch.stack(energies).min(0).values.cpu().numpy(),self.inspector.statistics['radii'][clusters]

    def predict(self,path):
        import numpy as np
        from src.part3.extension_scores import edge_diffusion
        rgb=self.inspector.read_rgb(path)
        features,mask,grid,_=self.extract(rgb)
        squared,matched=self.inspector.index.search(features[mask],k=1)
        residual,radius=self.residual_radius(features[mask])
        original=np.zeros(len(mask),dtype='float32')
        original[mask]=np.sqrt((np.maximum(squared.reshape(-1),0)/2/radius)*residual/2)
        original=original.reshape(grid)
        diffuse=edge_diffusion(original,features.reshape(*grid,-1),mask.reshape(grid))
        appearance=np.zeros(len(mask),dtype='float32')
        desc=self.appearance_descriptors(rgb,grid)
        appearance[mask]=self.appearance_distance(desc[mask],self.appearance_bank[matched.reshape(-1)],self.channel_scale)
        appearance=appearance.reshape(grid)
        output=dict(joint_density=original,edge_diffusion=diffuse,peak_preserving_diffusion=np.maximum(original,diffuse),
                    appearance_only=appearance,appearance_fusion=.5*(original/self.scales[0]+appearance/self.scales[1]))
        if any(not np.isfinite(x).all() or (x<0).any() for x in output.values()):raise ValueError('Invalid scores')
        return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data-root','upstream','dinov2','weights','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--shots',type=int,nargs='+',default=[1,8]);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--smoke',action='store_true');args=p.parse_args()
    import fcntl
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from src.part3.local_inspector import LocalStatisticsInspector
    from src.part2.inspector import image_score
    from src.part2.gpu_metrics import gpu_pixel_auc_positive_keys
    from scripts.run_part2 import manifest_path
    args.output.mkdir(parents=True,exist_ok=True);lock=(args.output/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((ROOT/'manifests/visa_1cls.json').read_text())
    pins=json.loads((ROOT/'results/tables/part3_multiscale/sources.json').read_text())['fusion448_672']
    for folder,expected in [(args.upstream,pins['upstream_commit']),(args.dinov2,pins['dinov2_commit'])]:
        actual=subprocess.check_output(['git','-c',f'safe.directory={folder.resolve()}','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
        if actual!=expected:raise ValueError('Source revision mismatch')
    if hashlib.sha256(args.weights.read_bytes()).hexdigest()!=pins['weights_sha256']:raise ValueError('Weights mismatch')
    def checked(relative):return manifest_path(args.data_root,relative,[Path('/data/disk1/shared/aiaa3201')])
    protocol={'manifest_id':manifest['manifest_id'],'methods':METHODS,'shots':args.shots,'seeds':args.seeds,'smoke':args.smoke,
              'backbone':'frozen dinov2_vits14','resolution':[448,672],'diffusion':{'neighbors':4,'steps':2,'restart':.5,'temperature':.1},
              'appearance':'Lab means/std + gradient means/std; nearest semantic reference patch; fixed equal-weight sum',
              'scales':'95th percentiles on original reference views searched against other seven rotations; no calibration fitting',
              'calibration':'20 normal training images used only for thresholds',
              'selection':'fixed before this run; no parameter scan; familiar test set, exploratory evidence',
              'source_sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in [Path(__file__),*sorted((ROOT/'src').rglob('*.py'))]},'pins':pins}
    if (args.output/'protocol.json').exists() and json.loads((args.output/'protocol.json').read_text())!=protocol:raise ValueError('Existing run differs')
    save(args.output/'protocol.json',protocol)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.15)
    inspector=LocalStatisticsInspector(args.upstream,args.dinov2,args.weights,'cuda:0',knn_backend='torch-gpu')
    assert not any(t.requires_grad for t in inspector.backbone.model.parameters())
    rows=[]
    # Finish all 1-shot configurations before starting 8-shot.
    for shot in args.shots:
        for category,item in manifest['categories'].items():
            if args.smoke and category!='cashew':continue
            for seed in args.seeds:
                out=args.output/category/f'shot_{shot}'/f'seed_{seed}'
                if (out/'metrics.json').exists():rows.extend(json.loads((out/'metrics.json').read_text()));continue
                gpu=capacity();np.random.seed(seed);random.seed(seed);torch.manual_seed(seed)
                refs=item['references'][str(shot)][str(seed)]
                if set(refs)&set(item['calibration']) or len(item['calibration'])!=20:raise ValueError('Reference/calibration overlap')
                print('FIT',category,shot,seed,flush=True)
                inspector.fit_references([checked(x) for x in refs],seed)
                model=ExtensionModel(inspector,[checked(x) for x in refs],seed)
                calibration={m:[] for m in METHODS}
                for relative in item['calibration']:
                    for name,grid in model.predict(checked(relative)).items():calibration[name].append(image_score(grid))
                save(out/'fit.json',dict(model.details,references=refs,calibration=calibration,gpu_before=gpu))
                tests=item['tests']
                if args.smoke:tests=[next(t for t in tests if t['label']==label) for label in [0,1]]
                grids={m:[] for m in METHODS};predictions=[]
                for i,test in enumerate(tests):
                    state=np.random.get_state();scores=model.predict(checked(test['image_path']))
                    if i==0:
                        after=np.random.get_state();np.random.set_state(state)
                        original=inspector.predict(checked(test['image_path']),render_map=False)['patch_map'];np.random.set_state(after)
                        delta=float(np.max(np.abs(original-scores['joint_density'])))
                        if delta>2e-6:raise ValueError('Baseline parity failed '+str(delta))
                        save(out/'baseline_parity.json',{'max_patch_delta':delta})
                    for name,grid in scores.items():
                        score=image_score(grid);threshold=float(np.quantile(calibration[name],.95))
                        predictions.append(dict(method=name,image_path=test['image_path'],label=test['label'],score=score,
                                                threshold=threshold,decision='NG' if score>threshold else 'OK'))
                        grids[name].append(grid)
                    if i%25==0:print('SCORED',category,shot,seed,i+1,len(tests),flush=True)
                with (out/'predictions.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
                np.savez_compressed(out/'patch_maps.npz',**{k:np.stack(v) for k,v in grids.items()})
                del model;gc.collect();torch.cuda.empty_cache()
                tiny=[]
                for test in tests:
                    if test['mask_path']:
                        with Image.open(checked(test['mask_path'])) as im:fraction=float((np.asarray(im)>0).mean())
                        tiny.append(0<fraction<=.001)
                    else:tiny.append(False)
                tiny=np.array(tiny);result=[]
                for name in METHODS:
                    def pairs():
                        for grid,test in zip(grids[name],tests):
                            with Image.open(checked(test['image_path'])) as im:h,w=im.height,im.width
                            score=inspector.utils.dists2map(grid,(h,w,3)).astype('float32')
                            if test['mask_path']:
                                with Image.open(checked(test['mask_path'])) as im:truth=np.asarray(im)>0
                            else:truth=np.zeros((h,w),dtype=bool)
                            yield score,truth
                    pixel,_=gpu_pixel_auc_positive_keys(pairs,'cuda:0',.15)
                    selected=[r for r in predictions if r['method']==name]
                    score=np.array([r['score'] for r in selected]);label=np.array([r['label'] for r in selected]);normal=score[label==0]
                    threshold=selected[0]['threshold'];rank=len(normal)-1-int(len(normal)*.05);cutoff=float(np.partition(normal,rank)[rank])
                    row=dict(method=name,category=category,shot=shot,seed=seed,n=len(tests),n_tiny=int(tiny.sum()),
                             image_auroc=float(roc_auc_score(label,score)),pixel_auroc=pixel,
                             calibrated_fpr=float((normal>threshold).mean()),calibrated_fnr=float((score[label==1]<=threshold).mean()),
                             matched_fpr=float((normal>cutoff).mean()),matched_fnr=float((score[label==1]<=cutoff).mean()),
                             matched_tiny_fnr=float((score[tiny]<=cutoff).mean()) if tiny.any() else None)
                    result.append(row);print('RESULT',json.dumps(row),flush=True)
                save(out/'metrics.json',result);rows.extend(result);save(args.output/'completed.json',rows)
                summary=[]
                for k in args.shots:
                    for name in METHODS:
                        g=[r for r in rows if r['shot']==k and r['method']==name]
                        if not g:continue
                        metrics={}
                        for metric in ['image_auroc','pixel_auroc','calibrated_fpr','calibrated_fnr','matched_fpr','matched_fnr','matched_tiny_fnr']:
                            values=[float(np.mean([r[metric] for r in g if r['seed']==s and r[metric] is not None]))
                                    for s in sorted({r['seed'] for r in g}) if any(r['seed']==s and r[metric] is not None for r in g)]
                            metrics[metric]={'mean':float(np.mean(values)),'population_sd':float(np.std(values)),
                                             'configuration_count':sum(r[metric] is not None for r in g),
                                             'seed_count':len(values)} if values else None
                        summary.append(dict(shot=k,method=name,configurations=len(g),complete=len(g)==18,metrics=metrics))
                save(args.output/'summary.json',summary)
    save(args.output/'status.json',{'status':'completed','method_results':len(rows),'configurations':len(rows)//len(METHODS),'smoke':args.smoke})
    print('COMPLETED',len(rows),flush=True)


if __name__=='__main__':main()
