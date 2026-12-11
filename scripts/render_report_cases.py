"""Select actual fixed-category cases, render raw maps/crops, and run final CLI."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_report_completion import save,wait_gpu,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['run','data-root','upstream','dinov2','weights','extensions-run','output']:
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--smoke',action='store_true');args=p.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from src.part2.inspector import AnomalyDINOInspector
    from scripts.run_part2 import manifest_path
    manifest=json.loads((ROOT/'manifests/visa_1cls.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    shot=1 if args.smoke else 8
    specifications=[('cashew','worsened')] if args.smoke else [
        ('pipe_fryum','recovered'),('cashew','worsened'),('candle','false_alarm'),('fryum','miss'),('capsules','tiny')]
    def checked(x):return manifest_path(args.data_root,x,[Path('/data/disk1/shared/aiaa3201')])
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.15);wait_gpu()
    inspector=AnomalyDINOInspector(args.upstream,args.dinov2,args.weights,'cuda:0',knn_backend='torch-gpu')
    cases=[]
    for category,requested in specifications:
        folder=args.run/category/f'shot_{shot}'/'seed_0'
        rows=list(csv.DictReader((folder/'predictions.csv').open()))
        top={r['image_path']:r for r in rows if (r['map'],r['rule'])==('peak','top1')}
        final={r['image_path']:r for r in rows if (r['map'],r['rule'])==('peak','local2x2')}
        tests=manifest['categories'][category]['tests'];ids={t['image_path']:i for i,t in enumerate(tests)}
        candidates=[]
        for name,r in final.items():
            label=int(r['label']);old=top[name];delta=float(r['score'])/max(float(r['threshold']),1e-12)-float(old['score'])/max(float(old['threshold']),1e-12)
            target=((requested=='recovered' and label==1 and old['decision']=='OK' and r['decision']=='NG') or
                    (requested=='worsened' and label==1 and old['decision']=='NG' and r['decision']=='OK') or
                    (requested=='false_alarm' and label==0 and r['decision']=='NG') or
                    (requested=='miss' and label==1 and r['decision']=='OK') or (requested=='tiny' and label==1))
            if requested=='tiny' and label==1:
                with Image.open(checked(tests[ids[name]]['mask_path'])) as im:fraction=float((np.asarray(im)>0).mean())
                target=0<fraction<=.001
            if target:candidates.append((name,delta))
        fallback=False
        if not candidates:
            fallback=True;candidates=[(name,0.) for name,r in final.items() if int(r['label'])==1]
        candidates.sort(key=lambda x:(x[1] if requested=='worsened' else -x[1],x[0]))
        name=candidates[0][0];index=ids[name];test=tests[index]
        with Image.open(checked(name)) as im:rgb=np.array(im.convert('RGB'))
        if test['mask_path']:
            with Image.open(checked(test['mask_path'])) as im:truth=np.asarray(im)>0
        else:truth=np.zeros(rgb.shape[:2],bool)
        fits=json.loads((folder/'fit.json').read_text())
        refs=manifest['categories'][category]['references'][str(shot)]['0']
        inspector.fit_references([checked(x) for x in refs],0)
        normal=[inspector.predict(checked(x),False)['score'] for x in manifest['categories'][category]['calibration']]
        cutoff=float(np.quantile(normal,.95));baseline=inspector.predict(checked(name))
        cache=args.extensions_run/category/f'shot_{shot}'/'seed_0'
        archive=folder/'patch_maps.npz'
        if archive.exists():
            with np.load(archive) as a:joint=a['joint_density'][index];peak=a['peak'][index]
        else:
            with np.load(cache/'patch_maps.npz') as a:joint=a['joint_density'][index];peak=a['peak_preserving_diffusion'][index]
        joint_map=inspector.utils.dists2map(joint,rgb.shape).astype('float32')
        peak_map=inspector.utils.dists2map(peak,rgb.shape).astype('float32')
        if truth.any():
            y,x=np.where(truth);x0,x1=max(0,int(x.min())-35),min(rgb.shape[1],int(x.max())+36)
            y0,y1=max(0,int(y.min())-35),min(rgb.shape[0],int(y.max())+36)
        else:
            y,x=np.unravel_index(peak_map.argmax(),peak_map.shape)
            x0,x1=max(0,int(x)-60),min(rgb.shape[1],int(x)+61)
            y0,y1=max(0,int(y)-60),min(rgb.shape[0],int(y)+61)
        raw_maps=[baseline['anomaly_map'],joint_map,peak_map]
        fig,axes=plt.subplots(2,5,figsize=(17,7),layout='constrained')
        for row in [0,1]:
            region=(slice(None),slice(None)) if row==0 else (slice(y0,y1),slice(x0,x1))
            axes[row,0].imshow(rgb[region]);axes[row,1].imshow(truth[region],cmap='gray',vmin=0,vmax=1)
            for col,anomaly in enumerate(raw_maps,2):
                # Raw values; display limits never change arrays used for metrics.
                vmax=max(float(np.quantile(anomaly,.995)),1e-8)
                artist=axes[row,col].imshow(anomaly[region],cmap='inferno',vmin=0,vmax=vmax)
                if truth.any() and truth[region].any():axes[row,col].contour(truth[region],levels=[.5],colors=['cyan'],linewidths=.6)
                if row==0:fig.colorbar(artist,ax=axes[row,col],fraction=.035)
            for ax in axes[row]:ax.axis('off')
        for ax in axes[0]:ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='cyan',linewidth=.8))
        baseline_decision='NG' if baseline['score']>cutoff else 'OK'
        titles=['Input','GT: '+('defect' if truth.any() else 'normal'),f'Official Part 2: {baseline_decision}',
                'Joint-density map',f'Final map: {final[name]["decision"]}']
        for ax,title in zip(axes[0],titles):ax.set_title(title)
        fig.suptitle(f'{category} | {Path(name).name} | {shot}-shot, seed 0\nPeak map, top-1%: {top[name]["decision"]}; same map, 2x2: {final[name]["decision"]}. Each method has its own labeled raw map scale.')
        filename=category+'_'+Path(name).stem+'.png';fig.savefig(args.output/filename,dpi=160);plt.close(fig)
        np.savez_compressed(args.output/(category+'_maps.npz'),part2=raw_maps[0],joint=joint_map,final=peak_map,truth=truth)
        case=dict(category=category,shot=shot,seed=0,image_path=name,label=test['label'],selection_requested=requested,
                  selection_fallback=fallback,crop=[x0,y0,x1,y1],figure=filename,
                  baseline_score=baseline['score'],baseline_threshold=cutoff,baseline_decision=baseline_decision,
                  peak_top1=top[name],final_2x2=final[name],calibration_images=manifest['categories'][category]['calibration'])
        cases.append(case);print('CASE',category,name,final[name]['decision'],flush=True)
    save(args.output/'cases.json',cases)
    del inspector;gc.collect();torch.cuda.empty_cache()
    # The actual product-image entry point independently recalibrates from normal data.
    first=cases[0];cat=first['category'];item=manifest['categories'][cat]
    normal=next(t['image_path'] for t in item['tests'] if t['label']==0)
    command=[sys.executable,str(ROOT/'scripts/inspect_product.py'),'--method','fusion448_672_joint_density_peak_2x2',
             '--category',cat,'--shot',str(shot),'--seed','0','--data-root',str(args.data_root),'--device','cuda:0',
             '--output',str(args.output/'cli_demo'),'--image',str(checked(normal)),str(checked(first['image_path']))]
    subprocess.run(command,check=True)
    save(args.output/'status.json',dict(status='completed',cases=len(cases),cli_demo=True,smoke=args.smoke,
         script_sha256=digest(Path(__file__)),note='diagnostic selection after evaluation; no parameter changes; raw source maps retained'))


if __name__=='__main__':main()
