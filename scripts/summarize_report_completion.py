"""Report tables and paired image bootstrap, including existing SubspaceAD runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from collections import defaultdict
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_report_completion import save,digest,summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=4000)
    p.add_argument('--subspace-g-root',type=Path,help='Optional published G 2/4/8-shot result root')
    args=p.parse_args()
    import numpy as np
    from sklearn.metrics import roc_auc_score
    status=json.loads((args.run/'status.json').read_text())
    if status['status']!='completed' or status['smoke'] or status['configurations']!=72:raise ValueError('Need all 72 configurations')
    args.output.mkdir(parents=True,exist_ok=False)
    rows=json.loads((args.run/'completed.json').read_text())
    summary=summarize(rows);save(args.output/'summary.json',summary)
    for filename,fields,data in [('per_configuration.csv',list(rows[0]),rows),
                                  ('by_category.csv',['shot','category','map','rule','image_mean','image_sd','pixel_mean','pixel_sd'],[])]:
        if filename=='by_category.csv':
            for k in [1,2,4,8]:
                for c in sorted({r['category'] for r in rows}):
                    for mode in sorted({r['map'] for r in rows}):
                        for rule in ['top1','local2x2']:
                            g=[r for r in rows if (r['shot'],r['category'],r['map'],r['rule'])==(k,c,mode,rule)]
                            assert len(g)==3
                            data.append(dict(shot=k,category=c,map=mode,rule=rule,
                                image_mean=float(np.mean([r['image_auroc'] for r in g])),image_sd=float(np.std([r['image_auroc'] for r in g])),
                                pixel_mean=float(np.mean([r['pixel_auroc'] for r in g])),pixel_sd=float(np.std([r['pixel_auroc'] for r in g]))))
        with (args.output/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    scores=defaultdict(dict)
    maps={('peak','local2x2'):'final',('peak','top1'):'peak_top1',('joint_density','top1'):'joint_top1',
          ('joint_density','local2x2'):'joint_2x2',('fusion','top1'):'fusion_top1'}
    for path in sorted(args.run.glob('*/shot_*/seed_*/predictions.csv')):
        category,shot,seed=path.parts[-4:-1];shot=int(shot.split('_')[1]);seed=int(seed.split('_')[1])
        for r in csv.DictReader(path.open()):
            if (r['map'],r['rule']) in maps:
                key=(maps[(r['map'],r['rule'])],category,shot,seed)
                scores[key][(r['image_path'],int(r['label']))]=float(r['score'])
    for r in csv.DictReader((args.inputs/'part2_predictions.csv').open()):
        scores[('part2_448',r['category'],int(r['shot']),int(r['seed']))][(r['image_path'],int(r['label']))]=float(r['score'])
    for name in ['subspace_s','subspace_g']:
        for r in csv.DictReader((args.inputs/(name+'.csv')).open()):
            scores[(name,r['category'],1,int(r['seed']))][(r['image_path'],int(r['label']))]=float(r['subspacead_score'])
    if args.subspace_g_root:
        for shot in [2,4,8]:
            path=args.subspace_g_root/f'shot_{shot}'/'paired/paired_scores.csv'
            for r in csv.DictReader(path.open()):
                scores[('subspace_g',r['category'],shot,int(r['seed']))][(r['image_path'],int(r['label']))]=float(r['subspacead_score'])
    rng=np.random.default_rng(6412);draws=defaultdict(lambda:np.zeros(args.repeats));points=defaultdict(float)
    categories=sorted({r['category'] for r in rows})
    names=['final','peak_top1','joint_top1','joint_2x2','fusion_top1','part2_448','subspace_s','subspace_g']
    for category in categories:
        identities=sorted(scores[('final',category,1,0)])
        pos=np.array([x[1]==1 for x in identities]);n=int(pos.sum());m=int((~pos).sum())
        wp=rng.multinomial(n,np.full(n,1/n),size=args.repeats).astype('float32')
        wn=rng.multinomial(m,np.full(m,1/m),size=args.repeats).astype('float32')
        for shot in [1,2,4,8]:
            for seed in [0,1,2]:
                for name in names:
                    if name=='subspace_s' and shot!=1:continue
                    if name=='subspace_g' and shot!=1 and not args.subspace_g_root:continue
                    g=scores[(name,category,shot,seed)]
                    if set(g)!=set(identities):raise ValueError(f'Identity mismatch {name} {category} {shot} {seed}')
                    s=np.array([g[x] for x in identities]);a=s[pos,None];b=s[~pos][None,:]
                    wins=(a>b).astype('float32')+.5*(a==b)
                    points[(name,shot)]+=float(roc_auc_score(pos,s))/18
                    draws[(name,shot)]+=((wp@wins)*wn).sum(axis=1,dtype=np.float64)/(n*m*18)
        print('BOOTSTRAP',category,flush=True)
    contrasts=[]
    contrast_count=25 if args.subspace_g_root else 22
    for shot in [1,2,4,8]:
        for name in names[1:]:
            if name=='subspace_s' and shot!=1:continue
            if name=='subspace_g' and shot!=1 and not args.subspace_g_root:continue
            delta=100*(draws[('final',shot)]-draws[(name,shot)])
            contrasts.append(dict(shot=shot,control=name,image_delta_pp=100*(points[('final',shot)]-points[(name,shot)]),
                                 paired_ci95_pp=np.quantile(delta,[.025,.975]).tolist(),
                                 bonferroni_family_size=contrast_count,
                                 bonferroni_adjusted_ci_pp=np.quantile(delta,[.025/contrast_count,1-.025/contrast_count]).tolist()))
    save(args.output/'paired_image_bootstrap.json',dict(repeats=args.repeats,seed=6412,contrasts=contrasts,
         scope='paired image resampling, stratified category/label and shared across methods/reference seeds/shots; conditional on six categories and fixed references',
         limitation='does not correct exploratory method selection on this familiar benchmark'))
    save(args.output/'sources.json',dict(study_protocol_sha256=digest(args.run/'protocol.json'),
         inputs={f.name:digest(f) for f in args.inputs.iterdir() if f.is_file()},
         subspace_g_few_shot={str(f.relative_to(args.subspace_g_root)):digest(f)
           for f in args.subspace_g_root.glob('shot_*/paired/paired_scores.csv')} if args.subspace_g_root else {},
         script_sha256=digest(Path(__file__))))
    save(args.output/'status.json',dict(status='completed',method_results=len(rows),bootstrap_contrasts=len(contrasts)))


if __name__=='__main__':main()
