"""Same-session, counterbalanced full-pipeline costs for the fixed final method."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='2'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_report_completion import save,wait_gpu,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['data-root','upstream','dinov2','weights','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--smoke',action='store_true');args=p.parse_args()
    import numpy as np
    import torch
    from src.part1.inspector import TemplateInspector
    from src.part2.inspector import AnomalyDINOInspector
    from src.part3.multiscale import attach_multiscale
    from src.part3.local_inspector import LocalStatisticsInspector
    from scripts.run_part2 import manifest_path
    manifest=json.loads((ROOT/'manifests/visa_1cls.json').read_text())
    pins=json.loads((ROOT/'results/tables/part3_multiscale/sources.json').read_text())['fusion448_672']
    if digest(args.weights)!=pins['weights_sha256']:raise ValueError('Checkpoint mismatch')
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.15)
    args.output.mkdir(parents=True,exist_ok=False)
    variants=['template','part2_448','fusion','joint_density','peak_top1','final_2x2']
    rows=[]
    def path(x):return manifest_path(args.data_root,x,[Path('/data/disk1/shared/aiaa3201')])
    for ci,(category,item) in enumerate(manifest['categories'].items()):
        if args.smoke and category!='cashew':continue
        for si,shot in enumerate([1] if args.smoke else [1,8]):
            offset=(ci*2+si)%len(variants);order=variants[offset:]+variants[:offset]
            images=[t['image_path'] for label in [0,1] for t in [x for x in item['tests'] if x['label']==label][:2]]
            refs=[path(x) for x in item['references'][str(shot)]['0']]
            for variant in order:
                gpu=wait_gpu();gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                common=(args.upstream,args.dinov2,args.weights,'cuda:0')
                if variant=='template':ins=TemplateInspector()
                elif variant in ['part2_448','fusion']:
                    ins=AnomalyDINOInspector(*common,resolution=448 if variant=='part2_448' else 672,knn_backend='torch-gpu')
                    ins.backbone.model.requires_grad_(False)
                    if variant=='fusion':attach_multiscale(ins.backbone)
                else:
                    ins=LocalStatisticsInspector(*common,knn_backend='torch-gpu',
                         mode='joint_density' if variant=='joint_density' else 'joint_density_peak',
                         image_aggregation='local2x2' if variant=='final_2x2' else 'top1')
                if variant!='template':
                    assert not any(t.requires_grad for t in ins.backbone.model.parameters())
                    for _ in range(2 if args.smoke else 25):
                        tensor,_=ins.backbone.prepare_image(str(refs[0]));ins.backbone.extract_features(tensor)
                ins.fit_references(refs,seed=0)
                for _ in range(1 if args.smoke else 3):ins.predict(path(item['calibration'][0]),render_map=True)
                setup_peak=torch.cuda.max_memory_allocated()/2**20 if variant!='template' else None
                torch.cuda.reset_peak_memory_stats()
                timings=[]
                for repeat in range(1 if args.smoke else 3):
                    np.random.seed(700+repeat)
                    for image in images:
                        torch.cuda.synchronize();start=time.perf_counter()
                        prediction=ins.predict(path(image),render_map=True)
                        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                        timings.append(dict(repeat=repeat,image_path=image,total_inference_ms=elapsed,
                                            score=prediction['score'],working_shape=prediction['spatial_shape']))
                        del prediction
                infer_peak=torch.cuda.max_memory_allocated()/2**20 if variant!='template' else None
                row=dict(category=category,shot=shot,seed=0,variant=variant,order=order,bank_ms=ins.bank_ms,
                         setup_peak_allocated_mib=setup_peak,inference_peak_allocated_mib=infer_peak,
                         overall_peak_allocated_mib=max(setup_peak,infer_peak) if variant!='template' else None,
                         device='cpu' if variant=='template' else 'cuda:0',
                         mean_ms=float(np.mean([x['total_inference_ms'] for x in timings])),gpu_before=gpu,timings=timings)
                rows.append(row);save(args.output/'configurations.json',rows)
                print('BENCH',category,shot,variant,row['mean_ms'],flush=True)
                del ins;gc.collect();torch.cuda.empty_cache()
    summary=[]
    for shot in sorted({r['shot'] for r in rows}):
        for variant in variants:
            g=[r for r in rows if r['shot']==shot and r['variant']==variant]
            summary.append(dict(shot=shot,variant=variant,configurations=len(g),
                                mean_ms=float(np.mean([r['mean_ms'] for r in g])),
                                mean_bank_ms=float(np.mean([r['bank_ms'] for r in g])),
                                overall_peak_allocated_mib=max(r['overall_peak_allocated_mib'] for r in g)
                                if variant!='template' else None,
                                inference_peak_allocated_mib=max(r['inference_peak_allocated_mib'] for r in g)
                                if variant!='template' else None))
    save(args.output/'summary.json',summary)
    save(args.output/'protocol.json',dict(manifest_id=manifest['manifest_id'],checkpoint_sha256=digest(args.weights),
         script_sha256=digest(Path(__file__)),device=torch.cuda.get_device_name(),smoke=args.smoke,
         scope='synchronized RGB decode, preprocessing, frozen feature extraction, mask, matching, statistics, propagation, image scoring and original-size heatmap; excludes PNG/CSV export',
         memory_scope='setup_peak includes model initialization, fitting and warmup; inference_peak includes resident model/bank and warmed prediction; overall_peak is their maximum; all exclude driver and other users',
         images_per_category=4,repeats=1 if args.smoke else 3,backbone_warmup=2 if args.smoke else 25,
         order='six variants rotated across category/shot blocks; one model resident; no feature cache',
         limitation='shared A6000 without exclusive reservation; input scales differ explicitly; template is CPU'))
    save(args.output/'status.json',dict(status='completed',smoke=args.smoke,configurations=len(rows)))


if __name__=='__main__':main()
