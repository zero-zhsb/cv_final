"""Generate final paper tables and scientific figures from measured data."""
import csv
import json
from pathlib import Path
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
from build_report_tables import aggregate

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/tables'
OUT=ROOT/'report/tables';FIG=ROOT/'report/figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42})


def write(name,lines):
    (OUT/name).write_text('% Generated from measured records by build_final_report_assets.py\n'+'\n'.join(lines)+'\n',encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    oldrows,old=aggregate()
    full=json.loads((DATA/'report_completion/accuracy/completed.json').read_text())
    summary=json.loads((DATA/'report_completion/accuracy/summary.json').read_text())
    def stat(k,m='peak',r='local2x2',metric='image_auroc'):
        x=next(x for x in summary if (x['shot'],x['map'],x['rule'])==(k,m,r))
        assert x['complete'] and x['configurations']==18
        return tuple(100*x['metrics'][metric][n] for n in ['mean','population_sd'])
    def cell(x,sd=True):return f'${x[0]:.2f}\\pm{x[1]:.2f}$' if sd else f'{x[0]:.2f}'
    methods=[('template','RGB template'),('part2_448','AnomalyDINO, 448'),('scale672','Single-scale, 672'),
             ('fusion448_672','Aligned multiscale'),('proposed','Proposed method')]
    lines=[r'\begin{table*}[t]\centering\small',r'\caption{Image and pixel AUROC (\%) on six VisA categories. Each entry is the mean $\pm$ population standard deviation of three category-macro reference-set results. All methods use identical reference identities.}',r'\label{tab:main}',r'\setlength{\tabcolsep}{11pt}\begin{tabular}{lcccc}\toprule Method & 1-shot & 2-shot & 4-shot & 8-shot\\']
    for metric,title in [('image_auroc','Image-level detection'),('pixel_auroc','Pixel-level localization')]:
        lines += [r'\midrule\multicolumn{5}{l}{\textit{'+title+r'}}\\']
        for method,label in methods:
            cells=[]
            for k in [1,2,4,8]:
                value=stat(k,metric=metric) if method=='proposed' else old[method,k,metric]
                cells.append(cell(value))
            lines.append(label+' & '+' & '.join(cells)+r'\\')
    write('final_main.tex',lines+[r'\bottomrule\end{tabular}\end{table*}'])
    lines=[r'\begin{table}[t]\centering\small',r'\caption{Normal-statistics ablation with the same multiscale features, no propagation, and fixed $2\times2$ image scoring. Entries are image / pixel AUROC (\%).}',r'\label{tab:statistics}',r'\setlength{\tabcolsep}{4pt}\begin{tabular}{lcc}\toprule Patch score & 1-shot & 8-shot\\\midrule']
    for m,label in [('fusion','Nearest normal patch'),('nn_subspace','+ Local subspaces'),('density','+ Radius normalization'),('joint_density','Both components')]:
        cells=[' / '.join(f'{stat(k,m,metric=q)[0]:.2f}' for q in ['image_auroc','pixel_auroc']) for k in [1,8]]
        lines.append(label+' & '+' & '.join(cells)+r'\\')
    write('final_statistics.tex',lines+[r'\bottomrule\end{tabular}\end{table}'])
    lines=[r'\begin{table}[t]\centering\small',r'\caption{Propagation and image aggregation, holding normal-statistics modeling fixed. Image AUROC (\%) is shown; propagation changes pixel AUROC, whereas aggregation alone does not.}',r'\label{tab:spatial}',r'\setlength{\tabcolsep}{5pt}\begin{tabular}{llcc}\toprule Propagation & Score & 1-shot & 8-shot\\\midrule']
    for m,prop in [('joint_density','None'),('peak','Peak-preserving')]:
        for rule,label in [('top1',r'Top 1\%'),('local2x2',r'$2\times2$')]:
            lines.append(prop+' & '+label+' & '+' & '.join(f'{stat(k,m,rule)[0]:.2f}' for k in [1,8])+r'\\')
    write('final_spatial.tex',lines+[r'\bottomrule\end{tabular}\end{table}'])
    ext={1:json.loads((DATA/'subspacead_one_shot/comparison.json').read_text())}
    ext.update({k:json.loads((DATA/f'subspacead_g_few_shot/shot_{k}/paired/comparison.json').read_text()) for k in [2,4,8]})
    small=json.loads((DATA/'subspacead_small_one_shot/comparison.json').read_text())
    lines=[r'\begin{table*}[t]\centering\small',r'\caption{External-method comparison on the same six categories and reference identities. Entries are image / pixel AUROC (\%). SubspaceAD-S uses 448-square inputs; SubspaceAD-G uses 672-square inputs and a larger backbone. Our method uses 448+672 short-edge inputs. These are system comparisons rather than a common-feature ablation.}',r'\label{tab:external}',r'\setlength{\tabcolsep}{8pt}\begin{tabular}{llcccc}\toprule Method & Backbone & 1-shot & 2-shot & 4-shot & 8-shot\\\midrule']
    sm=small['summary'];lines.append(f"SubspaceAD-S & ViT-S/14 & {100*sm['subspace_image']:.2f} / {100*sm['subspace_pixel']:.2f} & -- & -- & --"+r'\\')
    lines.append('SubspaceAD-G & ViT-G/14 & '+' & '.join(f"{100*ext[k]['summary']['subspace_image']:.2f} / {100*ext[k]['summary']['subspace_pixel']:.2f}" for k in [1,2,4,8])+r'\\')
    lines.append('Proposed method & ViT-S/14 & '+' & '.join(' / '.join(f'{stat(k,metric=q)[0]:.2f}' for q in ['image_auroc','pixel_auroc']) for k in [1,2,4,8])+r'\\')
    write('final_external.tex',lines+[r'\bottomrule\end{tabular}\end{table*}'])
    lines=[r'\begin{table*}[t]\centering\small',r'\caption{Proposed method by category. Entries are image / pixel AUROC (\%), averaged over three reference sets. Category-level standard deviations and every configuration are provided with the evaluation tables.}',r'\label{tab:categoryfinal}',r'\setlength{\tabcolsep}{12pt}\begin{tabular}{lcccc}\toprule Category & 1-shot & 2-shot & 4-shot & 8-shot\\\midrule']
    categories=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
    for c in categories:
        cells=[]
        for k in [1,2,4,8]:
            g=[r for r in full if (r['shot'],r['category'],r['map'],r['rule'])==(k,c,'peak','local2x2')]
            cells.append(' / '.join(f'{100*statistics.mean(r[q] for r in g):.2f}' for q in ['image_auroc','pixel_auroc']))
        lines.append(c.replace('_',' ').replace('chewinggum','chewing gum').title()+' & '+' & '.join(cells)+r'\\')
    write('final_categories.tex',lines+[r'\bottomrule\end{tabular}\end{table*}'])
    eff=json.loads((DATA/'report_completion/efficiency/summary.json').read_text())
    lines=[r'\begin{table*}[t]\centering\small',r'\caption{Same-session efficiency on a shared RTX A6000. End-to-end prediction includes RGB reading, features, all scoring steps, and original-size heatmap rendering, but excludes PNG/CSV export. Bank fitting excludes model loading. GPU memory is the maximum allocated over setup and prediction; the RGB template uses CPU only.}',r'\label{tab:efffinal}',r'\setlength{\tabcolsep}{8pt}\begin{tabular}{lrrrrrr}\toprule & \multicolumn{3}{c}{1-shot} & \multicolumn{3}{c}{8-shot}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'Method & ms/image & Bank (s) & GPU MiB & ms/image & Bank (s) & GPU MiB\\\midrule']
    for m,label in [('template','RGB template'),('part2_448','AnomalyDINO, 448'),('fusion','Aligned multiscale'),('joint_density','+ Normal statistics'),('peak_top1','+ Peak propagation'),('final_2x2','Proposed method')]:
        cells=[]
        for k in [1,8]:
            x=next(x for x in eff if (x['shot'],x['variant'])==(k,m))
            cells += [f"{x['mean_ms']:.1f}",f"{x['mean_bank_ms']/1000:.2f}",'--' if x['overall_peak_allocated_mib'] is None else f"{x['overall_peak_allocated_mib']:.1f}"]
        lines.append(label+' & '+' & '.join(cells)+r'\\')
    write('final_efficiency.tex',lines+[r'\bottomrule\end{tabular}\end{table*}'])
    inline=[line.replace(r'\begin{table*}[t]\centering\small',r'\begingroup\centering\small').replace(r'\caption{',r'\captionof{table}{') for line in lines]
    write('final_efficiency_inline.tex',inline+[r'\bottomrule\end{tabular}\par\endgroup'])
    # A compact vector diagram with distinct reference fitting and query scoring.
    fig,ax=plt.subplots(figsize=(9,2.05));ax.set(xlim=(0,10),ylim=(0,2.3));ax.axis('off')
    boxes=[(.1,1.3,1.6,.65,'K normal images\n8 rotated views'),(2.1,1.3,2.15,.65,'Frozen ViT-S/14\n448 + 672, aligned'),
           (4.7,1.3,2,.65,'Normal patch bank\nlocal PCA + radii'),(.1,.2,1.6,.65,'Product image'),
           (2.1,.2,2.15,.65,'Same frozen features\nforeground patch grid'),(4.7,.2,2,.65,'Nearest distance +\nnormality residual'),
           (7.1,.2,2.65,.65,'Peak-preserving propagation\n2 x 2 image score + heatmap')]
    for x,y,w,h,title in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',facecolor='#eaf2fa',edgecolor='#32658f',lw=1))
        ax.text(x+w/2,y+h/2,title,ha='center',va='center',fontsize=8)
    for a,b in [((1.75,1.625),(2.05,1.625)),((4.3,1.625),(4.65,1.625)),((1.75,.525),(2.05,.525)),((4.3,.525),(4.65,.525)),((6.75,.525),(7.05,.525)),((5.7,1.25),(5.7,.9))]:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=11,color='#31526b'))
    ax.text(8.4,1.58,'20 separate normal images\ncalibrate the OK/NG threshold',ha='center',va='center',fontsize=8)
    ax.add_patch(FancyArrowPatch((8.4,1.25),(8.4,.9),arrowstyle='-|>',mutation_scale=11,color='#31526b'))
    fig.savefig(FIG/'final_pipeline.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,2.45),layout='constrained')
    for ax,metric,title in zip(axes,['image_auroc','pixel_auroc'],['Image detection','Pixel localization']):
        for m,label,color in [('part2_448','AnomalyDINO 448','#687685'),('scale672','Single-scale 672','#c28f2c'),('fusion448_672','Multiscale','#3687b7'),('proposed','Proposed','#107e70')]:
            vals=[stat(k,metric=metric) if m=='proposed' else old[m,k,metric] for k in [1,2,4,8]]
            ax.errorbar([1,2,4,8],[v[0] for v in vals],yerr=[v[1] for v in vals],label=label,color=color,marker='o',ms=3,capsize=2,lw=1.2)
        ax.set(title=title,xlabel='Normal references',ylabel='AUROC (%)',xticks=[1,2,4,8]);ax.grid(alpha=.15)
    axes[0].legend(fontsize=6.5,loc='lower right');fig.savefig(FIG/'final_shot_curves.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,2.25),layout='constrained');x=np.arange(6)
    for off,k,color in [(-.18,1,'#168979'),(.18,8,'#4c78a8')]:
        changes=[]
        for c in categories:
            a=[r['image_auroc'] for r in full if (r['shot'],r['category'],r['map'],r['rule'])==(k,c,'peak','top1')]
            b=[r['image_auroc'] for r in full if (r['shot'],r['category'],r['map'],r['rule'])==(k,c,'peak','local2x2')]
            changes.append(100*(np.mean(b)-np.mean(a)))
        ax.bar(x+off,changes,width=.34,label=f'{k}-shot',color=color)
    ax.axhline(0,color='#555',lw=.7);ax.set(xticks=x,xticklabels=['Candle','Capsules','Cashew','Chewing gum','Fryum','Pipe fryum'],ylabel='Image AUROC change (pp)');ax.legend(ncol=2,fontsize=7);ax.grid(axis='y',alpha=.15)
    fig.savefig(FIG/'final_category_changes.pdf');plt.close(fig)
    # Real image crops and original float32 maps; display scaling is column-wise only.
    source=ROOT/'tmp/final_report_assets';cases=json.loads((DATA/'report_completion/qualitative/cases.json').read_text())
    if all((source/(c['category']+'_maps.npz')).exists() and (source/(c['category']+'.jpg')).exists() for c in cases):
        arrays=[]
        for c in cases:
            with np.load(source/(c['category']+'_maps.npz')) as a:arrays.append({k:a[k] for k in a.files})
        limits={k:max(float(a[k].max()) for a in arrays) for k in ['part2','joint','final']}
        fig,axes=plt.subplots(5,5,figsize=(7,6.2),layout='constrained')
        for row,(case,a) in enumerate(zip(cases,arrays)):
            c=case['category'];rgb=np.array(Image.open(source/(c+'.jpg')).convert('RGB'));x0,y0,x1,y1=case['crop'];crop=(slice(y0,y1),slice(x0,x1))
            axes[row,0].imshow(rgb);axes[row,0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color='cyan',lw=.8))
            axes[row,0].set_title(c.replace('_',' ')+' '+Path(case['image_path']).stem,fontsize=8)
            axes[row,1].imshow(rgb[crop]);truth=a['truth'][crop]
            if truth.any():axes[row,1].contour(truth,levels=[.5],colors=['cyan'],linewidths=.8)
            axes[row,1].set_title('GT: defect' if a['truth'].any() else 'GT: normal',fontsize=7)
            for col,key in enumerate(['part2','joint','final'],2):
                art=axes[row,col].imshow(a[key][crop],cmap='inferno',vmin=0,vmax=limits[key])
                if truth.any():axes[row,col].contour(truth,levels=[.5],colors=['cyan'],linewidths=.7)
                if row==0:fig.colorbar(art,ax=axes[:,col],location='bottom',fraction=.025,pad=.02,format='%.2f')
            axes[row,2].set_title('448: '+case['baseline_decision'],fontsize=7)
            axes[row,3].set_title('Before 2x2: '+case['peak_top1']['decision'],fontsize=7)
            # The decision belongs to the peak map; display that map in both columns.
            axes[row,3].images[0].set_data(a['final'][crop]);axes[row,3].images[0].set_clim(0,limits['final'])
            axes[row,4].set_title('Proposed: '+case['final_2x2']['decision'],fontsize=7)
            for axis in axes[row]:axis.axis('off')
        fig.savefig(FIG/'final_cases.png',dpi=220);plt.close(fig)
    elif not (FIG/'final_cases.png').is_file():
        raise FileNotFoundError('Case montage requires original images and float maps in tmp/final_report_assets')
    else:
        print('Preserved versioned case montage; original images/maps are needed only to redraw it.')
    audit=dict(main_methods=[x[0] for x in methods],source_records=len(full),source_summary_groups=len(summary),
               figures=['final_pipeline.pdf','final_shot_curves.pdf','final_category_changes.pdf','final_cases.png'])
    (OUT/'final_assets_manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Generated final report tables and figures from measured records.')


if __name__=='__main__':main()
