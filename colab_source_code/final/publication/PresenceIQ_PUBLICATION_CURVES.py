# PresenceIQ | publication figure extension | CPU only | no inference or fitting
from pathlib import Path
import hashlib, zipfile, json, io, os, tempfile, shutil, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

CFG=dict(accept_authorized_offline_processing=True, # Only use if permitted by dataset terms.
         input_dir='/content', mount_drive=True, show_figures=True, auto_download=True,
         dpi=400, output_dir='/content/PresenceIQ_PUBLICATION_CURVES')
PINS={
 'PresenceIQ_V13_3B_checkpoint (2).zip':'9d5335b7882e0e4f8d9a5470a53515dbc0f2a5d334d41cbe3ffde279935d9f9c',
 'PresenceIQ_V13_3C_TEST_COMPLETE (1).zip':'26d2fb5e9404832eb36d38dca912aad8c67d8a0cda3aeaf6dd8e450923a34f8b',
 'PresenceIQ_FINAL_E3A_COMPLETE.zip':'6e27b2f37ed5c25e9ac2ff98b1d2f9c8d613e0f6c1184b826d7bdcf0f7afd339',
 'PresenceIQ_FINAL_E3B_RAW_COMPLETE.zip':'60e330e9582c319a7b116abf546a81747de038ab2afae8b6981e399a190f8a80',
 'PresenceIQ_FINAL_E5_COMPLETE.zip':'8eb0e5614c6923dbffcc190d376004efdbe061fb948432411fcd75afbf09d2e9',
 'PresenceIQ_FINAL_E6_COMPLETE(1).zip':'cd521f9c867e51f9297789cf63a9c707c29fbe166e2d764c1dc9399ea19a2fc5'}
MODES=['FP32','FP16']; COLORS=['#17658a','#cf6b31','#467d57','#89639a','#ae933d','#687786']
SCORES=['confidence_uncertainty','abs_count_difference','unmatched_fraction','geometric_uncertainty']
SNAMES=['Confidence uncertainty','Absolute count difference','Unmatched fraction','Geometry uncertainty']
OUTCOMES=['any_count_error','any_detection_error']; ONAMES=['Any count error','Any detection error']
METHODS=['FP32','FP16','PERIODIC','PATU_V2','V21','INIT_RANDOM']; MNAMES=['FP32','FP16','Periodic','PATU V2','PATU V2.1','Init. random']
FIGS=[]; TABLES={}; CHECKS=[]
def require(x,m):
    if not x: raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(z,n,**kw):return pd.read_csv(z.open(n),**kw)
def js(z,n):return json.loads(z.read(n))
def walk_zips(root):
    for d,dirs,names in os.walk(root):
        dirs[:]=[v for v in dirs if v not in ['drive','sample_data','.git','__pycache__']]
        for n in names:
            if n.endswith('.zip'):yield Path(d)/n

def locate():
    root=Path(CFG['input_dir']); roots=[root]
    if CFG['mount_drive'] and Path('/content/drive/MyDrive/PresenceIQ').exists(): roots.append(Path('/content/drive/MyDrive/PresenceIQ'))
    found={}; cache=Path(tempfile.mkdtemp(prefix='presenceiq_curves_'))
    for r in roots:
        if not r.exists():continue
        for p in walk_zips(r):
            if p.name.startswith('PresenceIQ_PUBLICATION_PRIVATE_INPUTS'):
                with zipfile.ZipFile(p) as z:
                    for n,h in PINS.items():
                        if n in z.namelist():
                            b=z.read(n);require(sha(b)==h,'Bundle fingerprint mismatch '+n);q=cache/n;q.write_bytes(b);found[n]=q
            elif p.name in PINS or ('E6_COMPLETE' in p.name and p.name.endswith('.zip')):
                h=digest(p)
                for n,v in PINS.items():
                    if h==v:found[n]=p
    require(set(found)==set(PINS),'Missing exact archives: '+', '.join(sorted(set(PINS)-set(found)))+'; upload PresenceIQ_PUBLICATION_PRIVATE_INPUTS.zip')
    return found,cache

def verify(p,n):
    require(digest(p)==PINS[n],n+' archive pin');z=zipfile.ZipFile(p);m=js(z,'manifest.json');h=m.get('file_hashes',m)
    require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(h)|{'manifest.json'},n+' inventory')
    require(all(sha(z.read(k))==v for k,v in h.items()),n+' member hash'); CHECKS.append(dict(check=n,detail=f'{len(h)} members verified',status='PASS'));print('[PIN PASS]',n,len(h),flush=True);return z

def iou(a,b):
    a=np.asarray(a).reshape(-1,4);b=np.asarray(b).reshape(-1,4)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]));inter=wh.prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-15)
def greedy(m,t):
    hits=np.zeros(m.shape[0],bool); used=np.zeros(m.shape[1],bool)
    if not len(used):return hits
    for j,row in enumerate(m):
        v=np.where(used,-1,row);k=int(v.argmax())
        if v[k]>=t:used[k]=True;hits[j]=True
    return hits

def curve_data(records,gts,thresholds,tag):
    # Exact original V13.3C ordering: image then stable within-image score rank.
    frames=sorted(gts);ng=sum(len(gts[k]) for k in frames);rows=[];allcurves={};base={};framecounts={}
    for mode in MODES:
        matrices=[];conf=[];keys=[];counts=[];ranks=[]
        for k in frames:
            p=np.asarray(records[mode][k],float).reshape(-1,5);p=p[np.argsort(-p[:,4],kind='stable')];matrices.append(iou(p[:,:4],gts[k]));conf.extend(p[:,4]);keys.extend([k]*len(p));ranks.extend(range(len(p)));counts.append(len(p))
        s=np.asarray(conf);order=np.lexsort((np.asarray(ranks),np.asarray(keys),-s));assert len(s)
        for t in thresholds:
            h=np.concatenate([greedy(m,t) for m in matrices]);tp=np.cumsum(h[order]);rec=tp/ng;pr=tp/np.arange(1,len(tp)+1);env=np.maximum.accumulate(pr[::-1])[::-1];grid=np.linspace(0,1,101);idx=np.searchsorted(rec,grid);ap=float(np.where(idx<len(env),env[np.minimum(idx,len(env)-1)],0).mean());rows.append(dict(dataset=tag,precision=mode,iou=t,gt=ng,predictions=len(s),AP101=ap));allcurves[mode,t]=(rec,pr,env)
            if abs(t-.5)<1e-9:base[mode]=(s,h);framecounts[mode]=(frames,counts,matrices)
        print('[DETECTION CURVES]',tag,mode,len(s),'proposals',ng,'GT',flush=True)
    return pd.DataFrame(rows),allcurves,base,framecounts

def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'grid.linewidth':.6,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none','lines.linewidth':1.9})
def finish(fig,name,caption,out):
    fig.tight_layout(pad=1.5);fig.savefig(out/(name+'.png'),dpi=CFG['dpi'],bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');FIGS.append(dict(figure=name,caption=caption));
    if CFG['show_figures']:plt.show()
    plt.close(fig);print('[FIGURE]',name,flush=True)
def axes01(ax,x,y):ax.set(xlim=(0,1.01),ylim=(0,1.02),xlabel=x,ylabel=y)
def legend(ax):ax.legend(loc='best',frameon=False)
def ecdf(ax,x,label,color):
    a=np.sort(np.asarray(x)); ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=label,color=color)

def main():
    require(CFG['accept_authorized_offline_processing'],'Confirm authorized private offline processing first.')
    if CFG['mount_drive']:
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except ImportError:pass
    out=Path(CFG['output_dir']);out.mkdir(parents=True,exist_ok=True);FIGS.clear();TABLES.clear();CHECKS.clear();setup()
    files,cache=locate();zlist=[verify(files[n],n) for n in PINS];gtz,az,scz,iz,tz,ez=zlist
    try:
        bm=read(az,'benchmark_manifest.csv',dtype={'group':str});bm=bm.query("split=='test'");labels=read(gtz,'person_boxes_deduplicated.csv');labels=labels[labels.image.isin(bm.image)]
        require(len(bm)==607 and len(labels)==12627 and (labels.class_id==0).all(),'AIRC population'); require(np.array_equal(bm.image.map(labels.groupby('image').size()).fillna(0).to_numpy(),bm.person_unique.to_numpy()),'GT count pin')
        gts={k:np.empty((0,4)) for k in bm.image}
        for k,g in labels.groupby('image',sort=False):
            a=g[['cx','cy','w','h']].to_numpy(float);gts[k]=np.column_stack((a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2))
        preds=read(az,'test/predictions.csv');records={m:{k:np.empty((0,5)) for k in gts} for m in MODES}
        for (m,k),g in preds.groupby(['precision','image'],sort=False):records[m][k]=g[['x1','y1','x2','y2','confidence']].to_numpy(float)
        require(all(set(records[m])==set(gts) for m in MODES),'prediction image membership')
        # Use JSON original predictions to verify CSV row counts and exact values (float parse tolerance).
        for m in MODES:
            seen=set()
            for n in az.namelist():
                if n.startswith('test/'+m+'/') and n.endswith('.json') and n.split('/')[-1][:4].isdigit():
                    for r in js(az,n):
                        k=r['image'];require(k not in seen and k in gts,'duplicate/missing raw prediction');seen.add(k);require(np.allclose(records[m][k],np.asarray(r['boxes']).reshape(-1,5),rtol=1e-12,atol=1e-14),'CSV raw prediction mismatch')
            require(seen==set(gts),'raw prediction coverage')
        ap,curves,base,fc=curve_data(records,gts,np.linspace(.5,.95,10),'AIRC test');original=read(az,'test/ap_metrics.csv').query("subset=='all' and policy=='deduplicated'")
        for m in MODES:
            t=ap[ap.precision==m];r=original[original.precision==m].iloc[0];require(np.allclose([t.AP101.iloc[0],t.AP101.mean()],[r.AP50,r.AP50_95],rtol=1e-10,atol=1e-12),'original AP mismatch '+m)
        CHECKS.append(dict(check='AIRC AP reconstruction',detail='AP50 and AP50-95 reproduce both original modes',status='PASS'));TABLES['ap_by_iou']=ap
        # IndoorCrowd uses cached proposals >=0.10. No full low-floor AP claim.
        ig={};ir={m:{} for m in MODES}
        for n in iz.namelist():
            if n.startswith('raw/'):
                wrapper=js(iz,n);p=wrapper['payload'];ig[n]=np.array([[b[x] for x in ['x1','y1','x2','y2']] for b in p['gt']],float).reshape(-1,4)
                for m in MODES:ir[m][n]=np.array([[b[x] for x in ['x1','y1','x2','y2','confidence']] for b in p['boxes']['GPU_'+m]],float).reshape(-1,5)
        require(len(ig)==500 and sum(map(len,ig.values()))==3150,'IndoorCrowd population')
        ia,ic,ib,ifc=curve_data(ir,ig,[.5],'IndoorCrowd restricted >=0.10');TABLES['indoor_truncated_ap']=ia
        # Export compact 101-point precision envelopes and exact error ROC/PR coordinates.
        prrows=[]
        for tag,cc in [('AIRC test',curves),('IndoorCrowd restricted >=0.10',ic)]:
            for (m,t),(r,p,e) in cc.items():
                grid=np.linspace(0,1,101);idx=np.searchsorted(r,grid);vals=np.where(idx<len(e),e[np.minimum(idx,len(e)-1)],0)
                prrows.extend(dict(dataset=tag,precision=m,iou=t,recall=x,interpolated_precision=y) for x,y in zip(grid,vals))
        TABLES['detection_pr_101_points']=pd.DataFrame(prrows)
        # 01 detection PR, AP-IoU
        fig,axs=plt.subplots(1,2,figsize=(10,4.1))
        for j,m in enumerate(MODES):
            for t,ls in [(.5,'-'),(.75,'--')]:
                k=min([x for mode,x in curves if mode==m],key=lambda x:abs(x-t));r,p,e=curves[m,k];a=ap[(ap.precision==m)&(ap.iou==k)].AP101.iloc[0];axs[0].plot(r,e,ls if j==0 else ('-.' if t==.5 else ':'),color=COLORS[j],label=f'{m}, IoU {t:.2f} (AP {a:.3f})')
            a=ap[ap.precision==m];axs[1].plot(a.iou,a.AP101,'o-',color=COLORS[j],label=m)
        axes01(axs[0],'Recall','Interpolated precision');axs[0].set_title('(a) Detection PR');axs[1].set(xlabel='IoU threshold',ylabel='AP (101-point)',ylim=(0,1),title='(b) Localization sensitivity');[legend(a) for a in axs];finish(fig,'F01_detection_PR_AP','AIRC 607-image test; original single-class AP protocol, not COCO evaluation.',out)
        # 02 confidence threshold sweep; 03 free response ROC (not conventional ROC).
        threshold_rows=[];froc=[];fr=read(az,'test/frame_metrics.csv',dtype={'group':str}).query("policy=='deduplicated' and threshold==0.25")
        for m in MODES:
            s,h=base[m];ng=12627
            for t in np.linspace(.001,.999,250):
                keep=s>=t;tp=int(h[keep].sum());fp=int(keep.sum()-tp);fn=ng-tp;threshold_rows.append(dict(precision=m,threshold=t,TP=tp,FP=fp,FN=fn,precision_score=tp/max(1,tp+fp),recall=tp/ng,F1=2*tp/max(1,2*tp+fp+fn),FP_per_image=fp/607))
            keep=s>=.25;v=fr[fr.precision==m];require((int(h[keep].sum()),int(keep.sum()-h[keep].sum()),int(ng-h[keep].sum()))==tuple(v[['tp','fp','fn']].sum()),'operating point mismatch')
        sweep=pd.DataFrame(threshold_rows);TABLES['confidence_sweep']=sweep
        fig,axs=plt.subplots(1,3,figsize=(12.5,3.8),sharex=True)
        for j,m in enumerate(MODES):
            a=sweep[sweep.precision==m]
            for ax,c,title in zip(axs,['precision_score','recall','F1'],['Precision','Recall','F1']):ax.plot(a.threshold,a[c],color=COLORS[j],ls='-' if j==0 else '--',label=m);ax.axvline(.25,color='.5',ls=':',lw=1);ax.set(xlabel='Confidence threshold',ylabel=title,ylim=(0,1.02))
        legend(axs[-1]);finish(fig,'F02_threshold_sweep','AIRC detection threshold sensitivity; dotted line marks frozen 0.25, no threshold selected from test.',out)
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for j,m in enumerate(MODES):
            a=sweep[sweep.precision==m];axs[0].plot(a.FP_per_image,a.recall,color=COLORS[j],ls='-' if j==0 else '--',label=m);r,p,e=ic[m,.5];axs[1].plot(r,p,color=COLORS[j],ls='-' if j==0 else '--',label=m)
        axs[0].set_xscale('symlog',linthresh=.1);axs[0].set(xlabel='False positives per image (symlog)',ylabel='Recall',ylim=(0,1),title='(a) AIRC free-response ROC');axes01(axs[1],'Recall','Precision');axs[1].set_title('(b) IndoorCrowd PR (floor 0.10)');[legend(a) for a in axs];finish(fig,'F03_FROC_external_PR','FROC uses false positives/image, not FPR; IndoorCrowd curve uses confidence-ordered greedy matching and is truncated by cached confidence floor 0.10.',out)
        # 04-05 calibration: scores versus empirical one-to-one detection correctness.
        bins=[];cal=[]
        for tag,bb in [('AIRC test',base),('IndoorCrowd restricted',ib)]:
            for m in MODES:
                ss,hh=bb[m]
                for floor in ([.001,.25] if tag=='AIRC test' else [.10,.25]):
                    a=ss>=floor;s=ss[a];y=hh[a].astype(int);edges=np.linspace(0,1,16);bi=np.minimum(np.searchsorted(edges,s,side='right')-1,14);ece=0
                    for b in range(15):
                        q=bi==b
                        if not q.any():continue
                        c=s[q].mean();acc=y[q].mean();ece+=q.sum()/len(s)*abs(c-acc);bins.append(dict(dataset=tag,precision=m,floor=floor,bin=b,n=q.sum(),mean_confidence=c,empirical_correctness=acc))
                    cal.append(dict(dataset=tag,precision=m,floor=floor,n=len(s),ECE15=ece,Brier=np.mean((s-y)**2),proposal_AUROC=roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan,proposal_AP=average_precision_score(y,s) if len(np.unique(y))==2 else np.nan))
        bd=pd.DataFrame(bins);cd=pd.DataFrame(cal);TABLES['reliability_bins']=bd;TABLES['calibration_metrics']=cd
        for k,tag in enumerate(['AIRC test','IndoorCrowd restricted'],4):
            fig,axs=plt.subplots(1,2,figsize=(10,4.1));floor=.25
            for j,m in enumerate(MODES):
                d=bd[(bd.dataset==tag)&(bd.precision==m)&(bd.floor==floor)];c=cd[(cd.dataset==tag)&(cd.precision==m)&(cd.floor==floor)].iloc[0];axs[0].plot(d.mean_confidence,d.empirical_correctness,'o-',color=COLORS[j],label=f'{m}: ECE {c.ECE15:.3f}');axs[1].bar(d['bin']/15+(.034 if j else .008),d.n,width=.025,alpha=.8,color=COLORS[j],label=m)
            axs[0].plot([0,1],[0,1],'--',color='.5',label='Perfect calibration');axes01(axs[0],'Mean confidence','Empirical correctness');axs[0].set_title('(a) Reliability diagram');axs[1].set(xlabel='Confidence bin (lower edge)',ylabel='Retained detections',title='(b) Calibration sample support',xlim=(0,1));[legend(a) for a in axs];finish(fig,f'F{k:02d}_calibration_'+('AIRC' if k==4 else 'IndoorCrowd'),f'{tag}; retained proposals >=0.25; 15 equal-width bins; missed GT excluded from calibration denominator.',out)
        # 06: candidate correctness ROC, explicitly conditional on emitted predictions.
        fig,axs=plt.subplots(1,2,figsize=(10,4.1))
        for ax,tag,bb in zip(axs,['AIRC test','IndoorCrowd restricted'],[base,ib]):
            for j,m in enumerate(MODES):
                s,h=bb[m];a=s>=.25;s=s[a];y=h[a].astype(int);f,t,_=roc_curve(y,s);ax.plot(f,t,color=COLORS[j],label=f'{m} (AUROC {roc_auc_score(y,s):.3f})')
            ax.plot([0,1],[0,1],'--',color='.5');axes01(ax,'False-positive rate among candidates','True-positive rate among candidates');ax.set_title(tag);legend(ax)
        finish(fig,'F06_proposal_correctness_ROC','ROC for distinguishing matched from unmatched emitted detections at confidence >=0.25, not background-vs-object ROC.',out)
        # 07-10: genuine binary image error ROC, PR and tie-preserving risk coverage.
        paired=read(az,'test/paired_metrics.csv').query('threshold==0.25');joined=fr.merge(paired[['image']+SCORES[1:]],on='image',validate='many_to_one');ur=[];rc=[];rocpr=[];orig=read(az,'test/uncertainty_metrics.csv')
        for m in MODES:
            d=joined[joined.precision==m];require(len(d)==607,'error cohort')
            for outcome in OUTCOMES:
                y=(d.count_error!=0).astype(int).to_numpy() if outcome==OUTCOMES[0] else ((d.fp+d.fn)>0).astype(int).to_numpy()
                for sname in SCORES:
                    s=d[sname].to_numpy();auc=roc_auc_score(y,s);av=average_precision_score(y,s);o=orig[(orig.precision==m)&(orig.outcome==outcome)&(orig.score==sname)].iloc[0];require(np.allclose([auc,av],[o.AUROC,o.AUPRC]),'error discrimination mismatch');ur.append(dict(precision=m,outcome=outcome,score=sname,AUROC=auc,AUPRC=av,prevalence=y.mean(),n=len(y)))
                    fx,ty,th=roc_curve(y,s,drop_intermediate=False)
                    rocpr.extend(dict(precision=m,outcome=outcome,score=sname,curve='ROC',x=x,y=v,threshold=t if np.isfinite(t) else None) for x,v,t in zip(fx,ty,th))
                    py,rx,pt=precision_recall_curve(y,s);rocpr.extend(dict(precision=m,outcome=outcome,score=sname,curve='PR',x=x,y=v,threshold=pt[i] if i<len(pt) else None) for i,(x,v) in enumerate(zip(rx,py)))
                    for c in np.unique(s):
                        keep=s<=c;rc.append(dict(precision=m,outcome=outcome,score=sname,coverage=keep.mean(),risk=y[keep].mean(),count_MAE=np.abs(d.count_error.to_numpy()[keep]).mean()))
        u=pd.DataFrame(ur);rct=pd.DataFrame(rc);TABLES['uncertainty_discrimination']=u;TABLES['risk_coverage']=rct;TABLES['image_error_ROC_PR_points']=pd.DataFrame(rocpr)
        CHECKS.append(dict(check='Image-error AUROC/AUPRC',detail='16 original score/outcome/precision records reproduced',status='PASS'))
        for k,(m,typ) in enumerate([(m,t) for m in MODES for t in ['ROC','PR']],7):
            fig,axs=plt.subplots(1,2,figsize=(10.5,4.2));d=joined[joined.precision==m]
            for ax,o,ttl in zip(axs,OUTCOMES,ONAMES):
                y=(d.count_error!=0).astype(int).to_numpy() if o==OUTCOMES[0] else ((d.fp+d.fn)>0).astype(int).to_numpy()
                for j,(sname,lbl) in enumerate(zip(SCORES,SNAMES)):
                    s=d[sname].to_numpy();rr=u[(u.precision==m)&(u.outcome==o)&(u.score==sname)].iloc[0]
                    if typ=='ROC':x,v,_=roc_curve(y,s);metric=rr.AUROC
                    else:v,x,_=precision_recall_curve(y,s);metric=rr.AUPRC
                    ax.plot(x,v,color=COLORS[j],label=f'{lbl} ({metric:.3f})')
                if typ=='ROC':ax.plot([0,1],[0,1],'--',color='.5');axes01(ax,'False-positive rate','True-positive rate')
                else:ax.axhline(y.mean(),color='.5',ls='--',label=f'Prevalence {y.mean():.3f}');axes01(ax,'Recall of error cases','Precision of error cases')
                ax.set_title(ttl);legend(ax)
            finish(fig,f'F{k:02d}_{m}_error_{typ}',f'{m} AIRC image-level error discrimination; fixed scores, 607 test images; no fitting.',out)
        fig,axs=plt.subplots(2,2,figsize=(10.5,7.6),sharex=True,sharey=True)
        for i,m in enumerate(MODES):
            for j,o in enumerate(OUTCOMES):
                ax=axs[i,j];q=rct[(rct.precision==m)&(rct.outcome==o)]
                for h,(sname,lbl) in enumerate(zip(SCORES,SNAMES)):
                    a=q[q.score==sname];ax.step(a.coverage,a.risk,where='post',color=COLORS[h],label=lbl)
                ax.axhline(u[(u.precision==m)&(u.outcome==o)].prevalence.iloc[0],color='.5',ls=':');axes01(ax,'Retained image coverage','Empirical error risk');ax.set_title(f'{m}: {ONAMES[j]}');legend(ax)
        finish(fig,'F11_risk_coverage','Tie-preserving coverage: retain frames below a fixed uncertainty cutoff; empirical binary error rate.',out)
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),sharey=True)
        for ax,m in zip(axs,MODES):
            q=rct[(rct.precision==m)&(rct.outcome==OUTCOMES[0])]
            for j,(sname,lbl) in enumerate(zip(SCORES,SNAMES)):
                a=q[q.score==sname];ax.step(a.coverage,a.count_MAE,where='post',color=COLORS[j],label=lbl)
            ax.set(xlabel='Retained image coverage',ylabel='Count MAE',title=m,xlim=(0,1.02));legend(ax)
        finish(fig,'F12_selective_count_MAE','Selective counting risk versus retained coverage, not a calibrated probability.',out)
        # 13-16: count agreement/error and external shift.
        fig,axs=plt.subplots(1,2,figsize=(10,4.2))
        for j,m in enumerate(MODES):
            d=fr[fr.precision==m];ecdf(axs[0],abs(d.count_error),m,COLORS[j]);axs[1].hist(d.count_error,bins=np.arange(fr.count_error.min()-.5,fr.count_error.max()+1.5),histtype='step',density=True,color=COLORS[j],label=m)
        axs[0].set(xlabel='Absolute count error',ylabel='Empirical cumulative probability',title='(a) Count error ECDF');axs[1].set(xlabel='Prediction minus reference count',ylabel='Relative frequency',title='(b) Signed error distribution');[legend(a) for a in axs];finish(fig,'F13_count_error_distribution','AIRC 607-image detection counts at confidence 0.25.',out)
        fig,axs=plt.subplots(1,2,figsize=(10,4.2))
        a=fr.pivot(index='image',columns='precision',values='pred');x=(a.FP32+a.FP16)/2;y=a.FP16-a.FP32;axs[0].scatter(x,y,s=12,alpha=.25,color=COLORS[0]);mu=y.mean();sd=y.std(ddof=1);axs[0].axhline(mu,color='.2',label=f'Mean {mu:.3f}');axs[0].axhline(mu+1.96*sd,color=COLORS[1],ls='--',label='Mean ± 1.96 SD');axs[0].axhline(mu-1.96*sd,color=COLORS[1],ls='--');axs[0].set(xlabel='Mean of paired counts',ylabel='FP16 minus FP32',title='(a) Descriptive Bland–Altman');legend(axs[0]);d=fr[fr.precision=='FP32'];hb=axs[1].hexbin(d['gt'],d['pred'],gridsize=24,mincnt=1,cmap='Blues');lim=max(d['gt'].max(),d['pred'].max());axs[1].plot([0,lim],[0,lim],'--',color='.45');axs[1].set(xlabel='Reference count',ylabel='FP32 count',title='(b) Count agreement');fig.colorbar(hb,ax=axs[1],label='Images');finish(fig,'F14_count_agreement','Paired precision difference and actual reference agreement. Agreement limits descriptive; correlated frames.',out)
        sc=read(scz,'frame_counts.csv');sc=sc[sc.strict_eligible==True];fig,axs=plt.subplots(1,2,figsize=(10.5,4.2))
        for ax,part in zip(axs,['A','B']):
            q=sc[sc.part==part];
            for j,m in enumerate(MODES):
                d=q.assign(err=(q[m.lower()+'_count']-q.reference_head_count).abs(),density=pd.cut(q.reference_head_count,[-1,10,25,50,np.inf],labels=['0–10','11–25','26–50','51+']));v=d.groupby('density',observed=True).err.mean();ax.plot(range(len(v)),v,'o-',color=COLORS[j],label=m);ax.set_xticks(range(len(v)),v.index)
            ax.set(xlabel='Annotated head count',ylabel='Mean absolute count error',title='SCUT-HEAD Part '+part);legend(ax)
        finish(fig,'F15_density_failure','Strict SCUT subsets; head references vs body detector counts, not object detection AP.',out)
        siz=read(ez,'09_indoor_size.csv');print('[SIZE TABLE]',siz.columns.tolist(),flush=True)
        # 16: paired geometry vs actual error; descriptive association.
        fig,axs=plt.subplots(1,2,figsize=(10,4.1))
        d=joined[joined.precision=='FP16'];hb=axs[0].hexbin(d.confidence_uncertainty,abs(d.count_error),gridsize=24,mincnt=1,cmap='Blues');fig.colorbar(hb,ax=axs[0],label='Images');axs[0].set(xlabel='Confidence uncertainty',ylabel='Absolute count error',title='(a) Confidence–error relationship');ecdf(axs[1],paired.geometric_uncertainty,'Geometry uncertainty',COLORS[0]);axs[1].set(xlabel='1 − matched mean IoU',ylabel='Empirical cumulative probability',title='(b) Paired geometry instability');legend(axs[1]);finish(fig,'F16_uncertainty_relationship','AIRC image-level score association and paired precision geometry, not epistemic uncertainty.',out)
        # 17-19: efficiency distribution, matched trade-off, factorial.
        tf=read(tz,'frame_timings.csv');jobs=read(tz,'job_metrics.csv');require(len(tf)==9600 and len(jobs)==96,'timing population');tf=tf.merge(jobs[['key','method']],on='key',validate='many_to_one');fig,axs=plt.subplots(1,2,figsize=(11,4.2))
        for j,(m,lbl) in enumerate(zip(METHODS,MNAMES)):
            a=tf[tf.method==m];ecdf(axs[0],a.total_ms,lbl,COLORS[j])
        axs[0].set(xlabel='Frame processing latency (ms)',ylabel='Empirical cumulative probability',title='(a) Pooled latency ECDF');legend(axs[0]);data=[tf[tf.method==m].total_ms for m in METHODS];bp=axs[1].boxplot(data,showfliers=False,patch_artist=True);[p.set_facecolor(COLORS[i]) for i,p in enumerate(bp['boxes'])];[p.set_alpha(.65) for p in bp['boxes']];axs[1].set_xticks(range(1,7),MNAMES,rotation=25,ha='right');axs[1].set(ylabel='Latency (ms)',title='(b) Descriptive frame latency');finish(fig,'F17_latency_distributions','Repeated frame timing records, pooled descriptively; unequal numbers of random-seed jobs. Outliers omitted in boxplot only.',out)
        mb=read(tz,'matched_blocks.csv');mac=read(tz,'macro_metrics.csv');fig,axs=plt.subplots(1,2,figsize=(11,4.2))
        for j,(m,lbl) in enumerate(zip(METHODS,MNAMES)):
            a=mb[mb.method==m];axs[0].scatter(np.full(len(a),j)+np.linspace(-.09,.09,len(a)),a.speedup_vs_fp32,s=20,color=COLORS[j],alpha=.7);q=mac[mac.method==m].iloc[0];axs[1].scatter(q.peak_allocated_bytes/2**20,q.mean_ms,s=60,color=COLORS[j],label=lbl)
        axs[0].axhline(1,color='.4',ls='--');axs[0].set_xticks(range(6),MNAMES,rotation=25,ha='right');axs[0].set(ylabel='Speedup vs matched FP32',title='(a) 12 matched blocks per method');axs[1].set(xlabel='Peak allocated memory (MiB)',ylabel='Mean latency (ms)',title='(b) Latency–memory trade-off');legend(axs[1]);finish(fig,'F18_efficiency_tradeoff','One T4 session, two windows of one recording; measured batch-1 costs. Matched blocks are not independent recordings.',out)
        fact=read(ez,'03_factorial_means.csv',dtype={'bits':str});fig,axs=plt.subplots(1,2,figsize=(10.5,4))
        for ax,col,ttl in zip(axs,['total_unmatched','id_partition_disagreements'],['Unmatched observations','ID partition disagreements']):
            ax.bar(fact.bits,fact[col],color=COLORS[0]);ax.set(xlabel='Confidence / geometry / membership intervention',ylabel=ttl);ax.tick_params(axis='x',rotation=30)
        finish(fig,'F19_factorial_mechanisms','Original W02 development factorial means; FP32 reference, not ground truth.',out)
        # 20-22: cohort heterogeneity, calibration by confidence floor, and size-specific failure.
        fig,axs=plt.subplots(1,2,figsize=(10.6,4.1))
        groups=sorted(fr.group.unique());x=np.arange(len(groups));width=.34
        for j,m in enumerate(MODES):
            q=fr[fr.precision==m].groupby('group').agg(mae=('count_error',lambda x:np.abs(x).mean()),TP=('tp','sum'),FN=('fn','sum')).reindex(groups);axs[0].bar(x+(j-.5)*width,q.mae,width,label=m,color=COLORS[j]);axs[1].bar(x+(j-.5)*width,q.TP/(q.TP+q.FN),width,label=m,color=COLORS[j])
        for ax,title,y in zip(axs,['(a) Count error by recording','(b) Detection recall by recording'],['Count MAE','Recall']):ax.set_xticks(x,groups);ax.set(xlabel='AIRC test recording',ylabel=y,title=title);legend(ax)
        axs[1].set_ylim(0,1.04);finish(fig,'F20_recording_heterogeneity','AIRC 607 test images partitioned by source recording. No per-frame independence assumption.',out)
        fig,axs=plt.subplots(1,2,figsize=(10.4,4.1))
        for ax,tag in zip(axs,['AIRC test','IndoorCrowd restricted']):
            q=cd[cd.dataset==tag];floors=sorted(q.floor.unique());x=np.arange(len(floors));width=.34
            for j,m in enumerate(MODES):
                a=q[q.precision==m].set_index('floor').reindex(floors);ax.bar(x+(j-.5)*width,a.ECE15,width,color=COLORS[j],label=m)
            ax.set_xticks(x,[f'{t:g}' for t in floors]);ax.set(xlabel='Minimum retained confidence',ylabel='ECE (15 fixed bins)',title=tag);legend(ax)
        finish(fig,'F21_calibration_floor_sensitivity','Conditional proposal calibration changes with confidence floor and sample mixture; no cross-dataset calibration ranking.',out)
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.1));print('[SIZE CATEGORIES]',siz['size'].unique(),flush=True)
        for ax,th in zip(axs,[.10,.25]):
            q=siz[np.isclose(siz.threshold,th)];cats=['small_area_lt_0.5pct','medium_0.5_to_2pct','large_ge_2pct'];require(set(cats)==set(q['size']),'size categories');x=np.arange(len(cats));width=.34
            for j,m in enumerate(MODES):
                a=q[q.precision=='GPU_'+m].set_index('size').reindex(cats);ax.bar(x+(j-.5)*width,a.recall,width,color=COLORS[j],label=m)
            ax.set_xticks(x,['Small (<0.5%)','Medium (0.5–<2%)','Large (≥2%)']);ax.set(xlabel='Reference box area / image area',ylabel='Recall at IoU 0.50',ylim=(0,1.02),title=f'Confidence ≥ {th:.2f}');legend(ax)
        finish(fig,'F22_target_size_recall','Restricted IndoorCrowd E4 size-bin recall; target-size association, not isolated causal effect.',out)
        # Export only aggregate data. Per-prediction boxes and per-image identifiers stay private.
        for n,d in TABLES.items():d.to_csv(out/(n+'.csv'),index=False)
        pd.DataFrame(FIGS).to_csv(out/'figure_index.csv',index=False);pd.DataFrame(CHECKS).to_csv(out/'audit_checks.csv',index=False)
        (out/'README.md').write_text('''# PresenceIQ publication figures\n\nAll plots use pinned historical evidence, not synthetic data. No training, GPU inference, threshold optimization or calibrated error-model fitting. AIRC detection AP uses the original single-class 101-point protocol, not COCO AP; test was previously used and historical membership is not fully authenticated. Candidate-level calibration and ROC concern emitted detections only: missing objects are excluded; no background true negatives were defined. Image-level ROC/PR define errors by actual count mismatch or FP+FN>0, not student attendance. AUPRC is average precision of binary error cases, distinct from detection AP. Risk–coverage retains all ties; raw confidence and paired instability are diagnostic scores, not uncertainty probabilities or Bayesian uncertainty. IndoorCrowd PR truncated at confidence 0.10; its curves use confidence-ordered greedy matching, unlike the maximum-cardinality matching used in the prior E4 detector summary. The E4 size-bin plots retain the original E4 metric convention; spatial compatibility unresolved and visual audit pending. SCUT head/body count targets differ. Timing distributions descriptive, repeated frames not independent; one T4 session. No universal PATU superiority or acceleration claims. Do not publish private archives or individual reference data. PNG figures at configured DPI, SVG editable vector. See figure_index.csv for precise captions.\n''')
        names=[n+'.csv' for n in TABLES]+['figure_index.csv','audit_checks.csv','README.md']+[f['figure']+ext for f in FIGS for ext in ['.png','.svg']];payload={n:(out/n).read_bytes() for n in names};manifest={n:sha(v) for n,v in payload.items()};dest=out.parent/'PresenceIQ_PUBLICATION_CURVES_COMPLETE.zip'
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for n,b in payload.items():z.writestr(n,b)
            z.writestr('manifest.json',json.dumps(manifest,sort_keys=True))
        with zipfile.ZipFile(dest) as z:require(z.testzip() is None and all(sha(z.read(n))==h for n,h in manifest.items()),'output verification')
        print('[COMPLETE]',len(FIGS),'figures;',len(TABLES),'metric tables;',len(manifest),'verified members;',dest,flush=True);print(cd.to_string(index=False));print(u.to_string(index=False))
        if CFG['auto_download']:
            try:
                from google.colab import files as cf
                cf.download(str(dest))
            except ImportError:pass
    finally:
        for z in zlist:z.close()
        shutil.rmtree(cache,ignore_errors=True)

if __name__=='__main__':main()
