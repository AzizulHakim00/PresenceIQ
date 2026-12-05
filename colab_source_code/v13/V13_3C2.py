# PresenceIQ V13.3C2 | CPU-only offline calibration and ablation
import os,sys,io,json,zipfile,hashlib,pickle
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
CFG=dict(input_zip='',output_dir='/content/presenceiq_v13_3c2',mount_drive=True,run_secondary=True,download=True,seed=42,C=.1,ridge_alpha=10.,thresholds=[round(x,3) for x in np.arange(.1,.901,.025)],coverages=[.25,.5,.75,.9,1.],bootstrap_reps=300,block_length=10)
EXPECTED='26d2fb5e9404832eb36d38dca912aad8c67d8a0cda3aeaf6dd8e450923a34f8b'
CONF=['conf_unc','conf_std','conf_min','conf_q10','conf_median','conf_q90','conf_max','low_score_fraction','near_threshold_fraction']
SCENE=['pred_count','area_mean','area_median','area_std','height_mean','center_y_mean','overlap_mean','overlap_fraction','small_fraction']
NUM=['abs_count_difference','unmatched_fraction','geometric_uncertainty','mean_abs_score_delta']
SETS={'B1_mean_confidence':['conf_unc'],'B2_confidence':CONF,'B3_numerical':NUM,'B4_scene':SCENE,'B5_confidence_numerical':CONF+NUM,'B6_confidence_scene':CONF+SCENE,'B7_all':CONF+SCENE+NUM}
TARGETS=['any_count_error','large_count_error','any_detection_error']
def sha(b):return hashlib.sha256(b).hexdigest()
def req(b,m):
    if not b:raise RuntimeError(m)
def js(p,d):p.write_text(json.dumps(d,indent=2,sort_keys=True,default=str))
def read(z,n):return pd.read_csv(io.BytesIO(z.read(n)),dtype={'group':str})
def locate():
    if CFG['input_zip']:return Path(CFG['input_zip'])
    for p in Path.cwd().glob('PresenceIQ_V13_3C*zip'):
        if sha(p.read_bytes())==EXPECTED:return p
    if 'google.colab' in sys.modules:
        from google.colab import files
        for n,b in files.upload().items():
            if sha(b)==EXPECTED:return Path(n)
    raise RuntimeError('Upload the COMPLETE 15.30 MiB V13.3C archive, not the development-only ZIP.')
def audit(p):
    req(sha(p.read_bytes())==EXPECTED,'Incorrect input SHA256');z=zipfile.ZipFile(p);m=json.loads(z.read('manifest.json'))
    req(m['status']=='COMPLETE' and z.testzip() is None,'Incomplete/corrupt ZIP')
    req(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(m['file_hashes'])|{'manifest.json'},'Unexpected ZIP members')
    for n,h in m['file_hashes'].items():req(sha(z.read(n))==h,'Hash mismatch '+n)
    f=json.loads(z.read('development_freeze.json'))
    for k,n in [('development_predictions_sha256','predictions.csv'),('development_operating_metrics_sha256','operating_metrics.csv')]:req(f[k]==sha(z.read('val/'+n)),'Freeze mismatch')
    print('[AUDIT PASS]',len(m['file_hashes']),'hashes; frozen development verified',flush=True);return z

def features(z,split,thresholds):
    p=read(z,split+'/predictions.csv');mem=read(z,split+'/prediction_membership.csv');b=read(z,'benchmark_manifest.csv').query('split==@split');n=641 if split=='val' else 607
    req(len(b)==n and b.image.is_unique and len(mem)==2*n and not mem.duplicated(['image','precision']).any(),'Membership failure')
    for mode in ['FP32','FP16']:
        a=mem[mem.precision==mode].set_index('image');c=p[p.precision==mode].groupby('image').size().reindex(a.index,fill_value=0);req(set(a.index)==set(b.image) and (a.detections==c).all(),'Prediction mismatch')
    fm=read(z,split+'/frame_metrics.csv').query("precision=='FP16' and policy=='deduplicated' and threshold==0.25")
    pair=read(z,split+'/paired_metrics.csv').query('threshold==0.25');rows=[];sweep=[]
    groups={k:g for k,g in p.groupby(['image','precision'])}
    for r in b.itertuples():
        a=groups.get((r.image,'FP16'),p.iloc[:0]);a=a[a.confidence>=.25];s=a.confidence.to_numpy();xy=a[['x1','y1','x2','y2']].to_numpy();w=xy[:,2]-xy[:,0];h=xy[:,3]-xy[:,1];area=w*h
        req(np.isfinite(xy).all() and (w>0).all() and (h>0).all(),'Invalid operating geometry')
        def avg(x):return float(np.mean(x)) if len(x) else 0.
        def q(x,t):return float(np.quantile(x,t)) if len(x) else 0.
        if len(a)>1:
            inter=np.prod(np.maximum(np.minimum(xy[:,None,2:],xy[None,:,2:])-np.maximum(xy[:,None,:2],xy[None,:,:2]),0),axis=2);iou=inter/np.maximum(area[:,None]+area[None,:]-inter,1e-12);np.fill_diagonal(iou,0);overlap=iou.max(axis=1)
        else:overlap=np.zeros(len(a))
        rows.append([r.image,r.group,split,r.person_unique,r.train_hash_collision_candidate,1-avg(s),float(s.std()) if len(s) else 0,q(s,0),q(s,.1),q(s,.5),q(s,.9),q(s,1),avg(s<.5),avg(s<.35),len(a),avg(area),q(area,.5),float(area.std()) if len(area) else 0,avg(h),avg((xy[:,1]+xy[:,3])/2),avg(overlap),avg(overlap>.3),avg(area<.0025)])
        for mode in ['FP32','FP16']:
            scores=groups.get((r.image,mode),p.iloc[:0]).confidence.to_numpy()
            for t in thresholds[mode]:sweep.append([r.image,r.group,mode,t,int((scores>=t).sum()),r.person_unique])
    x=pd.DataFrame(rows,columns=['image','group','split','gt','hash_candidate']+CONF+SCENE).merge(pair[['image']+NUM],on='image',validate='one_to_one').merge(fm[['image','pred','tp','fp','fn','count_error']],on='image',validate='one_to_one')
    req(len(x)==n and (x.pred_count==x.pred).all() and (x.pred-x['gt']==x.count_error).all() and (x.tp+x.fn==x['gt']).all(),'Ground truth/count mismatch')
    req(np.isfinite(x[CONF+SCENE+NUM].to_numpy()).all(),'Nonfinite features')
    x['any_count_error']=(x.count_error!=0).astype(int);x['large_count_error']=(x.count_error.abs()>=3).astype(int);x['any_detection_error']=((x.fp+x.fn)>0).astype(int)
    return x,pd.DataFrame(sweep,columns=['image','group','precision','threshold','pred','gt'])
def countmet(y,p):
    d=np.asarray(p)-np.asarray(y);return dict(mae=np.mean(abs(d)),rmse=np.sqrt(np.mean(d*d)),bias=np.mean(d),exact=np.mean(d==0),within_one=np.mean(abs(d)<=1))
def grouped(a):
    yield 'all',a
    yield from a.groupby('group')
def sweep_summary(a):
    return pd.DataFrame([dict(precision=m,threshold=t,group=g,n=len(x),**countmet(x['gt'],x.pred)) for (m,t),b in a.groupby(['precision','threshold']) for g,x in grouped(b)])
def best(s,m,g):return float(s[(s.precision==m)&(s.group==g)].sort_values(['mae','threshold']).iloc[0].threshold)
def fit(dev,test=None):
    out=[];counts=[];models={};folds=[(g,dev[dev.group!=g],dev[dev.group==g]) for g in sorted(dev.group.unique())] if test is None else [('all_dev',dev,test)]
    for fold,tr,te in folds:
        for target in TARGETS:
            y=tr[target]
            for name,cols in SETS.items():
                model=(make_pipeline(StandardScaler(),LogisticRegression(C=CFG['C'],max_iter=2000,random_state=CFG['seed'])) if y.nunique()>1 else DummyClassifier(strategy='prior')).fit(tr[cols],y);models[(fold,target,name)]=model
                pr=model.predict_proba(te[cols])[:,list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(te));score=te.conf_unc if name=='B1_mean_confidence' else pr
                out.append(pd.DataFrame(dict(image=te.image,group=te.group,fold=fold,target=target,model=name,y=te[target],prob=pr,score=score,ae=te.count_error.abs())))
            out.append(pd.DataFrame(dict(image=te.image,group=te.group,fold=fold,target=target,model='B0_prevalence',y=te[target],prob=y.mean(),score=0.,ae=te.count_error.abs())))
        candidates={'C0_raw':te.pred_count,'C0b_bias':np.maximum(0,np.rint(te.pred_count-tr.count_error.mean()))}
        for name,cols in {'C1_confidence':CONF,'C2_scene':SCENE,'C3_confidence_scene':CONF+SCENE,'C4_all':CONF+SCENE+NUM}.items():
            model=make_pipeline(StandardScaler(),Ridge(alpha=CFG['ridge_alpha'])).fit(tr[cols],tr.count_error);models[(fold,'count',name)]=model;candidates[name]=np.maximum(0,np.rint(te.pred_count-model.predict(te[cols])))
        for name,v in candidates.items():counts.append(pd.DataFrame(dict(image=te.image,group=te.group,fold=fold,model=name,gt=te['gt'],pred=v)))
    return pd.concat(out,ignore_index=True),pd.concat(counts,ignore_index=True),models

def auc(y,s):return roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan
def summarize(p,c):
    met=[];bins=[];risk=[];cm=[]
    for (target,model),a in p.groupby(['target','model']):
        for group,b in grouped(a):
            y=b.y.to_numpy();pr=np.clip(b.prob.to_numpy(),1e-7,1-1e-7);score=b.score.to_numpy();n=len(b);ece=0;ib=np.minimum((pr*10).astype(int),9)
            for i in range(10):
                k=ib==i
                if k.any():
                    x=pr[k].mean();v=y[k].mean();ece+=k.mean()*abs(x-v);bins.append(dict(target=target,model=model,group=group,bin=i,n=k.sum(),mean_prob=x,observed=v))
            met.append(dict(target=target,model=model,group=group,n=n,prevalence=y.mean(),auroc=auc(y,score),auprc=average_precision_score(y,score) if y.sum() else np.nan,brier=brier_score_loss(y,pr),nll=log_loss(y,pr,labels=[0,1]),ece=ece))
            t=b.groupby('score',sort=True).agg(n=('y','size'),events=('y','sum'),ae=('ae','sum'));before=t.n.cumsum()-t.n
            for cov in CFG['coverages']:
                k=max(1,int(np.ceil(cov*n)));take=np.clip((k-before)/t.n,0,1);risk.append(dict(target=target,model=model,group=group,coverage=k/n,review_fraction=1-k/n,error_risk=(take*t.events).sum()/k,count_mae=(take*t.ae).sum()/k))
    for model,a in c.groupby('model'):
        for g,b in grouped(a):cm.append(dict(model=model,group=g,n=len(b),**countmet(b['gt'],b.pred)))
    return [pd.DataFrame(x) for x in [met,bins,risk,cm]]
def bootstrap(p):
    rng=np.random.default_rng(CFG['seed']);rows=[]
    for target in TARGETS:
        a=p[p.target==target];x=a.pivot(index=['group','image'],columns='model',values='score').sort_index();y=a[a.model=='B1_mean_confidence'].set_index(['group','image']).loc[x.index,'y'].to_numpy();groups=[np.flatnonzero(x.index.get_level_values(0)==g) for g in x.index.get_level_values(0).unique()]
        for m,b in [('B5_confidence_numerical','B2_confidence'),('B7_all','B6_confidence_scene'),('B6_confidence_scene','B2_confidence')]:
            v=x[m].to_numpy();w=x[b].to_numpy();d=[]
            for _ in range(CFG['bootstrap_reps']):
                ix=[]
                for g in groups:
                    L=min(CFG['block_length'],len(g));starts=rng.integers(0,len(g)-L+1,int(np.ceil(len(g)/L)));ix.extend(np.concatenate([g[s:s+L] for s in starts])[:len(g)])
                if len(np.unique(y[ix]))==2:d.append(auc(y[ix],v[ix])-auc(y[ix],w[ix]))
            rows.append(dict(target=target,comparison=m+' minus '+b,delta=auc(y,v)-auc(y,w),lower=np.quantile(d,.025) if d else np.nan,upper=np.quantile(d,.975) if d else np.nan,reps=len(d),scope='conditional on observed videos; exploratory'))
    return pd.DataFrame(rows)
def export(out,status):
    files=[p for p in out.iterdir() if p.is_file() and p.name!='manifest.json' and (status=='COMPLETE' or not (p.name.startswith(('test_','secondary_')) or p.name=='summary.json'))];js(out/'manifest.json',dict(status=status,schema='V13.3C2-v1',input_sha256=EXPECTED,file_hashes={p.name:sha(p.read_bytes()) for p in files}));zp=out.parent/('PresenceIQ_V13_3C2_'+status+'.zip');tmp=zp.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/'manifest.json']:z.write(p,p.name)
    os.replace(tmp,zp);print('[CHECKPOINT]',status,round(zp.stat().st_size/2**20,2),'MiB',flush=True);return zp

def main():
    print('PRESENCEIQ V13.3C2 | CPU OFFLINE | NO INFERENCE | EXPLORATORY',flush=True);colab='google.colab' in sys.modules
    if colab and CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    z=audit(locate());out=Path(CFG['output_dir']);out.mkdir(parents=True,exist_ok=True)
    sig=sha(json.dumps(dict(config=CFG,source=EXPECTED,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,version='v1'),sort_keys=True).encode());sp=out/'signature.json'
    if sp.exists():req(json.loads(sp.read_text())['signature']==sig,'Configuration changed: choose new output_dir')
    else:js(sp,{'signature':sig})
    def get(split,thresholds):
        f=out/(split+'_features.csv');s=out/(split+'_threshold_records.csv');h=out/(split+'_cache_hashes.json')
        if all(p.exists() for p in [f,s,h]) and json.loads(h.read_text())=={p.name:sha(p.read_bytes()) for p in [f,s]}:
            print('[RESUME]',split,'feature cache');return pd.read_csv(f,dtype={'group':str}),pd.read_csv(s,dtype={'group':str})
        x,y=features(z,split,thresholds);x.to_csv(f,index=False);y.to_csv(s,index=False);js(h,{p.name:sha(p.read_bytes()) for p in [f,s]});print('[FEATURES]',split,len(x),flush=True);return x,y
    def save(prefix,p,c,m):
        p.to_csv(out/(prefix+'_reliability_predictions.csv'),index=False);c.to_csv(out/(prefix+'_count_predictions.csv'),index=False);tables=summarize(p,c)
        for n,t in zip(['metrics','calibration_bins','risk_coverage','count_metrics'],tables):t.to_csv(out/(prefix+'_'+n+'.csv'),index=False)
        bootstrap(p).to_csv(out/(prefix+'_block_bootstrap.csv'),index=False)
        with (out/(prefix+'_models.pkl')).open('wb') as f:pickle.dump(dict(models=m,features=SETS,config=CFG,sklearn=sklearn.__version__),f)
        print('[RESULT]',prefix,'\n',tables[0].query("group=='all' and target=='any_count_error'")[['model','auroc','auprc','brier']].to_string(index=False),flush=True);print(tables[3].query("group=='all'").to_string(index=False),flush=True)
    dev,ds=get('val',{m:CFG['thresholds'] for m in ['FP32','FP16']});req(set(dev.group)=={'001','012'},'Dev group mismatch');sw=sweep_summary(ds);sw.to_csv(out/'development_threshold_sweep.csv',index=False);selected={m:best(sw,m,'all') for m in ['FP32','FP16']};tr=[]
    for m in selected:
        for g in sorted(dev.group.unique()):
            t=best(sw,m,g)
            for h in sorted(dev.group.unique()):
                r=sw[(sw.precision==m)&(sw.group==h)&np.isclose(sw.threshold,t)].iloc[0];tr.append(dict(precision=m,selected_group=g,evaluated_group=h,threshold=t,mae=r.mae,bias=r.bias))
    pd.DataFrame(tr).to_csv(out/'development_threshold_transfer.csv',index=False);print('[THRESHOLDS]',selected,flush=True)
    js(out/'cost_proxy.json',dict(primary='FP16',single_stream_passes_per_image=1,dual_stream_passes_per_image=2,previous_FP16_median_ms=12.507025,previous_FP32_median_ms=31.326262,warning='Historical timing only; sum is not measured dual-stream latency. No cost or speed measured in this stage.'))
    p,c,m=fit(dev);save('development_oof',p,c,m);freeze=dict(selected=selected,features=SETS,targets=TARGETS,config=CFG,development_groups=['001','012'],secondary_groups=['006','013','017'],note='Previously examined test set: exploratory only; no independent confirmation. No secondary model or threshold selection.',dev_prediction_sha=sha((out/'development_oof_reliability_predictions.csv').read_bytes()));js(out/'protocol_freeze.json',freeze);print('[FREEZE]',sha((out/'protocol_freeze.json').read_bytes()),flush=True);zp=export(out,'DEVELOPMENT_COMPLETE')
    if CFG['run_secondary']:
        test,ts=get('test',{m:sorted(set([.25,t])) for m,t in selected.items()});req(set(test.group)=={'006','013','017'},'Test group mismatch');sweep_summary(ts).to_csv(out/'secondary_frozen_thresholds.csv',index=False);p,c,m=fit(dev,test);save('secondary_exploratory',p,c,m)
        keep=set(test.loc[~test.hash_candidate.astype(bool),'image']);t=summarize(p[p.image.isin(keep)],c[c.image.isin(keep)]);t[0].to_csv(out/'secondary_exclude_hash_metrics.csv',index=False);t[3].to_csv(out/'secondary_exclude_hash_counts.csv',index=False)
        js(out/'summary.json',dict(status='COMPLETE',dev_images=len(dev),secondary_images=len(test),selected=selected,limitations=['Two development groups; each OOF model trained on one video.','Secondary benchmark already inspected; exploratory.','Conditional block intervals not population confidence intervals.','Image-level reliability only; no MOT ground truth.','No new GPU timing; dual precision has additional cost.','Count corrections do not correct boxes.']));zp=export(out,'COMPLETE')
    if colab and CFG['download']:
        from google.colab import files
        files.download(str(zp))
    return zp
if __name__=='__main__':main()
