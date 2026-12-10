# PresenceIQ FINAL-E6 | CPU-only evidence consolidation. No inference or training.
CFG=dict(input_dir='/content', drive_root='/content/drive/MyDrive/PresenceIQ',
         mount_drive=True, auto_download=True, output_dir='/content/PresenceIQ_FINAL_E6',
         # True at your request. Set False if offline/cloud processing is not authorized.
         accept_authorized_offline_processing=True,
         input_bundle=None, extra_input_dirs=[])
from pathlib import Path
import hashlib,json,zipfile,io,os,math,itertools,contextlib
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PINS={'PresenceIQ_V13_3C_TEST_COMPLETE (1).zip': '26d2fb5e9404832eb36d38dca912aad8c67d8a0cda3aeaf6dd8e450923a34f8b', 'PresenceIQ_FINAL_E1_COMPLETE.zip': '73fb9904100192c2d0d2e9a81515ae3c547f0af28f2c868a3a1569eba6722de4', 'PresenceIQ_FINAL_E2_AUDIT.zip': '0a3acf2d8589590eabf1f92cb0a38c982af729f2372ecd2450da01fff0b66659', 'PresenceIQ_FINAL_E2R_AUDIT.zip': 'f7fe8784b950abdb7e28e3395bdf732461bb609c00a52a58cd57a8cc1f5e6ad0', 'PresenceIQ_FINAL_E3A_COMPLETE.zip': '6e27b2f37ed5c25e9ac2ff98b1d2f9c8d613e0f6c1184b826d7bdcf0f7afd339', 'PresenceIQ_FINAL_E3B_RAW_COMPLETE.zip': '60e330e9582c319a7b116abf546a81747de038ab2afae8b6981e399a190f8a80', 'PresenceIQ_FINAL_E3B_REVIEW.zip': '7036ba23eb1ca5fa9b7fca3599064d98bc76127f1821a6a62ecaa7c351ebb323', 'PresenceIQ_FINAL_E4_REVIEW.zip': '1b624831738d6927392954b9adb39ee8707af4e5f7f77bf176b3ef45346d7a8d', 'PresenceIQ_FINAL_E5_COMPLETE.zip': '8eb0e5614c6923dbffcc190d376004efdbe061fb948432411fcd75afbf09d2e9'}
XY=['x1','y1','x2','y2']; MODES=['GPU_FP32','GPU_FP16']; THRESHOLDS=[.10,.25]
TRANSFORMS=['identity','mirror_x','mirror_y','rotate180','transpose_normalized','rotate90_normalized','rotate270_normalized','anti_transpose_normalized']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def jb(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def js(z,n):return json.loads(z.read(n))
def table(z,n):return pd.read_csv(io.BytesIO(z.read(n)))
def verify(z):
    m=js(z,'manifest.json');h=m.get('file_hashes',m);names=z.namelist()
    require(len(names)==len(set(names)) and set(names)==set(h)|{'manifest.json'},'Manifest inventory mismatch')
    require(all(sha(z.read(n))==v for n,v in h.items()),'Manifest hash mismatch')
    return m,len(h)
def arr(rows):return np.array([[q[k] for k in XY] for q in rows],float).reshape(-1,4)
def iou(a,b):
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-15)
def pairs(m,t=.5):
    if not m.size:return []
    a,b=linear_sum_assignment(-((m>=t)*(min(m.shape)+1+m)))
    return [(int(i),int(j)) for i,j in zip(a,b) if m[i,j]>=t]
def transform(a,w,h,kind):
    # Fixed diagnostic hypotheses; never used to replace official boxes or select a model.
    if kind=='identity':return a.copy()
    x,y,X,Y=(a/np.array([w,h,w,h])).T
    v={'mirror_x':(1-X,y,1-x,Y),'mirror_y':(x,1-Y,X,1-y),'rotate180':(1-X,1-Y,1-x,1-y),
       'transpose_normalized':(y,x,Y,X),'rotate90_normalized':(1-Y,x,1-y,X),
       'rotate270_normalized':(y,1-X,Y,1-x),'anti_transpose_normalized':(1-Y,1-X,1-y,1-x)}[kind]
    return np.array(v).T*np.array([w,h,w,h])
def countstats(g,p):
    g=np.asarray(g);p=np.asarray(p);d=p-g
    return dict(n=len(g),reference_mean=float(g.mean()),predicted_mean=float(p.mean()),MAE=float(abs(d).mean()),RMSE=float(np.sqrt((d*d).mean())),bias=float(d.mean()),exact_rate=float((d==0).mean()),undercount_rate=float((d<0).mean()),overcount_rate=float((d>0).mean()),zero_when_nonempty=int(((g>0)&(p==0)).sum()),absolute_error_p90=float(np.quantile(abs(d),.9)))
def longest(mask):
    best=cur=0
    for v in mask:cur=cur+1 if v else 0;best=max(best,cur)
    return best
def runs(g,p):
    g=np.asarray(g);p=np.asarray(p);bad=p<g;severe=(g>0)&(p<=.5*g)
    return dict(**countstats(g,p),longest_under_frames=longest(bad),longest_half_or_less_frames=longest(severe),longest_zero_nonempty_frames=longest((g>0)&(p==0)),half_or_less_frames=int(severe.sum()),net_count_shortfall=float((g.sum()-p.sum())/max(1,g.sum())))
def read_raw(z):
    d=js(z,'design.json');sig=js(z,'signature.json');require(sha(jb(d))==sig['design_sha256'],'Design digest mismatch')
    raw={};expected={(r['scene'],r['row']):r for w in d['windows'] for r in w['rows']}
    for n in z.namelist():
        if not n.startswith('raw/'):continue
        v=js(z,n);o=v['payload'];a=o['audit'];k=(a['scene'],a['row']);require(sha(jb(o))==v['sha256'] and o['signature']==sig and k not in raw and expected[k]==a,'Raw record mismatch')
        require(len(o['gt'])==a['raw_objects'] and len(set(q['track_id'] for q in o['gt']))==len(o['gt']),'GT count/ID error')
        require(set(o['boxes'])==set(MODES),'Missing mode')
        for b in [o['gt']]+list(o['boxes'].values()):
            x=arr(b);require(np.isfinite(x).all() and (x[:,2:]>x[:,:2]).all(),'Invalid box')
        raw[k]=o
    require(set(raw)==set(expected) and len(raw)==500,'Incomplete raw population')
    return d,raw

def analyze_scut(z):
    f=table(z,'frame_counts.csv');require(len(f)==1000 and not f.duplicated(['part','id']).any(),'SCUT rows mismatch')
    strict=f.strict_eligible.astype(str).str.lower().eq('true');require(strict.sum()==990,'Strict count mismatch')
    out=[]
    for part,g in f.groupby('part'):
        for subset,a in [('strict',g[strict.loc[g.index]]),('all',g)]:
            for band,lo,hi in [('all',0,np.inf),('0-10',0,10),('11-25',11,25),('26-50',26,50),('51+',51,np.inf)]:
                b=a[a.reference_head_count.between(lo,hi)]
                if b.empty:continue
                for mode in ['fp32','fp16']:
                    out.append(dict(part=part,subset=subset,density=band,precision=mode,**countstats(b.reference_head_count,b[mode+'_count'])))
    return pd.DataFrame(out)

def analyze_raw(d,raw):
    rows=[];sizes=[];spatial=[];temporal=[]
    for (s,i),o in sorted(raw.items()):
        a=o['audit'];w,h=a['width'],a['height'];g=arr(o['gt']);frac=(g[:,2:]-g[:,:2]).prod(1)/(w*h)
        for mode in MODES:
            for t in THRESHOLDS:
                p=arr([q for q in o['boxes'][mode] if q['confidence']>=t]);m=iou(g,p);best=m.max(1) if m.shape[1] else np.zeros(len(g));matched={i for i,j in pairs(m)}
                rows.append(dict(scene=s,row=i,precision=mode,threshold=t,gt=len(g),pred=len(p),TP=len(matched),FP=len(p)-len(matched),FN=len(g)-len(matched),gt_best_iou_sum=float(best.sum()),gt_overlap25=int((best>=.25).sum()),gt_overlap50=int((best>=.5).sum())))
                for label,mask in [('small_area_lt_0.5pct',frac<.005),('medium_0.5_to_2pct',(frac>=.005)&(frac<.02)),('large_ge_2pct',frac>=.02)]:
                    sizes.append(dict(scene=s,precision=mode,threshold=t,size=label,GT=int(mask.sum()),matched=int(sum(mask[j] for j in matched)),any_iou25=int(((best>=.25)&mask).sum()),any_iou50=int(((best>=.5)&mask).sum()),best_iou_sum=float(best[mask].sum())))
                if mode=='GPU_FP32':
                    for kind in TRANSFORMS:
                        mm=iou(transform(g,w,h,kind),p);b=mm.max(1) if mm.shape[1] else np.zeros(len(g));spatial.append(dict(scene=s,threshold=t,hypothesis=kind,GT=len(g),pred=len(p),TP50=len(pairs(mm)),any_overlap25=int((b>=.25).sum()),best_iou_sum=float(b.sum())))
    f=pd.DataFrame(rows);group=[]
    for (s,mode,t),a in f.groupby(['scene','precision','threshold']):
        gt,pred,tp,fp,fn=[int(a[k].sum()) for k in ['gt','pred','TP','FP','FN']]
        group.append(dict(scene=s,precision=mode,threshold=t,GT=gt,pred=pred,TP=tp,FP=fp,FN=fn,precision_score=tp/max(1,pred),recall=tp/max(1,gt),F1=2*tp/max(1,gt+pred),mean_best_iou=a.gt_best_iou_sum.sum()/max(1,gt),**countstats(a["gt"],a["pred"])))
    size=pd.DataFrame(sizes).groupby(['scene','precision','threshold','size'],as_index=False).sum();size['recall']=size.matched/size.GT.replace(0,np.nan);size['mean_best_iou']=size.best_iou_sum/size.GT.replace(0,np.nan)
    sp=pd.DataFrame(spatial).groupby(['scene','threshold','hypothesis'],as_index=False).sum();sp['recall50']=sp.TP50/sp.GT.replace(0,np.nan);sp['mean_best_iou']=sp.best_iou_sum/sp.GT.replace(0,np.nan)
    for w in d['windows']:
        for mode in MODES:
            for t in THRESHOLDS:
                rr=[raw[(r['scene'],r['row'])] for r in w['rows']];g=[len(o['gt']) for o in rr];p=[sum(q['confidence']>=t for q in o['boxes'][mode]) for o in rr]
                temporal.append(dict(window=w['window'],cohort=w['cohort'],scene=w['scene'],precision=mode,threshold=t,**runs(g,p)))
    return dict(indoor_detection=pd.DataFrame(group),indoor_size=size,spatial_hypotheses=sp,raw_temporal=pd.DataFrame(temporal))

def analyze_full(z,d,raw,review):
    # Per-frame tracker counts from private job receipts, without exporting boxes/IDs.
    metrics=[];lookup={w['window']:w for w in d['windows']};rmap=review.set_index(['window','baseline','method','budget','seed']);require(len(rmap)==260 and rmap.index.is_unique,'Review job mismatch')
    for j in d['plan']:
        w=lookup[j['window']];n=w['frame_count'];key=tuple(j[k] for k in ['window','baseline','method','budget','seed']);path=f"jobs/{key[0]}/{key[1]}/{key[2]}_{key[3]:03d}_{key[4]}.zip"
        with zipfile.ZipFile(io.BytesIO(z.read(path))) as a:
            m,_=verify(a);require(m['signature']['job']==j,'Job receipt mismatch');r=js(a,'result.json');f=table(a,'frames.csv');t=table(a,'tracks.csv');trace=table(a,'selection_trace.csv')
            require(list(f.frame)==list(range(1,n+1)) and len(trace)==n,'Incomplete frame/trace records')
            require(not t.duplicated(['frame','track_id']).any() and t.frame.between(1,n).all(),'Invalid track IDs/frame index')
            g=[len(raw[(q['scene'],q['row'])]['gt']) for q in w['rows']];p=t.groupby('frame').size().reindex(range(1,n+1),fill_value=0).tolist();require(p==f.other_count.tolist(),'Track count mismatch')
            require(int(trace.verified.astype(str).str.lower().isin(['true','1']).sum())==j['budget'],'Verification budget mismatch')
            v=runs(g,p);row=rmap.loc[key]
            for k,calc in [('count_MAE',v['MAE']),('count_RMSE',v['RMSE']),('count_bias',v['bias']),('GT_observations',sum(g)),('pred_observations',sum(p))]:require(np.isclose(calc,r[k],atol=1e-9) and np.isclose(calc,row[k],atol=1e-9),'Count metric discrepancy '+k)
            metrics.append(dict(**j,cohort=w['cohort'],scene=w['scene'],**v))
    require(len(metrics)==260,'Incomplete full replay verification')
    return pd.DataFrame(metrics)


def groups(rows):
    for part in ('A','B'):
        full=[r for r in rows if r['part']==part];strict=[r for r in full if r['strict_eligible']]
        yield part,'strict','all',strict;yield part,'raw_sensitivity','all',full
        for name,rr in [('strict',strict),('raw_sensitivity',full)]:
            seen={};dedup=[]
            for r in rr:
                h=r['image_sha256'];ref=r['reference_head_count']
                if h in seen:require(seen[h]==ref,'Duplicate image reference count conflict');continue
                seen[h]=ref;dedup.append(r)
            yield part,name+'_deduplicated','all',dedup
        for lo,hi,label in [(0,10,'0–10'),(11,25,'11–25'),(26,50,'26–50'),(51,float('inf'),'51+')]:
            yield part,'strict',label,[r for r in strict if lo<=r['reference_head_count']<=hi]

def summarize(rows):
    metrics=[];paired=[]
    for part,subset,density,rr in groups(rows):
        n=len(rr)
        if not n:continue
        for p in ('fp32','fp16'):
            e=[r[p+'_count']-r['reference_head_count'] for r in rr]
            metrics.append(dict(part=part,subset=subset,density=density,precision=p,n=n,reference_mean=sum(r['reference_head_count'] for r in rr)/n,predicted_mean=sum(r[p+'_count'] for r in rr)/n,mae=sum(map(abs,e))/n,rmse=math.sqrt(sum(x*x for x in e)/n),signed_bias=sum(e)/n,exact_count_rate=sum(x==0 for x in e)/n,under_count_rate=sum(x<0 for x in e)/n,over_count_rate=sum(x>0 for x in e)/n,degenerate_rejected=sum(r[p+'_degenerate'] for r in rr),cap_hit_images=sum(r[p+'_cap_hit'] for r in rr)))
        d=[r['fp16_count']-r['fp32_count'] for r in rr];delta=[abs(r['fp16_count']-r['reference_head_count'])-abs(r['fp32_count']-r['reference_head_count']) for r in rr]
        paired.append(dict(part=part,subset=subset,density=density,n=n,count_agreement=sum(x==0 for x in d)/n,mean_abs_precision_difference=sum(map(abs,d))/n,signed_precision_difference=sum(d)/n,fp16_minus_fp32_mae=sum(delta)/n,fp16_win=sum(x<0 for x in delta),tie=sum(x==0 for x in delta),fp16_loss=sum(x>0 for x in delta)))
    return metrics,paired



def main(cfg=CFG):
    print('PRESENCEIQ FINAL-E6 | CPU | startup fix R1 | no inference or training',flush=True)
    require(cfg['accept_authorized_offline_processing'], 'Confirm dataset terms permit this private offline evidence analysis, then set accept_authorized_offline_processing=True.')
    if cfg['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    files={};receipts=[];checks=[];tables={}
    def record(name,n,detail):
        checks.append(dict(check=name,records=int(n),status='PASS',scope=detail));print('[PASS]',name,n,flush=True)
    def same(a,b,keys,label):
        a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
        require(set(a.columns)==set(b.columns) and len(a)==len(b),label+' shape')
        for col in b.columns:
            if pd.api.types.is_numeric_dtype(b[col]) and not pd.api.types.is_bool_dtype(b[col]):
                require(np.allclose(pd.to_numeric(a[col]),b[col],atol=1e-8,rtol=1e-7,equal_nan=True),label+': '+col)
            else:require(a[col].astype(str).equals(b[col].astype(str)),label+': '+col)
        record(label,len(b),'Recomputed or cross-checked as specified')
    # Discover exact pinned inputs. Recursion stays inside the configured research
    # root; the /content scan skips the mounted Drive and temporary output folders.
    roots=[Path(cfg['input_dir']),Path(cfg['drive_root'])]+[Path(x) for x in cfg.get('extra_input_dirs',[])]
    paths=[]
    for root in roots:
        if not root.is_dir():continue
        for parent,dirs,names in os.walk(root,followlinks=False):
            dirs[:]=sorted(x for x in dirs if not x.startswith('.') and x not in {'__pycache__','sample_data','drive','_E6_PINNED_INPUTS','PresenceIQ_FINAL_E6'} and not (Path(parent)/x).is_symlink())
            paths.extend(Path(parent)/n for n in sorted(names) if n.lower().endswith('.zip'))
    paths=list(dict.fromkeys(paths))
    bundle_name='PresenceIQ_FINAL_E6_PRIVATE_INPUTS.zip'
    bundle_paths=([Path(cfg['input_bundle'])] if cfg.get('input_bundle') else [p for p in paths if p.name.startswith('PresenceIQ_FINAL_E6_PRIVATE_INPUTS')])
    # An optional private input bundle contains only the nine original result ZIPs.
    # Read exact known member names; no unrestricted extractall or pin bypass.
    for bundle in bundle_paths:
        require(bundle.is_file() and zipfile.is_zipfile(bundle), 'Invalid input bundle: '+str(bundle))
        cache=out.parent/'_E6_PINNED_INPUTS';cache.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(bundle) as z:
            require(len(z.namelist())==len(PINS) and set(z.namelist())==set(PINS),'Input bundle inventory mismatch')
            for name,pin in PINS.items():
                target=cache/name
                if not target.is_file() or digest(target)!=pin:
                    payload=z.read(name)
                    require(sha(payload)==pin,'Input bundle member mismatch: '+name)
                    tmp=target.with_suffix('.tmp');tmp.write_bytes(payload);os.replace(tmp,target)
                paths.insert(0,target)
        print('[BUNDLE PASS]',bundle.name,len(PINS),'exact archives',flush=True)
    missing=[];digests={}
    for n,pin in PINS.items():
        stem=n.removesuffix('.zip').removesuffix(' (1)')
        candidates=[p for p in paths if p.name.lower().startswith(stem.lower())]
        path=None
        for p in candidates:
            if p not in digests:digests[p]=digest(p)
            if digests[p]==pin:path=p;break
        if path is None:
            missing.append(n+' (found '+str(len(candidates))+' name candidate(s), no exact SHA-256)')
        else:
            files[n]=path;print('[INPUT PIN PASS]',n,'->',path,flush=True)
    require(not missing,'Missing or mismatched exact archives:\n  '+ '\n  '.join(missing)+'\nUpload the original ZIPs or '+bundle_name+' to '+cfg['input_dir']+'. No substitutions.')
    print('[PREFLIGHT PASS]',len(files),'of',len(PINS),'exact archives',flush=True)
    with contextlib.ExitStack() as stack:
        Z={n:stack.enter_context(zipfile.ZipFile(p)) for n,p in files.items()}
        for n,z in Z.items():
            require(z.testzip() is None,'CRC '+n);m,num=verify(z)
            receipts.append(dict(archive=n,sha256=PINS[n],manifest_members=num,bytes=files[n].stat().st_size))
            record('Archive: '+n,num,'CRC, exact SHA-256 and all member hashes')
        internal,e1,e2,e2r,a,rawz,b,e4,e5=Z.values()
        # Internal operating-point metrics, not AP reconstruction.
        op=table(internal,'test/operating_metrics.csv').query("subset=='all' and policy=='deduplicated' and threshold==0.25").copy()
        ap=table(internal,'test/ap_metrics.csv').query("subset=='all' and policy=='deduplicated'")
        f=table(internal,'test/frame_metrics.csv').query("policy=='deduplicated' and threshold==0.25")
        for _,v in op.iterrows():
            q=f[f.precision==v.precision];t,p,n=q[['tp','fp','fn']].sum();err=q['count_error'];require(len(q)==607 and (t,p,n)==(v.tp,v.fp,v.fn),'internal population')
            require(np.allclose([t/(t+p),t/(t+n),2*t/(2*t+p+n),abs(err).mean(),np.sqrt((err**2).mean()),err.mean()],v[['precision_score','recall','f1','count_mae','count_rmse','bias']].astype(float)),'internal operating metrics')
        record('Internal operating points',len(op),'607 images per precision; counts and operating metrics recomputed; AP copied from archived evaluator')
        tables['01_internal_detection']=op.merge(ap[['precision','AP50','AP50_95','method']],on='precision')
        # E1: verify pinned Git blobs, group means, paired effects and factorial effects.
        metrics=['mean_absolute_count_disagreement','total_unmatched','id_partition_disagreements','global_id_agreement']
        git_pins={'V13_6A/video_baseline_primary_means.csv': 'a5ed427d1ff9cba71a9e6d5ee4256c66f4d53779', 'V13_6A/macro_means.csv': 'edf32408856b19824fbc2fa4b21d062b39d3dd57', 'V13_5C2/selected_job_metrics.csv': '3ea9f2f476e067b53a464439166d5a3097c864bf', 'V13_5C3/selected_job_metrics.csv': 'e4dc6b2b05dad0428b9a4971eb2b01631ce706c0', 'V13_5C4/macro_means.csv': '0f03906871597ab2d42c92e4107d14cbcd6607f6', 'V13_5C5/macro_means.csv': '519f710c997da0b2071db3edaffd61a848d9a0bf', 'V13_6B1/raw_summary.csv': '24221ad34b995a2739c09ff0536572ae2faf8936', 'V13_6B1/tracker_primary_summary.csv': '0464437fe0923140a3ef36326da871f00c38752a'}
        for n,pin in git_pins.items():
            payload=e1.read("inputs/"+n);require(hashlib.sha1(f"blob {len(payload)}\0".encode()+payload).hexdigest()==pin,"E1 Git blob mismatch: "+n)
        record("E1 pinned Git input blobs",len(git_pins),"Git object hashes checked against frozen source pins")
        g=table(e1,'inputs/V13_6A/video_baseline_primary_means.csv');g['group']=g.group.astype(str).str.zfill(3)
        g=g.groupby(['group','method'],as_index=False)[metrics].mean();old=table(e1,'01_video_group_means.csv');old['group']=old.group.astype(str).str.zfill(3);same(g,old,['group','method'],'E1 group means')
        stats=[];paired=[];loo=[]
        for metric in metrics:
            wide=g.pivot(index='group',columns='method',values=metric)
            for method in wide.columns:
                x=wide[method].to_numpy();q=np.quantile(x,[.25,.5,.75]);stats.append(dict(metric=metric,method=method,n_groups=4,mean=x.mean(),sd=x.std(ddof=1),median=q[1],q25=q[0],q75=q[2],minimum=x.min(),maximum=x.max()))
                if method in ('FP32','FP16'):continue
                for comparator in ['FP16','CONFIDENCE','PERIODIC','INIT_PERIODIC','INIT_RANDOM']:
                    if method==comparator:continue
                    d=(x-wide[comparator].to_numpy())*(1 if metric=='global_id_agreement' else -1);tol=1e-8
                    paired.append(dict(metric=metric,method=method,comparator=comparator,n_groups=4,mean_improvement=d.mean(),median_improvement=np.median(d),wins=int((d>tol).sum()),ties=int((abs(d)<=tol).sum()),losses=int((d< -tol).sum())))
                    for i,k in enumerate(wide.index):loo.append(dict(metric=metric,method=method,comparator=comparator,excluded_group=k,remaining_groups=3,mean_improvement=np.delete(d,i).mean()))
        same(pd.DataFrame(stats),table(e1,'02_descriptive_statistics.csv'),['metric','method'],'E1 descriptive statistics');keys=['metric','method','comparator'];same(pd.DataFrame(paired),table(e1,'03_paired_comparisons.csv'),keys,'E1 paired contrasts')
        old=table(e1,'04_leave_one_video_out.csv');old.excluded_group=old.excluded_group.astype(str).str.zfill(3);same(pd.DataFrame(loo),old,keys+['excluded_group'],'E1 leave-one-group-out')
        fact=table(e1,'inputs/V13_5C2/selected_job_metrics.csv');fact.bits=fact.bits.astype(str).str.zfill(3);factm=fact.groupby('bits',as_index=False)[metrics].mean();old=table(e1,'05_factorial_condition_means.csv');old.bits=old.bits.astype(str).str.zfill(3);same(factm,old,['bits'],'E1 factorial means')
        eff=[]
        for baseline,q in fact.groupby('baseline'):
            for metric in metrics:
                for order in [1,2,3]:
                    for axes in itertools.combinations(range(3),order):
                        signs=np.array([np.prod([1 if v[i]=='1' else -1 for i in axes]) for v in q.bits]);eff.append(dict(baseline=baseline,metric=metric,term='*'.join('CGM'[i] for i in axes),signed_factorial_effect=np.sum(signs*q[metric].to_numpy())/4))
        same(pd.DataFrame(eff),table(e1,'06_factorial_effects.csv'),['baseline','metric','term'],'E1 factorial effects')
        tables['02_internal_numerical']=pd.DataFrame(stats);tables['03_factorial_means']=factm;tables['04_group_sensitivity']=pd.DataFrame(paired)
        # E2R provenance and population.
        s=js(e2r,'audit_summary.json');require(s['prior_e2_sha256']==PINS[receipts[2]['archive']],'E2 predecessor')
        inv=[]
        for name,q in s['results'].items():
            if name in ('A','B'):inv.append(dict(dataset='SCUT-'+name,available=q['images'],selected=q['strict_count'],raw_test=q['test_count'],unit='images',reference='visible heads'))
            else:inv.append(dict(dataset='IndoorCrowd '+name,available=q['rows'],selected=q['clean_rows'],raw_test=q['rows'],unit='frames',reference='person boxes; clean pool, not final subset'))
        tables['05_dataset_audit']=pd.DataFrame(inv);record('E2R predecessor and population',6,'Audit summary preserved; original dataset bytes not available')
        # SCUT: audit-plan projection, all count metrics and paired results.
        plan=js(a,'frozen_plan.json');original=js(e2r,'scut_test_plan.json');cols=list(plan[0]);projected=[{k:(part if k=='part' else r[k]) for k in cols} for part in ['A','B'] for r in original[part]['raw_count_sensitivity']]
        require(plan==projected,'SCUT audit plan mismatch');f=table(a,'frame_counts.csv');p=pd.DataFrame(plan);k=['part','id','image_sha256','xml_sha256','reference_head_count','strict_eligible'];require(f[k].equals(p[k]),'SCUT per-image plan')
        require(js(a,'protocol.json')['audit_archive_sha256']==PINS[receipts[3]['archive']],'SCUT predecessor');m,pa=summarize(f.to_dict('records'));same(pd.DataFrame(m),table(a,'count_metrics.csv'),['part','subset','density','precision'],'SCUT count metrics');same(pd.DataFrame(pa),table(a,'paired_precision.csv'),['part','subset','density'],'SCUT precision pairs');tables['06_scut_count']=pd.DataFrame(m);tables['07_scut_precision']=pd.DataFrame(pa)
        # IndoorCrowd: verify raw hashes, audited selection and detector outputs.
        d,raw=read_raw(rawz);cand=js(e2r,'indoor_candidate_plan.json');expected=[(cohort,w['rows']) for cohort in cand for w in cand[cohort]];require(all(any(w['cohort']==c and w['rows']==r for c,r in expected) for w in d['windows']) and len(d['windows'])==len(expected)==10,'Indoor candidate plan')
        require(d['audit_archive_sha256']==PINS[receipts[3]['archive']] and js(b,'protocol.json')['raw_sha256']==PINS[receipts[5]['archive']],'Indoor predecessor')
        record('Indoor raw receipts',len(raw),'Payload digests, geometry, audited rows and 10 planned windows; no image re-inference')
        gtc=pd.DataFrame([dict(window=w['window'],cohort=w['cohort'],scene=w['scene'],frame=i,reference_count=len(raw[(r['scene'],r['row'])]['gt'])) for w in d['windows'] for i,r in enumerate(w['rows'],1)])
        same(gtc,table(b,'ground_truth_counts.csv'),['window','frame'],'Indoor reference counts')
        jobs=table(b,'summary.csv');key=['window','baseline','method','budget','seed'];require(jobs[key].sort_values(key).reset_index(drop=True).equals(pd.DataFrame(d['plan'])[key].sort_values(key).reset_index(drop=True)),'E3B plan');require((jobs.verified_frames==jobs.budget).all(),'E3B budget receipts')
        require((jobs.TP+jobs.FN==jobs.GT_observations).all() and (jobs.TP+jobs.FP==jobs.pred_observations).all(),'E3B counts');require(np.allclose(jobs.MOTA,1-(jobs.FP+jobs.FN+jobs.IDSW)/jobs.GT_observations) and np.allclose(jobs.count_bias,(jobs.pred_observations-jobs.GT_observations)/jobs.frame_count),'E3B formulas')
        require((jobs.GT_observations==jobs.window.map(gtc.groupby('window').reference_count.sum())).all(),'E3B GT totals');record('Indoor replay summary',len(jobs),'Plan, reported quotas, TP/FP/FN accounting, MOTA and bias; no individual predicted trajectories')
        wm=table(b,'window_means.csv');wk=list(wm.columns[:7]);wmcalc=jobs.groupby(wk,as_index=False)[list(wm.columns[7:])].mean();same(wmcalc,wm,wk,'Indoor window means')
        mm=table(b,'macro_means.csv');mk=list(mm.columns[:4]);mmcalc=wmcalc.groupby(mk,as_index=False)[list(mm.columns[4:-1])].mean();mmcalc['n_windows']=wmcalc.groupby(mk).size().to_numpy();same(mmcalc,mm,mk,'Indoor cohort means')
        tables['08_indoor_tracking']=mmcalc.groupby(['cohort','method'],as_index=False)[list(mm.columns[4:-1])].mean()
        # E4 numerical independent reconstruction from raw boxes; E4 private replay counts summary cross-check only.
        recalculated=analyze_raw(d,raw);recalculated['scut_failure']=analyze_scut(a)
        for name,cols in {'indoor_detection':['scene','precision','threshold'],'indoor_size':['scene','precision','threshold','size'],'spatial_hypotheses':['scene','threshold','hypothesis'],'raw_temporal':['window','precision','threshold'],'scut_failure':['part','subset','density','precision']}.items():same(recalculated[name],table(e4,name+'.csv'),cols,'E4 '+name)
        tt=table(e4,'tracker_temporal.csv');q=tt.merge(jobs,on=key,suffixes=('','_job'),validate='one_to_one');require(len(q)==260 and np.allclose(q.MAE,q.count_MAE) and np.allclose(q.RMSE,q.count_RMSE) and np.allclose(q.bias,q.count_bias) and np.allclose(q.reference_mean*q.n,q.GT_observations) and np.allclose(q.predicted_mean*q.n,q.pred_observations),'E4 tracker summaries');record('E4 tracker summary consistency',len(q),'Full private receipt archive absent; temporal runs are reported not independently reconstructed')
        size=recalculated['indoor_size'].groupby(['precision','threshold','size'],as_index=False)[['GT','matched']].sum();size['recall']=size.matched/size.GT;tables['09_indoor_size']=size
        tables['10_indoor_detector']=recalculated['indoor_detection'];tem=tt.groupby(['cohort','method'],as_index=False).agg(jobs=('n','size'),frame_evaluations=('n','sum'),undercount_rate=('undercount_rate','mean'),severe_frames=('half_or_less_frames','sum'),false_empty=('zero_when_nonempty','sum'),MAE=('MAE','mean'));tables['11_temporal_failure']=tem
        visual=js(e4,'completion.json')['visual']
        # E5 independent per-frame timing, quotas and matched blocks.
        f=table(e5,'frame_timings.csv');j=table(e5,'job_metrics.csv');p=pd.DataFrame(js(e5,'job_plan.json'));require(j[p.columns].sort_values('key').reset_index(drop=True).equals(p.sort_values('key').reset_index(drop=True)),'E5 plan');require(len(f)==9600 and len(j)==96 and not f.duplicated(['key','frame']).any() and set(f.key)==set(j.key),'E5 frame population')
        for name,grp in f.groupby('key'):
            row=j.set_index('key').loc[name];require(set(grp.frame)==set(range(1,101)) and grp.fp32_calls.sum()==row.fp32_calls==row.budget and grp.fp16_calls.sum()==row.fp16_calls==(0 if row.method=='FP32' else 100) and grp.verified.sum()==row.budget,'E5 calls '+name)
            require(np.allclose([grp.total_ms.mean(),*grp.total_ms.quantile([.5,.95,.99]),1000/grp.total_ms.mean()],row[['mean_ms','p50_ms','p95_ms','p99_ms','service_fps']].astype(float)),'E5 latency '+name)
            require(np.allclose(grp.total_ms,grp[['primary_ms','selection_ms','extra_fp32_ms','dispatch_ms','tracker_ms']].sum(axis=1)),'E5 timing components')
            require(np.allclose(grp[['primary_ms','selection_ms','extra_fp32_ms','tracker_ms']].mean(),row[['primary_mean_ms','selection_mean_ms','extra_fp32_mean_ms','tracker_mean_ms']].astype(float)),'E5 component means')
        require(f.fp32_calls.sum()==2640 and f.fp16_calls.sum()==8400,'E5 total calls');record('E5 frame timing records',len(f),'Per-job mean/quantiles/service FPS, components, call accounting; loop FPS and memory are recorded values')
        ref=j[j.method=='FP32'].set_index(['window','baseline','repeat']).mean_ms;refv=j.set_index(['window','baseline','repeat']).index.map(ref);require(np.allclose(j.speedup_vs_fp32,refv/j.mean_ms) and np.allclose(j.latency_reduction_pct,100*(1-j.mean_ms/refv)),'E5 matched ratios')
        blocks=table(e5,'matched_blocks.csv');bk=list(blocks.columns[:4]);cols=list(blocks.columns[4:]);bc=j.groupby(bk,as_index=False)[cols].mean();same(bc,blocks,bk,'E5 matched blocks');macro=table(e5,'macro_metrics.csv');mc=bc.groupby('method',as_index=False)[cols].mean();mc['matched_blocks']=bc.groupby('method').size().to_numpy();same(mc,macro,['method'],'E5 macro timing')
        st=j.groupby(['window','baseline','method','seed'])[['output_sha256','schedule_sha256']].nunique();require(len(st)==32 and (st==1).all().all(),'E5 repeat stability');record('E5 repeat hash consistency',len(st),'Reported hashes, not independent output reconstruction')
        for zz in (b,e5):require(len(table(zz,'development_gates.csv'))==20 and table(zz,'development_gates.csv').passed.all(),'Historical gates');record('Historical gate receipts',20,'Reported native reconstruction pass')
        tables['12_efficiency']=mc
        # Export aggregate tables only. No image paths, track IDs, trajectories or private predictions.
        tables['13_efficiency_blocks']=bc;tables['14_spatial_diagnostics']=recalculated['spatial_hypotheses'];tables['15_leave_one_group_out']=pd.DataFrame(loo)
    pd.DataFrame(receipts).to_csv(out/'archive_receipts.csv',index=False);pd.DataFrame(checks).to_csv(out/'audit_checks.csv',index=False)
    for name,t in tables.items():t.to_csv(out/(name+'.csv'),index=False)
    claims=[('Internal frozen detector operating accuracy','SUPPORTED','607-image internal split; historical training provenance not fully authenticated'),('Numerical sensitivity to FP16','SUPPORTED','Paired FP32/FP16 reference disagreement; FP32 is not truth'),('Geometry/membership mechanism','SUPPORTED_CONDITIONAL','Factorial interventions on development W02; not broad causality'),('PATU superiority','NOT_ESTABLISHED','Conventional controls competitive; four independent groups only'),('Robust external counting/tracking','NOT_SUPPORTED','SCUT head/body mismatch; restricted IndoorCrowd windows; poor observed scores'),('Small-target failure association','SUPPORTED_DESCRIPTIVE','IoU matches depend on size; visual compatibility not established'),('Root cause of zero overlap','UNRESOLVED','Visual audit 0/28, human inspection not performed'),('FP16 memory savings','SUPPORTED_WORKLOAD_ONLY','PyTorch allocator, one T4 session'),('Adaptive runtime acceleration','NOT_SUPPORTED','No average speedup versus FP32 in E5'),('Named attendance, real-time deployment, energy savings','NOT_EVALUATED','Outside final offline anonymous scope')]
    pd.DataFrame(claims,columns=['claim','assessment','limitation']).to_csv(out/'claim_register.csv',index=False)
    # Publication-ready plots, no synthetic data. Vector SVG + 300 DPI PNG.
    def plot(name,title,labels,series,ylabel):
        fig,ax=plt.subplots(figsize=(8.2,4.6));x=np.arange(len(labels));width=.8/len(series)
        for i,(lab,v) in enumerate(series):ax.bar(x+(i-(len(series)-1)/2)*width,v,width,label=lab)
        ax.set_xticks(x,labels,rotation=20,ha='right');ax.set_ylabel(ylabel);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        if len(series)>1:ax.legend(frameon=False)
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300);fig.savefig(out/(name+'.svg'));plt.close(fig)
    t=tables['06_scut_count'].query("subset=='strict' and density=='all'");piv=t.pivot(index='part',columns='precision',values='mae');plot('F1_scut_mae','External SCUT head-count discrepancy',list(piv.index),[(c,piv[c]) for c in piv],'MAE (count/image)')
    t=tables['09_indoor_size'].query("precision=='GPU_FP32' and threshold==0.25").set_index('size').loc[['small_area_lt_0.5pct','medium_0.5_to_2pct','large_ge_2pct']];plot('F2_size_recall','IndoorCrowd: recall by reference box size',['<0.5%','0.5–<2%','≥2%'],[('FP32',100*t.recall)],'Recall at IoU 0.50 (%)')
    t=tables['08_indoor_tracking'].query("cohort=='primary100'").set_index('method');plot('F3_primary_tracking','Restricted primary IndoorCrowd windows',list(t.index),[('HOTA',100*t.HOTA),('IDF1',100*t.IDF1)],'Score (%)')
    t=tables['12_efficiency'].set_index('method').sort_values('mean_ms');plot('F4_latency','T4: synchronized processing latency',list(t.index),[('Mean',t.mean_ms),('Mean job P95',t.p95_ms)],'Latency (ms)');plot('F5_memory','T4: peak PyTorch allocation',list(t.index),[('Allocated',t.peak_allocated_bytes/2**20)],'MiB')
    t=tables['02_internal_numerical'].query("metric=='total_unmatched'").set_index('method');plot('F6_internal_disagreement','Internal four-group frozen replay',list(t.index),[('Mean',t['mean'])],'Unmatched observations vs FP32')
    notes='''# FINAL-E6 evidence consolidation\n\nAll figures and tables derive from pinned archived outputs; no new inference or training. Internal test operating-point metrics reconstructed; AP retained from the original non-COCO evaluator. E1 group contrasts and factorial effects recomputed. SCUT count and paired metrics recalculated; head annotations vs body predictions. Indoor raw detection and fixed orientation diagnostics reconstructed, tracker aggregate accounting checked; no independent HOTA/IDF1 reconstruction from private trajectories. E4 temporal run statistics are reported from the private receipt audit; they cannot be independently reconstructed from the review archive. E5 timing distributions reconstructed from per-frame measurements, loop FPS and allocator measurements retained as recorded. The E5 mean matched ratio differs from ratio of grand means.\n\n## Scope and limitations\n\nFour internal recording groups; W01/W02 are from one recording, W02 model-assisted labels are not verified ground truth. Historical training membership is not fully authenticated. IndoorCrowd is a restricted clean-window offline evaluation, not an official leaderboard: 500 unique frames, primary and diagnostic cohorts overlap, cadence unresolved. SCUT Part B has a duplicate and audit exclusions; no threshold tuning. E4 private visual audit remains pending (0/28); root cause not established. E5 uses one Tesla T4 session, batch 1, excludes decode/I/O/load/warm-up; no energy or end-to-end camera claim. No named identity, attendance decision or deployment readiness.\n\n## Suggested paper framing\n\nPrecision-aware temporal reliability under domain shift: an empirical study of numerical agreement, detection failures and measured computational trade-offs. Negative results are retained. Do not claim PATU superiority or speedup.\n\n## Next\n\nDraft the manuscript and complete the pending private visual and independent AIRC annotation review if feasible. No additional experiment is required to describe these results as a restricted empirical study; submission readiness depends on claims and target venue.\n'''
    (out/'README.md').write_text(notes)
    summary=dict(stage='FINAL-E6',status='COMPLETE_WITH_DISCLOSED_LIMITATIONS',archive_count=len(receipts),manifest_members=sum(x['manifest_members'] for x in receipts),audit_checks=len(checks),tables=len(tables),figures=6,visual=visual,independent_AIRC_temporal_GT='PENDING',full_private_replay_receipts='NOT_IN_INPUTS',new_inference=0,new_training=False)
    (out/'completion.json').write_text(json.dumps(summary,indent=2))
    names=['archive_receipts.csv','audit_checks.csv','claim_register.csv','README.md','completion.json']+[n+'.csv' for n in tables]+[f'F{i}_{s}.{ext}' for i,s in enumerate(['scut_mae','size_recall','primary_tracking','latency','memory','internal_disagreement'],1) for ext in ['png','svg']]
    dest=out.parent/'PresenceIQ_FINAL_E6_COMPLETE.zip';tmp=dest.with_suffix('.tmp');payload={n:(out/n).read_bytes() for n in names}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,bb in payload.items():z.writestr(n,bb)
        z.writestr('manifest.json',jb({n:sha(bb) for n,bb in payload.items()}))
    os.replace(tmp,dest)
    with zipfile.ZipFile(dest) as z:verify(z)
    print('[E6 COMPLETE]',dest,summary,flush=True)
    if cfg['auto_download']:
        try:
            from google.colab import files
            files.download(str(dest))
        except ImportError:
            print('[DOWNLOAD] Local result:',dest,flush=True)
if __name__=='__main__':main()
