# PresenceIQ V13.2E — single-cell controlled temporal intervention study.
import os, sys, io, json, hashlib, zipfile, pickle, time, inspect, subprocess, shutil
from pathlib import Path
from types import SimpleNamespace
import importlib.metadata as im
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from IPython.display import display

# Edit only these settings for a new protocol; use a new output path for changed settings.
CFG = dict(input_zip='/content/PresenceIQ_V13_2_checkpoint.zip',
           r3_zip='/content/PresenceIQ_V13_2C_R3_checkpoint.zip',
           d_zip='/content/PresenceIQ_V13_2D_checkpoint.zip',
           output_zip='/content/PresenceIQ_V13_2E_checkpoint.zip',
           image_hw=(1080,1920), frame_rate=30,
           tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,
                        new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True),
           shortlist=['E01','E02','E03','E07','E09','E11'],
           seed=13205, random_sites=3, targeted_sites=3, spacing=30,
           pulse_length=5, horizon=100, recovery_k=5, min_core_prefix=30,
           types=['full_single','full_multi','confidence_only','coordinate_only','threshold_crossing'],
           sham=True, save_window_boxes=True, install_exact=True, download=True, max_new_runs=None,
           match_iou=.50, coord_tol=1e-4, score_tol=1e-6)
VARS=('GPU_FP32','GPU_FP16')
BOX=['x1','y1','x2','y2']; RAW=BOX+['confidence','class_id']; POST=['source_frame']+RAW+['local_track_id']
EXPECTED={'GPU_FP32':(23256,19353),'GPU_FP16':(23236,19827)}
MIN_IOU=.95; MIN_MEAN_IOU=.999

def sha(b): return hashlib.sha256(b).hexdigest()

def jb(o): return json.dumps(o,indent=2,sort_keys=True,default=str,allow_nan=False).encode()

def csv(d): return d.to_csv(index=False).encode()

def read_csv(b): return pd.read_csv(io.BytesIO(b),float_precision='round_trip')

def require(ok,msg):
    if not ok: raise ValueError(msg)

def ver(p):
    try: return im.version(p)
    except im.PackageNotFoundError: return None

def load_input(path):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None,'ZIP CRC failed')
        names=z.namelist(); require(len(names)==len(set(names)),'Duplicate ZIP member')
        manifests=[n for n in names if n.endswith('/manifest.json')]
        require(len(manifests)==1,'Expected exactly one V13.2 manifest')
        manifest=json.loads(z.read(manifests[0])); root=manifests[0].rsplit('/',1)[0]
        protocol=manifest['protocol']; require(protocol['version']=='V13.2-prepost-v1','Unexpected input protocol')
        expected_timeline=list(range(*protocol['process'],protocol['stride']))
        # process is half-open; expected 832 rows
        data={}; hashes={}
        for v in VARS:
            folder=f'{root}/{v}/'; done=json.loads(z.read(folder+'done.json'))
            require(done['run_id']==manifest['run_id'] and done['variant']==v,'Run ID mismatch')
            require(done['half']==(v=='GPU_FP16'),'Precision metadata mismatch')
            frames,pre,post=[None]*3
            tables=[]
            for n in ('frames.csv.gz','pre_boxes.csv.gz','post_boxes.csv.gz'):
                b=z.read(folder+n); h=sha(b); require(h==done['sha256'][n],f'Hash failed: {v}/{n}')
                hashes[folder+n]=h; tables.append(pd.read_csv(io.BytesIO(b),compression='gzip',float_precision='round_trip'))
            frames,pre,post=tables
            require(frames.source_frame.tolist()==expected_timeline and len(frames)==832,'Frame order or coverage mismatch')
            core=frames.loc[frames.is_core.eq(1),'source_frame'].tolist()
            require(core==[f for f in expected_timeline if protocol['core'][0]<=f<protocol['core'][1]] and len(core)==750,'Core manifest mismatch')
            for label,d,required in [('pre',pre,['source_frame','is_core']+RAW),('post',post,POST+['is_core'])]:
                require(set(required)<=set(d.columns),f'{v} {label}: missing columns')
                require(d.source_frame.is_monotonic_increasing and d.source_frame.isin(expected_timeline).all(),'Detection frame order mismatch')
                require(d.is_core.eq(d.source_frame.isin(core).astype(int)).all(),'Core flags mismatch')
                a=d[RAW].to_numpy(float); require(np.isfinite(a).all() and (a[:,2]>a[:,0]).all() and (a[:,3]>a[:,1]).all(),'Invalid box')
                require(((a[:,4]>=0)&(a[:,4]<=1)).all() and (a[:,5]==0).all(),'Invalid score/class')
                counts=d.groupby('source_frame').size().reindex(expected_timeline,fill_value=0).to_numpy()
                require(np.array_equal(counts,frames[label+'_count'].to_numpy()),f'{v}/{label}: count mismatch')
            require(post.local_track_id.ge(0).all() and not post.duplicated(['source_frame','local_track_id']).any(),'Unexpected baseline track IDs')
            require((int(pre.is_core.sum()),int(post.is_core.sum()))==EXPECTED[v],'Core totals mismatch')
            data[v]=(frames,pre,post)
        require(data[VARS[0]][0][['source_frame','is_core']].equals(data[VARS[1]][0][['source_frame','is_core']]),'Frame manifests differ')
    return manifest,data,hashes,expected_timeline,core

def iou(a,b):
    if not len(a) or not len(b): return np.zeros((len(a),len(b)))
    inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(2)
    aa=(a[:,2:]-a[:,:2]).prod(1); bb=(b[:,2:]-b[:,:2]).prod(1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)

def groups(d): return {int(f):g for f,g in d.groupby('source_frame',sort=False)}

def audit(ref,cand,timeline,core):
    ga,gb=groups(ref),groups(cand); empty=pd.DataFrame(columns=POST); rows=[]; pairs=[]
    first=None; first_detail=[]; mapping_a={}; mapping_b={}
    for f in timeline:
        x=ga.get(f,empty); y=gb.get(f,empty)
        m=iou(x[BOX].to_numpy(float),y[BOX].to_numpy(float))
        if m.size:
            r,c=linear_sum_assignment(-((m>=MIN_IOU)*(max(m.shape)+1)+m)); k=m[r,c]>=MIN_IOU; r,c=r[k],c[k]
        else: r,c=np.array([],int),np.array([],int)
        ids=list(zip(x.local_track_id.to_numpy()[r],y.local_track_id.to_numpy()[c])); pairs.extend((f,int(a),int(b)) for a,b in ids)
        bad_id=False
        for a,b in ids:
            if (a<0)!=(b<0): bad_id=True
            if a>=0 and b>=0:
                if (a in mapping_a and mapping_a[a]!=b) or (b in mapping_b and mapping_b[b]!=a): bad_id=True
                mapping_a.setdefault(a,b); mapping_b.setdefault(b,a)
        coord=np.abs(x[BOX].to_numpy(float)[r]-y[BOX].to_numpy(float)[c]); score=np.abs(x.confidence.to_numpy(float)[r]-y.confidence.to_numpy(float)[c])
        n=len(r); sm=float(m[r,c].sum()); bad=len(x)!=len(y) or n!=len(x) or n!=len(y) or (n and sm/n<MIN_MEAN_IOU) or bad_id
        rows.append(dict(source_frame=f,is_core=int(f in core),reference_count=len(x),candidate_count=len(y),delta=len(y)-len(x),matched=n,reference_only=len(x)-n,candidate_only=len(y)-n,iou_sum=sm,mean_iou=sm/n if n else None,track_mapping_conflict=bool(bad_id),max_matched_coordinate_delta=float(coord.max()) if coord.size else None,max_matched_score_delta=float(score.max()) if score.size else None,local_divergence=bool(bad)))
        if bad and first is None:
            first=f; first_detail=[x.assign(side='reference'),y.assign(side='candidate')]
    d=pd.DataFrame(rows); ids=pd.DataFrame(pairs,columns=['source_frame','reference_id','candidate_id']); summary=[]
    for scope,t in [('all',d),('core',d[d.is_core.eq(1)])]:
        p=ids[ids.source_frame.isin(t.source_frame)][['reference_id','candidate_id']].drop_duplicates()
        q=p[(p.reference_id>=0)&(p.candidate_id>=0)]
        bij=bool(((p.reference_id>=0)==(p.candidate_id>=0)).all() and not q.reference_id.duplicated().any() and not q.candidate_id.duplicated().any())
        match=int(t.matched.sum()); mi=float(t.iou_sum.sum()/max(1,match)); exact=float(t.delta.eq(0).mean()); ro=int(t.reference_only.sum()); co=int(t.candidate_only.sum())
        passed=bool(exact==1 and ro==co==0 and mi>=MIN_MEAN_IOU and bij)
        failures=t.loc[t.local_divergence,'source_frame']
        summary.append(dict(scope=scope,passed=passed,frames=len(t),reference_detections=int(t.reference_count.sum()),candidate_detections=int(t.candidate_count.sum()),bias=float(t.delta.mean()),mae=float(t.delta.abs().mean()),exact_agreement=exact,matched=match,reference_only=ro,candidate_only=co,mean_iou=mi,track_id_bijection=bij,first_local_divergence=int(failures.iloc[0]) if len(failures) else None))
    return summary,d,ids,pd.concat(first_detail,ignore_index=True) if first_detail else pd.DataFrame(columns=POST+['side'])

def setup(recorded):
    packages={'ultralytics':recorded['ultralytics'],'lap':recorded['lap']}
    needed=[f'{p}=={v}' for p,v in packages.items() if ver(p)!=v]
    if needed:
        require(CFG['install_exact'],'Exact tracker packages missing')
        require(not any(p in sys.modules for p in packages if ver(p)!=packages[p]),'Restart runtime before changing loaded tracker package')
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*needed])
    import torch, cv2, ultralytics, scipy, lap
    from ultralytics.engine.results import Results, Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.track import on_predict_postprocess_end
    require(ultralytics.__version__==recorded['ultralytics'] and ver('lap')==recorded['lap'],'Tracker version mismatch')
    # No model and no video. CPU only. All other package differences explicitly recorded.
    actual=dict(ultralytics=ultralytics.__version__,lap=ver('lap'),numpy=np.__version__,scipy=scipy.__version__,opencv=cv2.__version__,torch=torch.__version__,python=sys.version.split()[0])
    versions=pd.DataFrame([dict(package=k,recorded=recorded.get(k),actual=v,match=recorded.get(k)==v) for k,v in actual.items()])
    return torch,Results,Boxes,BYTETracker,on_predict_postprocess_end,versions

def replay(v,dtype,mode,data,timeline,api,settings,override=None,quiet=False):
    torch,Results,Boxes,BYTETracker,callback,_=api
    kwargs={'args':SimpleNamespace(**settings,device='cpu')}
    if 'frame_rate' in inspect.signature(BYTETracker).parameters: kwargs['frame_rate']=CFG['frame_rate']
    tracker=BYTETracker(**kwargs); h,w=CFG['image_hw']; dummy=np.zeros((h,w,3),np.uint8)
    predictor=SimpleNamespace(args=SimpleNamespace(task='detect',mode='track'),dataset=SimpleNamespace(mode='image',bs=1),trackers=[tracker],vid_path=[None],results=[],save_dir=Path('/content'),_feats=None,device=torch.device('cpu'))
    require(dtype=='float32' and mode=='native','Only verified native float32 replay is allowed')
    src=groups(data[v][1]); rows=[]; start=time.perf_counter()
    # Raw path is a deliberately separate diagnostic: no Results.update clipping.
    for i,f in enumerate(timeline):
        a=(override[f] if override is not None and f in override else src[f][RAW].to_numpy(dtype) if f in src else np.empty((0,6),dtype=dtype))
        if mode=='native':
            predictor.results=[Results(orig_img=dummy,path='001.avi',names={0:'person'},boxes=torch.from_numpy(a.copy()))]
            callback(predictor,persist=True)
            box=predictor.results[0].boxes
            arr=box.data.detach().cpu().numpy() if box is not None else np.empty((0,6))
            if arr.shape[1]==7: rows.extend([f,*map(float,r[:4]),float(r[5]),float(r[6]),int(r[4])] for r in arr)
            elif arr.shape[1]==6: rows.extend([f,*map(float,r),-1] for r in arr)
            else: raise ValueError(f'Unexpected native boxes {arr.shape}')
        if not quiet and ((i+1)%200==0 or i+1==len(timeline)): print(f'  {v} {i+1}/{len(timeline)} | {time.perf_counter()-start:.1f}s',flush=True)
    return pd.DataFrame(rows,columns=POST)


def verify_r3(path,inp_sha,hashes,data,timeline,core):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'R3 ZIP invalid')
        m=json.loads(z.read('manifest.json')); p=json.loads(z.read('protocol.json'))
        require(m['status']=='BASELINE_PASS' and len(m['completed'])==6,'R3 baseline not passed')
        require(sha(jb(p))==m['protocol_key'],'R3 protocol key mismatch')
        for n,h in m['outputs'].items(): require(sha(z.read(n))==h,'R3 hash mismatch: '+n)
        require(p['input_sha256']==inp_sha and p['file_hashes']==hashes,'R3 does not belong to this original ZIP')
        require(p['config']['tracker']==CFG['tracker'] and tuple(p['config']['image_hw'])==tuple(CFG['image_hw']) and p['config']['frame_rate']==CFG['frame_rate'],'Verified R3 configuration changed')
        require(p['min_iou']==MIN_IOU and p['min_mean_iou']==MIN_MEAN_IOU,'Baseline gate changed')
        for v in VARS:
            key=f'D1_saved32_native/{v}'; require(len(m['completed'][key])==2 and all(r['passed'] for r in m['completed'][key]),'R3 native gate failed')
            d=read_csv(z.read(f'runs/{key}/replay.csv'))
            # Direct coordinate, confidence, ID and class equality at stored precision.
            def ordered(t): return t[POST].sort_values(['source_frame','local_track_id']).reset_index(drop=True)
            require(np.array_equal(ordered(d).to_numpy(),ordered(data[v][2]).to_numpy()),f'R3 saved replay differs: {v}')
    print('[R3 VERIFIED]',len(m['outputs']),'file hashes; both stored D1 outputs equal original records')
    return p

def check_replay(d,timeline):
    require(set(POST)<=set(d.columns) and d.source_frame.isin(timeline).all(),'Replay frame/schema invalid')
    require(d.source_frame.is_monotonic_increasing,'Replay frame order invalid')
    a=d[RAW].to_numpy(float)
    require(np.isfinite(a).all() and (a[:,2]>=a[:,0]).all() and (a[:,3]>=a[:,1]).all(),'Invalid replay geometry')
    require(((a[:,4]>=0)&(a[:,4]<=1)).all() and (a[:,5]==0).all(),'Invalid confidence or class')
    ids=d.local_track_id.to_numpy(float)
    require(np.isfinite(ids).all() and (ids==np.floor(ids)).all() and (ids>=-1).all(),'Invalid track IDs')
    require(not d[d.local_track_id>=0].duplicated(['source_frame','local_track_id']).any(),'Duplicate tracked IDs within a frame')


# New intervention study. All interventions are on saved post-NMS detections.
import gzip

def locate_inputs():
    keys=['input_zip','r3_zip','d_zip','output_zip']; paths={k:Path(CFG[k]) for k in keys}
    patterns={'input_zip':'PresenceIQ_V13_2_checkpoint*.zip','r3_zip':'PresenceIQ_V13_2C_R3_checkpoint*.zip','d_zip':'PresenceIQ_V13_2D_checkpoint*.zip','output_zip':'PresenceIQ_V13_2E_checkpoint*.zip'}
    out=paths['output_zip']; out.parent.mkdir(parents=True,exist_ok=True)
    for k in keys:
        if not paths[k].exists():
            choices=list(paths[k].parent.glob(patterns[k])); require(len(choices)<=1,'Multiple candidate archives for '+k+'; set explicit path in CFG')
            if choices:
                if k=='output_zip': shutil.copyfile(choices[0],out)
                else: paths[k]=choices[0]
    if not all(paths[k].is_file() for k in keys[:-1]):
        from google.colab import files
        print('Upload original V13.2 ZIP, R3 ZIP, V13.2D ZIP; optional V13.2E resume ZIP.')
        for name in files.upload():
            f=Path(name); s=f.name.lower()
            if not s.endswith('.zip'): continue
            k=next((k for k,token in [('output_zip','v13_2e_checkpoint'),('d_zip','v13_2d_checkpoint'),('r3_zip','v13_2c_r3_checkpoint'),('input_zip','v13_2_checkpoint')] if token in s),None)
            if k=='output_zip':
                if f.resolve()!=out.resolve():
                    require(not out.exists(),'Existing output would be overwritten; move it first'); shutil.copyfile(f,out)
            elif k: paths[k]=f
    require(all(paths[k].is_file() for k in keys[:-1]),'All three source ZIPs are required')
    require(len({p.resolve() for p in paths.values()})==4,'Input/output paths must differ')
    return [paths[k] for k in keys]

def verify_d(path,inp_sha,r3_sha,hashes,rp,data,timeline):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'D ZIP invalid')
        m=json.loads(z.read('manifest.json')); p=json.loads(z.read('protocol.json'))
        require(m['status']=='COMPLETE' and len(m['completed'])==22 and len(m['paired'])==11 and all(m['gate'].get(v) for v in VARS),'D incomplete')
        require(sha(jb(p))==m['protocol_key'],'D protocol hash mismatch')
        require(set(m['outputs'])==set(z.namelist())-{'manifest.json'},'D unlisted outputs')
        for n,h in m['outputs'].items(): require(sha(z.read(n))==h,'D hash mismatch: '+n)
        require(p['input_sha256']==inp_sha and p['r3_sha256']==r3_sha and p['source_hashes']==hashes,'D source provenance mismatch')
        require(p['callback_sha256']==rp['callback_sha256'] and p['tracker_sha256']==rp['tracker_sha256'],'D implementation mismatch')
        require(tuple(p['image_hw'])==tuple(CFG['image_hw']) and p['frame_rate']==CFG['frame_rate'] and p['comparison_iou']==CFG['match_iou'],'D replay assumptions changed')
        designs=[d for d in p['designs'] if d['id'].split('_')[0] in CFG['shortlist']]
        require(len(designs)==len(set(CFG['shortlist'])) and designs[0]['id']=='E01_baseline','Invalid shortlist; include baseline')
        require(designs[0]['settings']==CFG['tracker'],'D baseline settings changed')
        controls={}
        for d in designs:
            for v in VARS:
                rid=d['id']+'/'+v; require(rid in m['completed'],'Missing D run: '+rid)
                x=read_csv(z.read('runs/'+rid+'/replay.csv')); check_replay(x,timeline); controls[rid]=x
                if d['id']=='E01_baseline': require(exact_records(x,data[v][2]),'D original baseline mismatch')
    print('[D VERIFIED]',len(m['outputs']),'hashes;',len(controls),'shortlisted reference replays')
    return p,designs,controls

def exact_records(a,b):
    # Same IDs, classes, scores and coordinates at stored numeric precision.
    def ordered(d): return d[POST].sort_values(['source_frame','local_track_id']+RAW).reset_index(drop=True).to_numpy()
    return np.array_equal(ordered(a),ordered(b))

def match(a,b,thr):
    mat=iou(a[:,:4].astype(float),b[:,:4].astype(float))
    if not mat.size: return np.array([],int),np.array([],int),mat
    r,c=linear_sum_assignment(-((mat>=thr)*(max(mat.shape)+1)+mat)); k=mat[r,c]>=thr
    return r[k],c[k],mat

def pre_arrays(data,timeline):
    out={}
    for v in VARS:
        g=groups(data[v][1]); out[v]={f:g[f][RAW].to_numpy(np.float32) if f in g else np.empty((0,6),np.float32) for f in timeline}
    return out

def crosses(x,y,t): return (x>=t)!=(y>=t)

def select_sites(arr,timeline,core,designs):
    # Target selection uses ONLY detector-stage evidence; no post-tracking outcomes.
    # All sites share a full follow-up horizon within core. Random sampled first.
    require(CFG['pulse_length']>=2 and CFG['horizon']>=CFG['recovery_k']>=1 and CFG['spacing']>=CFG['pulse_length'],'Invalid intervention timing')
    require(CFG['random_sites']>=1 and CFG['targeted_sites']>=1,'Both sampling strata required')
    thresholds=sorted({float(d['settings']['track_high_thresh']) for d in designs})
    ords={f:i for i,f in enumerate(timeline)}; first=ords[core[0]]; last=ords[core[-1]]
    eligible=list(range(first+CFG['min_core_prefix'],last-CFG['pulse_length']-CFG['horizon']+2)); require(eligible,'No eligible sites')
    diagnostics=[]
    for i in eligible:
        f=timeline[i]; a,b=arr[VARS[0]][f],arr[VARS[1]][f]; r,c,m=match(a,b,CFG['match_iou'])
        cross=int(sum(crosses(a[r,4],b[c,4],t).sum() for t in thresholds)); un=len(a)+len(b)-2*len(r)
        score=float(np.abs(a[r,4]-b[c,4]).sum()); coord=float(np.abs(a[r,:4]-b[c,:4]).sum())
        diagnostics.append(dict(index=i,source_frame=f,pre_unmatched=un,high_threshold_crossings=cross,score_abs_sum=score,coord_abs_sum=coord,matched=len(r)))
    df=pd.DataFrame(diagnostics); picked=[]; rng=np.random.default_rng(CFG['seed'])
    def allowed(i): return all(abs(i-j)>=CFG['spacing'] for _,j in picked)
    for i in rng.permutation(eligible):
        if allowed(int(i)): picked.append(('random',int(i)))
        if len(picked)==CFG['random_sites']: break
    require(len(picked)==CFG['random_sites'],'Not enough random sites')
    # Prioritize crossing examples; then unmatched detections; deterministic tie breaks.
    ranks=df.sort_values(['high_threshold_crossings','pre_unmatched','score_abs_sum','coord_abs_sum','index'],ascending=[False,False,False,False,True])
    for i in ranks['index']:
        if allowed(int(i)): picked.append(('targeted',int(i)))
        if len(picked)==CFG['random_sites']+CFG['targeted_sites']: break
    require(len(picked)==CFG['random_sites']+CFG['targeted_sites'],'Not enough targeted sites')
    sites=[]
    for n,(kind,i) in enumerate(picked):
        row=df.loc[df['index'].eq(i)].iloc[0].to_dict(); row={k:int(v) if k in ['index','source_frame','pre_unmatched','high_threshold_crossings','matched'] else float(v) for k,v in row.items()}
        sites.append(dict(site=f'S{n+1:02d}',stratum=kind,**row))
    return sites,df

def make_override(kind,index,timeline,arr,settings):
    n=CFG['pulse_length'] if kind=='full_multi' else 1; override={}; details=[]; changes=[]
    for j in range(index,index+n):
        f=timeline[j]; a,b=arr[VARS[0]][f],arr[VARS[1]][f]; r,c,mat=match(a,b,CFG['match_iou']); x=a.copy()
        selected=np.ones(len(r),bool); t=float(settings['track_high_thresh'])
        if kind=='threshold_crossing': selected=crosses(a[r,4],b[c,4],t)
        rr,cc=r[selected],c[selected]
        if kind in ('full_single','full_multi'): x=b.copy()
        elif kind in ('confidence_only','threshold_crossing'): x[rr,4]=b[cc,4]
        elif kind=='coordinate_only': x[rr,:4]=b[cc,:4]
        elif kind!='sham': raise ValueError('Unknown intervention '+kind)
        changed=not np.array_equal(a,x); override[f]=x
        details.append(dict(source_frame=f,control_boxes=len(a),intervention_boxes=len(x),matched=len(r),selected_pairs=len(rr) if kind not in ('sham','full_single','full_multi') else None,high_threshold_crossings=int(crosses(a[r,4],b[c,4],t).sum()),input_changed=bool(changed)))
        for side,values in [('control',a),('donor',b),('intervention',x)]:
            changes.extend([dict(source_frame=f,side=side,row=k,**dict(zip(RAW,map(float,row)))) for k,row in enumerate(values)])
    return override,n,details,pd.DataFrame(changes)

def window_metrics(control,candidate,timeline,index,n):
    # Fresh trackers run from the same origin; exact prefix is required, not just count equality.
    prefix=set(timeline[:index]); require(exact_records(control[control.source_frame.isin(prefix)],candidate[candidate.source_frame.isin(prefix)]),'Pre-intervention divergence')
    a,b=groups(control),groups(candidate); empty=pd.DataFrame(columns=POST); rows=[]
    # Established IDs are numerically identical in the verified prefix. New IDs may be relabeled,
    # so only report mismatches involving prefix IDs as an additional descriptive indicator.
    established=set(control.loc[control.source_frame.isin(prefix)&control.local_track_id.ge(0),'local_track_id'])
    for i in range(index,index+n+CFG['horizon']):
        f=timeline[i]; x,y=a.get(f,empty),b.get(f,empty); xa=x[RAW].to_numpy(float); ya=y[RAW].to_numpy(float); r,c,m=match(xa,ya,CFG['match_iou']);
        dx=abs(len(x)-len(y)); unmatched=len(x)+len(y)-2*len(r)
        coord=float(np.abs(xa[r,:4]-ya[c,:4]).max()) if len(r) else 0.; score=float(np.abs(xa[r,4]-ya[c,4]).max()) if len(r) else 0.
        ia=x.local_track_id.to_numpy()[r]; ib=y.local_track_id.to_numpy()[c]; id_conf=int(sum(u!=v and (u in established or v in established) for u,v in zip(ia,ib)))
        spatial=bool(dx or unmatched); strict=bool(spatial or coord>CFG['coord_tol'] or score>CFG['score_tol'] or id_conf)
        rows.append(dict(source_frame=f,offset=i-index,phase='pulse' if i<index+n else 'followup',followup_step=0 if i<index+n else i-index-n+1,control_count=len(x),candidate_count=len(y),signed_delta=len(y)-len(x),abs_count_delta=dx,matched=len(r),unmatched=unmatched,max_coord_delta=coord,max_score_delta=score,established_id_conflicts=id_conf,count_or_spatial_disagreement=spatial,strict_observable_disagreement=strict))
    return pd.DataFrame(rows)

def recovery(flags,k):
    # 1-based first stable sample of the first run of k consecutive agreements.
    # Censor if no such run is observed. Also report recurrence and trailing agreement.
    flags=np.asarray(flags,bool); good=~flags; start=next((i for i in range(len(good)-k+1) if good[i:i+k].all()),None)
    tail=0
    for b in good[::-1]:
        if not b: break
        tail+=1
    return dict(recovery_step=None if start is None else int(start+1),recovery_confirmed_step=None if start is None else int(start+k),right_censored=start is None,recurrence_after_recovery=None if start is None else bool(flags[start+k:].any()),trailing_agreement_samples=tail,disagreement_at_final_sample=bool(flags[-1]),last_disagreement_step=int(np.flatnonzero(flags)[-1]+1) if flags.any() else None)

def summarize_window(fr):
    pulse=fr[fr.phase.eq('pulse')]; post=fr[fr.phase.eq('followup')]; k=CFG['recovery_k']; result={}
    for label,t in [('pulse',pulse),('followup',post)]:
        result.update({label+'_count_mae':float(t.abs_count_delta.mean()),label+'_cumulative_abs_count':int(t.abs_count_delta.sum()),label+'_unmatched':int(t.unmatched.sum()),label+'_disagreement_frames':int(t.count_or_spatial_disagreement.sum()),label+'_strict_disagreement_frames':int(t.strict_observable_disagreement.sum()),label+'_established_id_conflicts':int(t.established_id_conflicts.sum()),label+'_max_count_delta':int(t.abs_count_delta.max())})
    result.update(recovery(post.count_or_spatial_disagreement,k)); result.update({'strict_'+key:val for key,val in recovery(post.strict_observable_disagreement,k).items()})
    result['post_pulse_effect']=bool(post.count_or_spatial_disagreement.any()); result['strict_post_pulse_effect']=bool(post.strict_observable_disagreement.any()); return result

def gz_csv(d): return gzip.compress(csv(d),compresslevel=5,mtime=0)

def group_summary(completed):
    d=pd.DataFrame(list(completed.values()))
    if d.empty: return d
    d=d[d.kind.ne('sham')]; rows=[]
    for (config,stratum,kind),t in d.groupby(['config','stratum','kind'],sort=False):
        active=t[t.input_changed.eq(True)]; recovered=active[~active.right_censored.eq(True)]
        # No-op threshold interventions are reported separately, not treated as successful recovery.
        rows.append(dict(config=config,stratum=stratum,kind=kind,planned_sites=len(t),active_sites=len(active),no_op_sites=len(t)-len(active),post_effect_sites=int(active.post_pulse_effect.sum()),strict_post_effect_sites=int(active.strict_post_pulse_effect.sum()),mean_followup_count_mae=float(active.followup_count_mae.mean()) if len(active) else None,mean_followup_unmatched=float(active.followup_unmatched.mean()) if len(active) else None,mean_followup_disagreement_frames=float(active.followup_disagreement_frames.mean()) if len(active) else None,censored_sites=int(active.right_censored.sum()),strict_censored_sites=int(active.strict_right_censored.sum()),recurrence_sites=int(active.recurrence_after_recovery.eq(True).sum()),median_recovery_step_observed=float(recovered.recovery_step.median()) if len(recovered) else None))
    return pd.DataFrame(rows)

def main():
    print('='*78+'\nPRESENCEIQ V13.2E | CONTROLLED TEMPORAL PERTURBATION | CPU ONLY\n'+'='*78)
    inp,r3,dzip,out=locate_inputs(); manifest,data,hashes,timeline,core=load_input(inp); inp_sha=sha(inp.read_bytes()); r3_sha=sha(r3.read_bytes()); d_sha=sha(dzip.read_bytes())
    rp=verify_r3(r3,inp_sha,hashes,data,timeline,core); dp,designs,controls=verify_d(dzip,inp_sha,r3_sha,hashes,rp,data,timeline)
    sample_seconds=float(np.median(np.diff(data[VARS[0]][0].timestamp_sec.to_numpy(float))))
    require(sample_seconds>0 and np.allclose(np.diff(data[VARS[0]][0].timestamp_sec.to_numpy(float)),sample_seconds),'Non-uniform sampled timeline')
    arr=pre_arrays(data,timeline); sites,eligible=select_sites(arr,timeline,core,designs); display(pd.DataFrame(sites)); print('[SITES] random and targeted reported separately; targeted selection uses detector evidence only.')
    require(len(set(CFG['types']))==len(CFG['types']) and set(CFG['types'])<={'full_single','full_multi','confidence_only','coordinate_only','threshold_crossing'},'Invalid types')
    api=setup(manifest['protocol']['environment']); versions=api[-1]; display(versions)
    callback=inspect.getsource(api[4]); tracker_src=inspect.getsource(api[3]); require(sha(callback.encode())==rp['callback_sha256'] and sha(tracker_src.encode())==rp['tracker_sha256'],'Installed callback or tracker differs from R3')
    experiments=[]
    for design in designs:
        for site in sites:
            for kind in CFG['types']: experiments.append((design,site,kind))
        if CFG['sham']: experiments.append((design,sites[0],'sham'))
    scientific_cfg={k:v for k,v in CFG.items() if k not in {'input_zip','r3_zip','d_zip','output_zip','download','max_new_runs','install_exact'}}
    protocol=dict(revision='V13.2E.1',input_sha256=inp_sha,r3_sha256=r3_sha,d_sha256=d_sha,source_hashes=hashes,settings=scientific_cfg,designs=designs,sites=sites,sample_interval_seconds=sample_seconds,versions=versions.to_dict('records'),callback_sha256=sha(callback.encode()),tracker_sha256=sha(tracker_src.encode()),scope='Chunk 14, FP32 host / FP16 donor, post-NMS inputs; descriptive controlled intervention, no ground truth',recovery_definition='First start of k consecutive agreement samples after intervention, right-censored at horizon; recurrence and stricter observable recovery reported separately; no latent-state equality claim')
    key=sha(jb(protocol)); artifacts={}; gate={}; completed={}; errors={}
    if out.exists():
        with zipfile.ZipFile(out) as z:
            require(z.testzip() is None,'Resume CRC failed'); m=json.loads(z.read('manifest.json')); require(m['protocol_key']==key,'Resume protocol differs; preserve prior ZIP and use new path')
            require(set(m['outputs'])==set(z.namelist())-{'manifest.json'},'Unlisted resume artifacts')
            for n,h in m['outputs'].items():
                b=z.read(n); require(sha(b)==h,'Resume hash failed: '+n); artifacts[n]=b
            gate=m['gate']; completed=m['completed']; errors=m.get('errors',{})
        print('[RESUME VERIFIED]',len(gate),'controls;',len(completed),'interventions')
    artifacts.update({'protocol.json':jb(protocol),'sites.csv':csv(pd.DataFrame(sites)),'eligible_sites.csv':csv(eligible),'dependency_audit.csv':csv(versions),'callback_source.py':callback.encode(),'tracker_source.py':tracker_src.encode()})
    def pack(status):
        artifacts['control_gate.csv']=csv(pd.DataFrame(list(gate.values())))
        artifacts['intervention_summary.csv']=csv(pd.DataFrame(list(completed.values())))
        artifacts['group_summary.csv']=csv(group_summary(completed)); artifacts['errors.json']=jb(errors)
        artifacts['summary.pkl']=pickle.dumps(dict(protocol=protocol,gate=gate,completed=completed,errors=errors))
        m=dict(status=status,protocol_key=key,gate=gate,completed=completed,errors=errors,outputs={n:sha(b) for n,b in artifacts.items()})
        tmp=out.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for n,b in artifacts.items(): z.writestr(n,b)
            z.writestr('manifest.json',jb(m))
        os.replace(tmp,out); print('[CHECKPOINT]',status,f'{out.stat().st_size/2**20:.2f} MiB',flush=True)
    new=0; current='initialization'; pack('IN_PROGRESS')
    def limit_reached(): return CFG['max_new_runs'] is not None and new>=CFG['max_new_runs']
    try:
        # All shortlisted configurations and BOTH precision streams must reproduce D exactly.
        for design in designs:
            cid=design['id']
            for v in VARS:
                rid=cid+'/'+v; current='control/'+rid
                if gate.get(rid,{}).get('passed'): print('[SKIP VERIFIED CONTROL]',rid); continue
                if limit_reached(): pack('PARTIAL'); return
                new+=1; print('[CONTROL]',rid,flush=True)
                t=time.perf_counter(); x=replay(v,'float32','native',data,timeline,api,design['settings'],quiet=True); check_replay(x,timeline)
                y=controls[rid]; passed=exact_records(y,x); gate[rid]=dict(config=cid,variant=v,passed=bool(passed),reference_rows=len(y),candidate_rows=len(x),seconds=time.perf_counter()-t)
                if not passed:
                    s,fr,ids,first=audit(y,x,timeline,set(core)); artifacts['controls/'+rid+'/audit.csv']=csv(pd.DataFrame(s)); artifacts['controls/'+rid+'/frames.csv']=csv(fr); artifacts['controls/'+rid+'/first_divergence.csv']=csv(first); artifacts['controls/'+rid+'/candidate.csv.gz']=gz_csv(x)
                    print('[STOP] Exact archived control mismatch. No interventions authorized.'); pack('CONTROL_NOT_REPRODUCED'); return
                errors.pop(current,None); pack('IN_PROGRESS')
        require(all(gate.get(d['id']+'/'+v,{}).get('passed') for d in designs for v in VARS),'Control gate failed')
        print('[CONTROL PASS]',len(gate),'exact controls; beginning',len(experiments),'intervention/sham runs')
        # Sham first for each config, before any of its interventions.
        experiments.sort(key=lambda item:(item[0]['id'],item[2]!='sham',item[1]['site'],CFG['types'].index(item[2]) if item[2] in CFG['types'] else -1))
        for design,site,kind in experiments:
            cid=design['id']; sid=site['site']; rid=f'{cid}/{sid}/{kind}'; current=rid
            if rid in completed: print('[SKIP VERIFIED]',rid); continue
            if limit_reached(): pack('PARTIAL'); return
            new+=1; index=site['index']; override,n,details,changes=make_override(kind,index,timeline,arr,design['settings']); changed=any(r['input_changed'] for r in details)
            end=index+n+CFG['horizon']; sub=timeline[:end]; require(len(sub)==end,'Insufficient followup')
            print(f'[RUN {len(completed)+1}/{len(experiments)}] {rid} | {site["stratum"]} | changed={changed}',flush=True); t=time.perf_counter()
            control=controls[cid+'/'+VARS[0]]; cand=replay(VARS[0],'float32','native',data,sub,api,design['settings'],override=override,quiet=True); check_replay(cand,sub)
            if not changed:
                require(exact_records(control[control.source_frame.isin(sub)],cand),'Sham/no-op differs from verified control')
            fr=window_metrics(control,cand,timeline,index,n); s=summarize_window(fr)
            row=dict(config=cid,site=sid,stratum=site['stratum'],kind=kind,source_frame=site['source_frame'],pulse_samples=n,horizon_samples=CFG['horizon'],input_changed=bool(changed),input_changed_frames=sum(r['input_changed'] for r in details),seconds=time.perf_counter()-t,**s)
            row['recovery_seconds']=None if s['recovery_step'] is None else float(s['recovery_step']*sample_seconds)
            row['strict_recovery_seconds']=None if s['strict_recovery_step'] is None else float(s['strict_recovery_step']*sample_seconds)
            prefix='runs/'+rid+'/'; artifacts[prefix+'frames.csv']=csv(fr); artifacts[prefix+'input_details.csv']=csv(pd.DataFrame(details)); artifacts[prefix+'input_boxes.csv.gz']=gz_csv(changes)
            if CFG['save_window_boxes']:
                win=set(timeline[index:end]); artifacts[prefix+'candidate_window.csv.gz']=gz_csv(cand[cand.source_frame.isin(win)])
            completed[rid]=row; errors.pop(current,None); print('  post effect:',s['post_pulse_effect'],'| followup MAE:',round(s['followup_count_mae'],4),'| recovery:',s['recovery_step'],'| censored:',s['right_censored'],flush=True); pack('IN_PROGRESS')
        require(len(completed)==len(experiments),'Incomplete experiment set')
        summary=group_summary(completed); print('[FINAL] random and targeted results separated; no-op cases excluded from active-effect means'); display(summary)
        try:
            import matplotlib.pyplot as plt
            for stratum in ('random','targeted'):
                tab=summary[summary.stratum.eq(stratum)].pivot(index='config',columns='kind',values='mean_followup_count_mae')
                if len(tab):
                    ax=tab.plot.bar(figsize=(12,5)); ax.set_ylabel('Mean post-pulse absolute count difference'); ax.set_title('V13.2E | '+stratum+' sites | not accuracy'); plt.xticks(rotation=30,ha='right'); plt.tight_layout(); plt.show(); plt.close()
        except Exception as e: print('[PLOT SKIPPED]',str(e))
        print('[FINAL] COMPLETE',len(gate),'controls;',len(completed),'intervention/sham runs. No YOLO, no Drive writes.'); pack('COMPLETE')
    except Exception:
        import traceback
        errors[current]=traceback.format_exc(); print('[RUN ERROR]',current,errors[current]); pack('RUN_ERROR')
    finally:
        if CFG['download'] and out.exists():
            try:
                from google.colab import files
                files.download(str(out))
            except ImportError: pass

if __name__=='__main__': main()
