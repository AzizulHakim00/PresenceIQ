# PresenceIQ V13.2D — single-cell sensitivity study using the verified R3 pipeline.
import os, sys, io, json, hashlib, zipfile, pickle, time, inspect, subprocess, shutil
from pathlib import Path
from types import SimpleNamespace
import importlib.metadata as im
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from IPython.display import display

# V13.2D: offline one-factor-at-a-time sensitivity; no model/video/Drive writes.
CFG = dict(input_zip='/content/PresenceIQ_V13_2_checkpoint.zip',
           r3_zip='/content/PresenceIQ_V13_2C_R3_checkpoint.zip',
           output_zip='/content/PresenceIQ_V13_2D_checkpoint.zip',
           image_hw=(1080,1920), frame_rate=30,
           tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,
                        new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True),
           install_exact=True, download=True, max_new_runs=None,
           sweep={'track_high_thresh':[.20,.30], 'track_low_thresh':[.15],
                  'new_track_thresh':[.20,.30], 'match_thresh':[.70,.90],
                  'track_buffer':[15,60], 'fuse_score':[False]},
           match_iou=.50)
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

def replay(v,dtype,mode,data,timeline,api,settings):
    torch,Results,Boxes,BYTETracker,callback,_=api
    kwargs={'args':SimpleNamespace(**settings,device='cpu')}
    if 'frame_rate' in inspect.signature(BYTETracker).parameters: kwargs['frame_rate']=CFG['frame_rate']
    tracker=BYTETracker(**kwargs); h,w=CFG['image_hw']; dummy=np.zeros((h,w,3),np.uint8)
    predictor=SimpleNamespace(args=SimpleNamespace(task='detect',mode='track'),dataset=SimpleNamespace(mode='image',bs=1),trackers=[tracker],vid_path=[None],results=[],save_dir=Path('/content'),_feats=None,device=torch.device('cpu'))
    require(dtype=='float32' and mode=='native','Only verified native float32 replay is allowed')
    src=groups(data[v][1]); rows=[]; start=time.perf_counter()
    # Raw path is a deliberately separate diagnostic: no Results.update clipping.
    for i,f in enumerate(timeline):
        a=src[f][RAW].to_numpy(dtype) if f in src else np.empty((0,6),dtype=dtype)
        if mode=='native':
            predictor.results=[Results(orig_img=dummy,path='001.avi',names={0:'person'},boxes=torch.from_numpy(a.copy()))]
            callback(predictor,persist=True)
            box=predictor.results[0].boxes
            arr=box.data.detach().cpu().numpy() if box is not None else np.empty((0,6))
            if arr.shape[1]==7: rows.extend([f,*map(float,r[:4]),float(r[5]),float(r[6]),int(r[4])] for r in arr)
            elif arr.shape[1]==6: rows.extend([f,*map(float,r),-1] for r in arr)
            else: raise ValueError(f'Unexpected native boxes {arr.shape}')
        if (i+1)%200==0 or i+1==len(timeline): print(f'  {v} {i+1}/{len(timeline)} | {time.perf_counter()-start:.1f}s',flush=True)
    return pd.DataFrame(rows,columns=POST)


def locate_inputs():
    paths=[Path(CFG[k]) for k in ('input_zip','r3_zip','output_zip')]
    inp,r3,out=paths; out.parent.mkdir(parents=True,exist_ok=True)
    def find(path,pattern):
        if path.is_file(): return path
        choices=sorted(path.parent.glob(pattern))
        return choices[0] if len(choices)==1 else path
    inp=find(inp,'PresenceIQ_V13_2_checkpoint*.zip'); r3=find(r3,'PresenceIQ_V13_2C_R3_checkpoint*.zip')
    candidate=find(out,'PresenceIQ_V13_2D_checkpoint*.zip')
    if not out.exists() and candidate.is_file() and candidate.resolve()!=out.resolve(): shutil.copyfile(candidate,out)
    if not (inp.is_file() and r3.is_file()):
        from google.colab import files
        print('Upload BOTH original V13.2 ZIP and R3 BASELINE_PASS ZIP; optional V13.2D resume ZIP.')
        for name in files.upload():
            p=Path(name); s=p.name.lower()
            if 'v13_2d' in s and s.endswith('.zip'):
                if p.resolve()!=out.resolve(): shutil.copyfile(p,out)
            elif 'v13_2c_r3' in s and s.endswith('.zip'): r3=p
            elif 'v13_2_checkpoint' in s and s.endswith('.zip'): inp=p
    require(inp.is_file() and r3.is_file(),'Both source ZIPs are required')
    require(len({p.resolve() for p in (inp,r3,out)})==3,'Input and output paths must differ')
    return inp,r3,out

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

def configurations(cutoff):
    base=CFG['tracker']; runs=[dict(id='E01_baseline',factor='baseline',value=None,settings=dict(base))]
    for factor,values in CFG['sweep'].items():
        require(factor in base and factor!='tracker_type','Unknown sensitivity parameter')
        for value in values:
            if value==base[factor]: continue
            settings=dict(base); settings[factor]=value
            require(cutoff<=settings['track_low_thresh']<settings['track_high_thresh']<=1,'Invalid threshold or below archived detector cutoff')
            require(0<=settings['new_track_thresh']<=1 and 0<=settings['match_thresh']<=1 and isinstance(settings['track_buffer'],int) and settings['track_buffer']>0,'Invalid tracker setting')
            require(not any(r['settings']==settings for r in runs),'Duplicate settings')
            runs.append(dict(id=f'E{len(runs)+1:02d}_{factor}_{value}',factor=factor,value=value,settings=settings))
    return runs

def check_replay(d,timeline):
    require(set(POST)<=set(d.columns) and d.source_frame.isin(timeline).all(),'Replay frame/schema invalid')
    require(d.source_frame.is_monotonic_increasing,'Replay frame order invalid')
    a=d[RAW].to_numpy(float)
    require(np.isfinite(a).all() and (a[:,2]>=a[:,0]).all() and (a[:,3]>=a[:,1]).all(),'Invalid replay geometry')
    require(((a[:,4]>=0)&(a[:,4]<=1)).all() and (a[:,5]==0).all(),'Invalid confidence or class')
    ids=d.local_track_id.to_numpy(float)
    require(np.isfinite(ids).all() and (ids==np.floor(ids)).all() and (ids>=-1).all(),'Invalid track IDs')
    require(not d[d.local_track_id>=0].duplicated(['source_frame','local_track_id']).any(),'Duplicate tracked IDs within a frame')

def track_stats(d,core,timeline):
    t=d[d.source_frame.isin(core)]; t=t[t.local_track_id>=0]
    ordinal={f:i for i,f in enumerate(timeline)}; rows=[]
    for tid,g in t.groupby('local_track_id'):
        a=np.array(sorted(ordinal[f] for f in g.source_frame)); gaps=np.diff(a)-1
        rows.append(dict(local_track_id=int(tid),first_frame=int(g.source_frame.min()),last_frame=int(g.source_frame.max()),observed_frames=len(a),span_samples=int(a[-1]-a[0]+1),missing_samples=int(gaps.sum()),segments=int(1+(gaps>0).sum()),max_gap=int(max(0,gaps.max())) if len(gaps) else 0))
    return pd.DataFrame(rows,columns=['local_track_id','first_frame','last_frame','observed_frames','span_samples','missing_samples','segments','max_gap'])

def compare(ref,cand,timeline,core,threshold):
    a,b=groups(ref),groups(cand); empty=pd.DataFrame(columns=POST); frames=[]; pairs=[]; selected=set(core)
    for f in timeline:
        if f not in selected: continue
        x,y=a.get(f,empty),b.get(f,empty)
        mat=iou(x[BOX].to_numpy(float),y[BOX].to_numpy(float))
        if mat.size:
            r,c=linear_sum_assignment(-((mat>=threshold)*(max(mat.shape)+1)+mat)); keep=mat[r,c]>=threshold; r,c=r[keep],c[keep]
        else: r,c=np.array([],int),np.array([],int)
        ids_a=x.local_track_id.to_numpy()[r]; ids_b=y.local_track_id.to_numpy()[c]
        pairs.extend((int(f),int(i),int(j)) for i,j in zip(ids_a,ids_b) if i>=0 and j>=0)
        frames.append(dict(source_frame=f,reference_count=len(x),candidate_count=len(y),delta=len(y)-len(x),matched=len(r),reference_only=len(x)-len(r),candidate_only=len(y)-len(r),iou_sum=float(mat[r,c].sum()),both_tracked=int(((ids_a>=0)&(ids_b>=0)).sum())))
    df=pd.DataFrame(frames); ids=pd.DataFrame(pairs,columns=['source_frame','reference_id','candidate_id']); matched=int(df.matched.sum()); ro=int(df.reference_only.sum()); co=int(df.candidate_only.sum());
    # Global best one-to-one mapping among spatially matched, tracked co-observations.
    # Descriptive association agreement, NOT IDF1 or ground-truth accuracy.
    mapped=0; mappings=[]
    if len(ids):
        tab=pd.crosstab(ids.reference_id,ids.candidate_id); r,c=linear_sum_assignment(-tab.to_numpy()); mapped=int(tab.to_numpy()[r,c].sum())
        mappings=[dict(reference_id=int(tab.index[i]),candidate_id=int(tab.columns[j]),coobservations=int(tab.iloc[i,j])) for i,j in zip(r,c) if tab.iloc[i,j]>0]
    # Count disagreement runs over consecutive sampled core frames.
    runs=[]; first=None; length=0; last=None
    for f,d in zip(df.source_frame,df.delta):
        if d!=0:
            if first is None: first=int(f); length=0
            length+=1; last=int(f)
        elif first is not None:
            runs.append(dict(first_frame=first,last_frame=last,length_samples=length)); first=None
    if first is not None: runs.append(dict(first_frame=first,last_frame=last,length_samples=length))
    summary=dict(frames=len(df),reference_detections=int(df.reference_count.sum()),candidate_detections=int(df.candidate_count.sum()),bias=float(df.delta.mean()),mae=float(df.delta.abs().mean()),exact_agreement=float(df.delta.eq(0).mean()),disagreement_rate=float(df.delta.ne(0).mean()),within_one=float(df.delta.abs().le(1).mean()),matched=matched,reference_only=ro,candidate_only=co,unmatched=ro+co,mean_iou=float(df.iou_sum.sum()/matched) if matched else None,spatial_unmatched_fraction=float((ro+co)/(2*matched+ro+co)) if 2*matched+ro+co else None,tracked_matched_pairs=len(ids),mapped_pairs=mapped,association_coobservation_agreement=float(mapped/len(ids)) if len(ids) else None,disagreement_runs=len(runs),max_disagreement_run=max((r['length_samples'] for r in runs),default=0))
    return summary,df,pd.DataFrame(mappings,columns=['reference_id','candidate_id','coobservations']),pd.DataFrame(runs,columns=['first_frame','last_frame','length_samples'])

def individual(d,pre,core,timeline):
    x=d[d.source_frame.isin(core)]; p=pre[pre.source_frame.isin(core)]; tr=track_stats(d,core,timeline)
    n=len(x); tracked=int(x.local_track_id.ge(0).sum())
    return dict(core_detections=n,pre_detections=len(p),returned_to_pre_ratio=n/len(p) if len(p) else None,tracked=tracked,untracked=n-tracked,unique_tracklets=len(tr),median_observed_frames=float(tr.observed_frames.median()) if len(tr) else None,mean_observed_frames=float(tr.observed_frames.mean()) if len(tr) else None,single_observation_tracks=int(tr.observed_frames.eq(1).sum()),total_track_segments=int(tr.segments.sum()),within_track_missing_samples=int(tr.missing_samples.sum())),tr

def main():
    print('='*78+'\nPRESENCEIQ V13.2D | OFFLINE BYTETRACK SENSITIVITY | CPU ONLY\n'+'='*78)
    inp,r3,out=locate_inputs(); manifest,data,hashes,timeline,core=load_input(inp); inp_sha=sha(inp.read_bytes()); r3_sha=sha(r3.read_bytes())
    rp=verify_r3(r3,inp_sha,hashes,data,timeline,core); cutoff=float(manifest['protocol']['config']['conf']); designs=configurations(cutoff)
    print('[INPUT PASS]',len(timeline),'sampled frames,',len(core),'core; detector cutoff',cutoff)
    print('[ASSUMPTION] R3 image shape and tracker frame-rate setting preserved; original shape not independently confirmed.')
    display(pd.DataFrame([dict(id=r['id'],factor=r['factor'],value=r['value'],**r['settings']) for r in designs]))
    api=setup(manifest['protocol']['environment']); versions=api[-1]; display(versions)
    callback=inspect.getsource(api[4]); tracker_src=inspect.getsource(api[3]); require(sha(callback.encode())==rp['callback_sha256'] and sha(tracker_src.encode())==rp['tracker_sha256'],'Installed tracker or callback source differs from verified R3; restart runtime with exact packages')
    protocol=dict(revision='V13.2D.1',implementation_sha256='6dad70748044c6fd7417f77fad05fbd940604f08f1af75db26a36e39be3f5830',input_sha256=inp_sha,r3_sha256=r3_sha,source_hashes=hashes,designs=designs,image_hw=CFG['image_hw'],frame_rate=CFG['frame_rate'],versions=versions.to_dict('records'),callback_sha256=sha(callback.encode()),tracker_sha256=sha(tracker_src.encode()),baseline_min_iou=MIN_IOU,baseline_min_mean_iou=MIN_MEAN_IOU,comparison_iou=CFG['match_iou'],detector_cutoff=cutoff,scope='Chunk 14 only; descriptive prediction comparison; no ground truth')
    key=sha(jb(protocol)); artifacts={}; completed={}; paired={}; errors={}; gate={}
    if out.exists():
        with zipfile.ZipFile(out) as z:
            require(z.testzip() is None,'Resume CRC failed'); m=json.loads(z.read('manifest.json')); require(m['protocol_key']==key,'Resume environment or configuration changed; preserve old ZIP and use a new output path')
            for n,h in m['outputs'].items():
                b=z.read(n); require(sha(b)==h,'Resume hash mismatch: '+n); artifacts[n]=b
            completed=m['completed']; paired=m['paired']; errors=m.get('errors',{}); gate=m.get('gate',{})
        print('[RESUME VERIFIED]',len(completed),'replays;',len(paired),'paired comparisons')
    artifacts.update({'protocol.json':jb(protocol),'input_manifest.json':jb(manifest),'dependency_audit.csv':csv(versions),'callback_source.py':callback.encode(),'tracker_source.py':tracker_src.encode()})
    def pack(status):
        artifacts['variant_summary.csv']=csv(pd.DataFrame(list(completed.values())))
        artifacts['paired_summary.csv']=csv(pd.DataFrame(list(paired.values())))
        artifacts['baseline_gate.json']=jb(gate); artifacts['errors.json']=jb(errors)
        artifacts['summary.pkl']=pickle.dumps(dict(protocol=protocol,completed=completed,paired=paired,gate=gate,errors=errors))
        m=dict(status=status,protocol_key=key,completed=completed,paired=paired,gate=gate,errors=errors,outputs={n:sha(b) for n,b in artifacts.items()})
        tmp=out.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for n,b in artifacts.items(): z.writestr(n,b)
            z.writestr('manifest.json',jb(m))
        os.replace(tmp,out); print('[CHECKPOINT]',status,f'{out.stat().st_size/2**20:.2f} MiB',flush=True)
    pack('IN_PROGRESS'); new=0
    try:
        for design in designs:
            cid=design['id']; base=design['factor']=='baseline'
            if not base and not all(gate.get(v,False) for v in VARS):
                print('[STOP] Baseline gate not passed; no sensitivity runs authorized.'); pack('BASELINE_NOT_PASSED'); return
            for v in VARS:
                rid=f'{cid}/{v}'; prefix=f'runs/{rid}/'
                if rid in completed: print('[SKIP VERIFIED]',rid); continue
                if CFG['max_new_runs'] is not None and new>=CFG['max_new_runs']:
                    pack('PARTIAL'); return
                new+=1; print('[RUN]',rid,design['settings']); start=time.perf_counter()
                try:
                    d=replay(v,'float32','native',data,timeline,api,design['settings']); seconds=time.perf_counter()-start; check_replay(d,timeline)
                    if base:
                        s,frame,ids,first=audit(data[v][2],d,timeline,set(core)); gate[v]=all(r['passed'] for r in s)
                        artifacts[prefix+'baseline_audit.csv']=csv(pd.DataFrame(s)); artifacts[prefix+'baseline_frames.csv']=csv(frame); artifacts[prefix+'baseline_first_divergence.csv']=csv(first); display(pd.DataFrame(s))
                    stats,tracks=individual(d,data[v][1],core,timeline)
                    s,fr,mp,runs=compare(data[v][2],d,timeline,core,CFG['match_iou'])
                    row=dict(config=cid,variant=v,factor=design['factor'],value=design['value'],seconds=seconds,**stats,**{'vs_original_'+k:val for k,val in s.items()})
                    artifacts.update({prefix+'replay.csv':csv(d),prefix+'tracklets.csv':csv(tracks),prefix+'vs_original_frames.csv':csv(fr),prefix+'vs_original_mapping.csv':csv(mp),prefix+'vs_original_disagreement_runs.csv':csv(runs)})
                    completed[rid]=row; errors.pop(rid,None); print('[DONE]',rid,'core=',stats['core_detections'],'tracklets=',stats['unique_tracklets'])
                except Exception:
                    import traceback
                    errors[rid]=traceback.format_exc(); print('[RUN ERROR]',rid,errors[rid]); pack('RUN_ERROR'); return
                pack('IN_PROGRESS')
            if base and not all(gate.get(v,False) for v in VARS):
                print('[STOP] Strict baseline mismatch; see saved diagnostics.'); pack('BASELINE_NOT_PASSED'); return
            if cid not in paired:
                x,y=[read_csv(artifacts[f'runs/{cid}/{v}/replay.csv']) for v in VARS]
                s,fr,mp,runs=compare(x,y,timeline,core,CFG['match_iou']); row=dict(config=cid,factor=design['factor'],value=design['value'],**s)
                baseline=paired.get(designs[0]['id'],row); row['mae_change_vs_baseline']=row['mae']-baseline['mae']; row['unmatched_change_vs_baseline']=row['unmatched']-baseline['unmatched']; paired[cid]=row
                prefix=f'comparisons/{cid}/'; artifacts.update({prefix+'frames.csv':csv(fr),prefix+'id_mapping.csv':csv(mp),prefix+'disagreement_runs.csv':csv(runs)})
                display(pd.DataFrame([row])); pack('IN_PROGRESS')
        result=pd.DataFrame(list(paired.values())); print('\n[FINAL] Cross-precision sensitivity (NOT accuracy); no automatic optimum selected')
        display(result[['config','mae','disagreement_rate','unmatched','mean_iou','association_coobservation_agreement','max_disagreement_run','mae_change_vs_baseline']]);
        try:
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(11,5)); ax.barh(result.config,result.mae); ax.invert_yaxis(); ax.set_xlabel('Cross-precision mean absolute count difference'); ax.set_title('V13.2D | 750 core frames | descriptive, not accuracy'); plt.tight_layout(); plt.show(); plt.close(fig)
        except Exception as e: print('[PLOT SKIPPED]',str(e))
        print('[FINAL] COMPLETE',len(completed),'/',2*len(designs),'replays;',len(paired),'paired configurations. No YOLO, no Drive writes.')
        pack('COMPLETE')
    finally:
        if CFG['download'] and out.exists():
            try:
                from google.colab import files
                files.download(str(out))
            except ImportError: pass

if __name__=='__main__': main()
