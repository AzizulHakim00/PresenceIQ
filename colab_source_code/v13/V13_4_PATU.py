# PresenceIQ V13.4 — PATU causal prototype, frozen development pilot.
# Single-cell Colab. No inference, training, images, or named identity.
from pathlib import Path
import os,sys,json,hashlib,zipfile,math,time,pickle,inspect,subprocess,importlib.metadata as md,io,copy,platform
from types import SimpleNamespace
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
CFG=dict(
    input_zip='/content/PresenceIQ_V13_3D2_R2_COMPLETE.zip',
    d4_zip='/content/PresenceIQ_V13_3D4_COMPLETE.zip',
    resume_zip='', work='/content/presenceiq_v13_4', output='/content',
    mount_drive=False, auto_download=True, install_dependencies=True,
    max_new_replays=None, checkpoint_every=5, # None = all; positive = pause after that many new scenarios
    pair_iou=.50, coord_tol_px=.001, confidence_tol=.000001,
    ultralytics='8.4.212', trackeval='1.1.0', lap='0.5.14',
    match_iou=.50, operating_conf=.25,
    tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,
                 new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True),
)
VERSION='V13.4-PATU-v1-development'
D4_SHA='0167b3af5e8927c5ed988d9f37751f31625ddcd4b49d7ec14acae2d1542a8df6'
D3_SHA='066535f34748c4a25cf136e28c8a51e62d57f1a2014f5a758771fab2c06b2bc8'
FROZEN_SHA='f2c630f8e4a2320139ff0ec7fec7407ead60557ceab5e3a69db4460d1f66eeb3'
VARIANTS=['CPU_FP32','GPU_FP32','GPU_FP16']
XY=['x1','y1','x2','y2']; RAW=XY+['confidence','class_id']; TRACK=RAW+['track_id']
VIS={None:'unknown',.25:'heavily_occluded',.5:'partially_visible',.75:'mostly_visible',1:'fully_visible'}
D=dict(width=1920,height=1080)

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def jb(x): return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def read(p): return json.loads(Path(p).read_text())
def atomic(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_bytes(b);t.replace(p)
def dump(p,x): atomic(p,jb(x))
def version(p):
    try:return md.version(p)
    except md.PackageNotFoundError:return None
def ranges(xs):
    return list(map(int,xs))
def iou(a,b):
    import numpy as np
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-15)
def match(m,threshold=.5):
    from scipy.optimize import linear_sum_assignment
    if not m.size:return []
    # Maximize number of eligible matches before total IoU.
    r,c=linear_sum_assignment(-((m>=threshold)*(min(m.shape)+1+m)))
    return [(int(i),int(j)) for i,j in zip(r,c) if m[i,j]>=threshold]
def gt_arrays(s):return [[dict(b,track_id=b['id']) for b in f['boxes']] for f in s['frames']]
def coords(rows):return [[b[k] for k in XY] for b in rows]
def score_frames(gt,pred,threshold=.5):
    import pandas as pd
    frame_rows=[]; person_rows=[]
    for i,(a,b) in enumerate(zip(gt,pred),1):
        m=iou(coords(a),coords(b));pairs=match(m,threshold); matched=dict(pairs)
        frame_rows.append(dict(frame=i,gt_count=len(a),pred_count=len(b),count_error=len(b)-len(a),tp=len(pairs),fp=len(b)-len(pairs),fn=len(a)-len(pairs)))
        for j,x in enumerate(a):
            k=matched.get(j); person_rows.append(dict(frame=i,gt_id=x['id'],visibility=VIS[x['visibility']],matched=int(k is not None),iou=float(m[j,k]) if k is not None else None,pred_id=b[k].get('track_id') if k is not None else None))
    f=pd.DataFrame(frame_rows);p=pd.DataFrame(person_rows);tp=int(f.tp.sum());fp=int(f.fp.sum());fn=int(f.fn.sum())
    summary=dict(tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),count_mae=float(f.count_error.abs().mean()),count_rmse=float((f.count_error.pow(2).mean())**.5),count_bias=float(f.count_error.mean()),exact_count=float(f.count_error.eq(0).mean()))
    vis=p.groupby('visibility').agg(gt_boxes=('matched','size'),matched=('matched','sum'),recall=('matched','mean'),mean_matched_iou=('iou','mean')).reset_index()
    vis['known_visibility']=vis['visibility'].ne('unknown')
    return summary,f,p,vis

def eval_mot(gt,pred):
    import numpy as np
    from trackeval.metrics import HOTA,CLEAR,Identity
    g_ids=sorted({b['id'] for a in gt for b in a});p_ids=sorted({b['track_id'] for a in pred for b in a});gmap={k:i for i,k in enumerate(g_ids)};pmap={k:i for i,k in enumerate(p_ids)}
    data=dict(num_timesteps=len(gt),num_gt_ids=len(g_ids),num_tracker_ids=len(p_ids),num_gt_dets=sum(map(len,gt)),num_tracker_dets=sum(map(len,pred)),gt_ids=[np.array([gmap[b['id']] for b in a],dtype=int) for a in gt],tracker_ids=[np.array([pmap[b['track_id']] for b in a],dtype=int) for a in pred],similarity_scores=[iou(coords(a),coords(b)) for a,b in zip(gt,pred)])
    config={'THRESHOLD':CFG['match_iou'],'PRINT_CONFIG':False}
    results={'HOTA':HOTA().eval_sequence(data),'CLEAR':CLEAR(config).eval_sequence(data),'Identity':Identity(config).eval_sequence(data)}
    flat={k:float(np.asarray(v).mean()) for family in results.values() for k,v in family.items()}
    return flat,results


def track_replay(raw,d,tracker=None,birth_thresholds=None):
    import torch,numpy as np
    from ultralytics.engine.results import Results
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.track import on_predict_postprocess_end
    settings=SimpleNamespace(**(tracker if tracker is not None else CFG['tracker']),device='cpu');kw={'args':settings}
    # Fixed 30 sampled-frame buffer; use nominal 30 if older constructor scales buffer by frame_rate.
    if 'frame_rate' in inspect.signature(BYTETracker).parameters:kw['frame_rate']=30
    tr=BYTETracker(**kw); dummy=np.zeros((d['height'],d['width'],3),np.uint8)
    predictor=SimpleNamespace(args=SimpleNamespace(task='detect',mode='track'),dataset=SimpleNamespace(mode='image',bs=1),trackers=[tr],vid_path=[None],results=[],save_dir=Path('/content'),_feats=None,device=torch.device('cpu'))
    output=[]; no_id_rows=0; trace=[]
    for fi,f in enumerate(raw,1):
        if birth_thresholds is not None:
            require(hasattr(tr,'args'),'Tracker does not expose dynamic threshold settings')
            tr.args.new_track_thresh=float(birth_thresholds[fi-1])
        a=np.array([[b[k] for k in RAW] for b in f],dtype=np.float32).reshape(-1,6)
        predictor.results=[Results(orig_img=dummy,path='001_W01.avi',names={0:'person'},boxes=torch.from_numpy(a.copy()))]
        on_predict_postprocess_end(predictor,persist=True)
        box=predictor.results[0].boxes;arr=box.data.detach().cpu().numpy() if box is not None else np.empty((0,6))
        require(arr.ndim==2 and arr.shape[1] in (6,7),'Unexpected tracker output')
        rows=[]
        if arr.shape[1]==7:
            for r in arr:
                x1,y1,x2,y2,tid,c,cls=map(float,r);require(tid.is_integer() and tid>0 and cls==0 and all(map(math.isfinite,r)),'Invalid track')
                require(x2>x1 and y2>y1,'Degenerate tracker box');rows.append(dict(zip(TRACK,[x1,y1,x2,y2,c,cls,int(tid)])))
        else:no_id_rows+=len(arr) # native callback sometimes returns raw boxes with no IDs; never score as tracks
        require(len({b['track_id'] for b in rows})==len(rows),'Duplicate tracker IDs');output.append(rows)
        for state, attr in [('tracked','tracked_stracks'),('lost','lost_stracks'),('removed','removed_stracks')]:
            for obj in getattr(tr,attr,[]):
                trace.append(dict(frame=fi,state=state,track_id=int(obj.track_id),activated=bool(obj.is_activated),start_frame=int(obj.start_frame),last_frame=int(obj.frame_id),score=float(obj.score)))
    return output,no_id_rows,trace


def open_verified(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist(); m=json.loads(z.read('manifest.json'))
        require(len(names)==len(set(names)) and set(names)==set(m['file_hashes'])|{'manifest.json'},'ZIP manifest member mismatch')
        require(all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in names),'Unsafe ZIP path')
        for n,h in m['file_hashes'].items():require(sha(z.read(n))==h,'Hash mismatch: '+n)
        return m,{n:z.read(n) for n in m['file_hashes']}

def load_d2(p):
    require(digest(p)==FROZEN_SHA,'Not the frozen 001_W01 D2 COMPLETE archive; do not mix experiments')
    m,b=open_verified(p); j=lambda n:json.loads(b[n]); c=lambda n:pd.read_csv(io.BytesIO(b[n]),float_precision='round_trip')
    require(m['schema']=='presenceiq-d2-checkpoint-r2' and m['status']=='COMPLETE','D2 not complete')
    sig=j('signature.json');require(sig==m['signature'],'Signature mismatch')
    pr=sig['protocol'];require(pr['tracker']==CFG['tracker'] and pr['match_iou']==CFG['match_iou'] and pr['operating_conf']==CFG['operating_conf'] and all(pr[k]==CFG[k] for k in ['ultralytics','trackeval','lap']),'Frozen baseline settings changed')
    require(j('completion.json')['variants']==VARIANTS and sha(b['candidate_review.json'])==sig['review_sha256'],'Invalid candidate or variant coverage')
    s=j('candidate_review.json'); require(s['window']=='001_W01' and len(s['frames'])==100,'Unexpected review window')
    gt=gt_arrays(s); unknown=[]
    for i,f in enumerate(s['frames'],1):
        require(f['index']==i and f['source_frame']==10821+(i-1)*3 and f['status']=='reviewed' and f['review']['checks']==[True]*3 and f['review']['revision']==f['revision'],'Invalid candidate frame')
        require(len(set(x['id'] for x in f['boxes']))==len(f['boxes']),'Duplicate candidate IDs')
        for x in f['boxes']:
            require(0<=x['x1']<x['x2']<=1920 and 0<=x['y1']<x['y2']<=1080 and x['visibility'] in VIS,'Invalid GT box')
            if x['visibility'] is None:unknown.append((i,x['id']))
    require(sum(map(len,gt))==2322 and unknown==[(79,49),(80,49),(81,49)],'Unexpected candidate labels')
    raw={}; tracks={}; hashes=[]
    for v in VARIANTS:
        rr=[j(f'raw/{v}/{i:03d}.json') for i in range(1,101)]
        require(all(x['frame']==i and x['variant']==v for i,x in enumerate(rr,1)),'Raw frame mapping error')
        h=[x['image_hash'] for x in rr];hashes.append(h);raw[v]=[x['boxes'] for x in rr]
        rc=c(v+'_raw.csv'); flat=pd.DataFrame([dict(frame=i,**x) for i,a in enumerate(raw[v],1) for x in a]);require(np.array_equal(rc[['frame']+RAW].values,flat[['frame']+RAW].values),'Raw JSON/CSV mismatch')
        tf=c(v+'_tracks.csv');tracks[v]=[tf.loc[tf.frame==i,TRACK].to_dict('records') for i in range(1,101)]
        for arr in [raw[v],tracks[v]]:
            for a in arr:
                for x in a:require(all(math.isfinite(x[k]) for k in RAW) and x['class_id']==0 and x['x2']>x['x1'] and x['y2']>x['y1'] and 0<=x['confidence']<=1,'Invalid prediction')
        for a in tracks[v]:require(len({x['track_id'] for x in a})==len(a),'Duplicate output track ID')
        for a in tracks[v]:
            for x in a:require(int(x['track_id'])==x['track_id'] and x['track_id']>0,'Invalid track ID');x['track_id']=int(x['track_id'])
    require(hashes[0]==hashes[1]==hashes[2],'Image hash disagreement across variants')
    print('[INPUT PASS]',len(b),'file hashes; 100 aligned frames per variant; 2322 candidate boxes',flush=True)
    return sig,gt,raw,tracks,c('summary.csv'),j('current_environment.json')

def csv(p,rows):
    p=Path(p);atomic(p,pd.DataFrame(rows).to_csv(index=False).encode())

def pairs_by_frame(a,b):
    return [match(iou(coords(x),coords(y)),CFG['pair_iou']) for x,y in zip(a,b)]

def compare_detections(a,b,va,vb):
    rows=[];frames=[]
    for f,(x,y) in enumerate(zip(a,b),1):
        m=iou(coords(x),coords(y));pairs=match(m,CFG['pair_iou']);ia={i for i,j in pairs};ib={j for i,j in pairs}
        for i,j in pairs:
            u,v=x[i],y[j];rows.append(dict(pair=va+'__'+vb,frame=f,a_index=i,b_index=j,status='matched',iou=float(m[i,j]),a_conf=u['confidence'],b_conf=v['confidence'],confidence_delta=v['confidence']-u['confidence'],max_coord_delta=max(abs(u[k]-v[k]) for k in XY),cross_operating=int((u['confidence']>=CFG['operating_conf'])!=(v['confidence']>=CFG['operating_conf']))))
        for i,u in enumerate(x):
            if i not in ia:rows.append(dict(pair=va+'__'+vb,frame=f,a_index=i,b_index=None,status='a_only',a_conf=u['confidence']))
        for j,v in enumerate(y):
            if j not in ib:rows.append(dict(pair=va+'__'+vb,frame=f,a_index=None,b_index=j,status='b_only',b_conf=v['confidence']))
        frames.append(dict(pair=va+'__'+vb,frame=f,a_count=len(x),b_count=len(y),matched=len(pairs),a_only=len(x)-len(pairs),b_only=len(y)-len(pairs),a_operating=sum(u['confidence']>=CFG['operating_conf'] for u in x),b_operating=sum(v['confidence']>=CFG['operating_conf'] for v in y)))
    return pd.DataFrame(rows),pd.DataFrame(frames)

def track_observations(gt,pred,variant):
    rows=[];hist={}
    for f,(a,b) in enumerate(zip(gt,pred),1):
        mat=iou(coords(a),coords(b)); mp={j:i for i,j in match(mat,CFG['match_iou'])};over=iou(coords(b),coords(b));np.fill_diagonal(over,0)
        for j,x in enumerate(b):
            tid=x['track_id'];past=hist.get(tid,[]);prev=past[-1] if past else None; conf=x['confidence'];age=f-past[0][0]+1 if past else 1
            rows.append(dict(variant=variant,frame=f,track_id=tid,matched=int(j in mp),candidate_id=a[mp[j]]['id'] if j in mp else None,match_iou=float(mat[mp[j],j]) if j in mp else None,confidence=conf,age_frames=age,observations_so_far=len(past)+1,gap_frames=f-prev[0]-1 if prev else 0,emission_fraction=(len(past)+1)/age,prev_box_iou=float(iou(coords([prev[1]]),coords([x]))[0,0]) if prev else None,confidence_mean_last5=float(np.mean([v['confidence'] for _,v in past[-4:]]+[conf])),confidence_std_last5=float(np.std([v['confidence'] for _,v in past[-4:]]+[conf])),max_other_track_iou=float(over[j].max()) if len(b) else 0,**{k:x[k] for k in XY}))
            hist.setdefault(tid,[]).append((f,x))
    return pd.DataFrame(rows)

def trajectory_summary(o):
    return o.groupby(['variant','track_id']).agg(first_frame=('frame','min'),last_frame=('frame','max'),observations=('frame','size'),matched=('matched','sum'),mean_confidence=('confidence','mean')).reset_index().assign(unmatched=lambda x:x.observations-x.matched,matched_fraction=lambda x:x.matched/x.observations)

def auc(labels,scores):
    # Mann-Whitney rank AUC with ties; descriptive only, no train/test split.
    from scipy.stats import rankdata
    y=np.asarray(labels,int);s=np.asarray(scores,float);ok=np.isfinite(s);y=y[ok];s=s[ok];n=int(y.sum());m=len(y)-n
    return float((rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*m)) if n and m else None

def deps():
    specs={k:CFG[k] for k in ['ultralytics','trackeval','lap']}
    for k,v in specs.items():
        if version(k)!=v:
            require(CFG['install_dependencies'],k+' missing or wrong version')
            require(k not in sys.modules,'Restart runtime before changing '+k)
            subprocess.check_call([sys.executable,'-m','pip','install','-q',k+'=='+v]+(['--no-deps'] if k=='trackeval' else []))
    require(all(version(k)==v for k,v in specs.items()),'Pinned dependency mismatch')
    import torch,cv2
    torch.set_num_threads(1)
    return dict(python=sys.version,platform=platform.platform(),**{k:version(k) for k in ['torch','numpy','scipy','pandas','ultralytics','trackeval','lap','opencv-python']},cv2=cv2.__version__,torch_threads=torch.get_num_threads())

def replay_compare(actual,expected):
    # IDs, emitted set, and values must reproduce. Float tolerance is declared and fixed.
    out=[]
    for f,(a,b) in enumerate(zip(actual,expected),1):
        x={r['track_id']:r for r in a};y={r['track_id']:r for r in b};ids=x.keys()&y.keys()
        dx=max((abs(x[i][k]-y[i][k]) for i in ids for k in XY),default=0);dc=max((abs(x[i]['confidence']-y[i]['confidence']) for i in ids),default=0)
        out.append(dict(frame=f,actual_count=len(a),expected_count=len(b),actual_only=len(x.keys()-y.keys()),expected_only=len(y.keys()-x.keys()),max_coord_delta=dx,max_conf_delta=dc,passed=set(x)==set(y) and dx<=CFG['coord_tol_px'] and dc<=CFG['confidence_tol'] and all(x[i]['class_id']==y[i]['class_id'] for i in ids)))
    return out


# All experimental choices below are development-only; no test labels used.
def causal_filter(tracks,job):
    # Filters do not modify tracker state, do not use GT, do not backfill past frames.
    # Mean uses up to five emitted observations, not five consecutive frames.
    hist={};out=[]
    for f,rows in enumerate(tracks,1):
        kept=[]
        for b in rows:
            tid=b['track_id'];h=hist.get(tid,dict(last=0,run=0,conf=[]));h['run']=h['run']+1 if h['last']==f-1 else 1;h['last']=f;h['conf']=(h['conf']+[b['confidence']])[-5:];hist[tid]=h
            kind=job['filter'];ok=(b['confidence']>=job['threshold']) if kind=='confidence' else (float(np.mean(h['conf']))>=job['threshold']) if kind=='mean5' else h['run']>=job['length']
            if ok:kept.append(dict(b))
        out.append(kept)
    return out

def archive(work,out,sig,status):
    paths={str(p.relative_to(work)):p for p in sorted(work.rglob('*')) if p.is_file() and not p.name.endswith('.tmp')}
    m=dict(schema='presenceiq-v134-checkpoint-v1',signature=sig,status=status,file_hashes={n:digest(p) for n,p in paths.items()})
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,p in paths.items():z.write(p,n)
        z.writestr('manifest.json',jb(m))
    tmp.replace(out);print('[ZIP]',out,round(out.stat().st_size/2**20,2),'MiB',flush=True);return out

def restore(r,work,sig):
    if r is None:return
    m,b=open_verified(r);require(m['schema']=='presenceiq-v134-checkpoint-v1' and m['signature']==sig,'Resume signature/environment mismatch; use same pinned environment')
    for n,data in b.items():
        p=work/n
        # Derived tables are regenerated, not used to skip jobs.
        if p.exists() and p.read_bytes()!=data:
            require(n in ['completion.json','research_results.pkl','summary.csv','error.json','precision_gap.csv','stress_sensitivity.csv','baseline_comparisons.csv'],'Local checkpoint conflict: '+n)
            continue
        atomic(p,data)
    print('[RESUME]',len(b),'verified artifacts',flush=True)


# Fixed, untrained development settings. No annotation values enter policy functions.
POLICY=dict(history_iou=.50, support_conf=.25, support_length=3,
            precision_scale=.005, margin_center=.30, margin_width=.15,
            precision_weight=.025, temporal_weight=.025, base_birth=.30,
            max_birth=.35, review_risk=.60, stress_delta=.005)
METHODS={
 'B0': 'Original ByteTrack', 'B1': 'New threshold .35',
 'B2': 'High and new thresholds .35', 'B3': 'Output confidence .30',
 'B4': 'Output trailing mean5 .30', 'B5': 'New threshold .30 (matched control)',
 'P1': 'Dual precision risk only, score penalty',
 'P2': 'Temporal risk only, score penalty',
 'P3': 'Dual combined PATU, score penalty',
 'P4': 'Single precision proxy + temporal risk, score penalty',
 'P5': 'Dual combined risk, adaptive frame-level birth threshold only'}
GPU=['GPU_FP32','GPU_FP16']

def acquire():
    p=Path(CFG['input_zip']);q=Path(CFG['d4_zip']);r=Path(CFG['resume_zip']) if CFG['resume_zip'] else None
    if not p.is_file() or not q.is_file() or (r is not None and not r.is_file()):
        from google.colab import files
        print('Upload D2 COMPLETE and D4 COMPLETE ZIPs; optional V13.4 checkpoint.',flush=True)
        for name in files.upload():
            f=Path(name).resolve()
            with zipfile.ZipFile(f) as z:k=json.loads(z.read('manifest.json'))['schema']
            if k=='presenceiq-d2-checkpoint-r2':p=f
            elif k=='presenceiq-d4-checkpoint-v1':q=f
            elif k=='presenceiq-v134-checkpoint-v1':r=f
            else:raise RuntimeError('Unexpected archive: '+name)
    require(p.is_file() and q.is_file(),'D2 and D4 required');require(r is None or r.is_file(),'Resume ZIP missing')
    return p,q,r

def load_d4(q,p):
    require(digest(q)==D4_SHA,'Not frozen D4 archive')
    m,b=open_verified(q);s=m['signature'];c=json.loads(b['completion.json'])
    require(m['schema']=='presenceiq-d4-checkpoint-v1' and m['status']=='COMPLETE' and c['completed']==c['planned']==114 and c['status']=='COMPLETE','D4 incomplete')
    require(s['d2_sha256']==digest(p) and s['d3_sha256']==D3_SHA,'D4 provenance mismatch')
    require(s['protocol']['tracker']==CFG['tracker'],'D4 tracker mismatch')
    records={}
    for n,data in b.items():
        if n.startswith('experiments/') and n.endswith('/result.json'):
            x=json.loads(data);dest=n.rsplit('/',1)[0];require(x['name']==dest.split('/')[-1],'D4 name mismatch')
            for k,h in x['artifact_hashes'].items():require(sha(b[dest+'/'+k])==h,'D4 nested hash mismatch')
            records[x['name']]=x
    require(len(records)==114,'D4 result coverage mismatch')
    print('[D4 PASS]',len(b),'hashes;',len(records),'experiments',flush=True)
    return records,s

def stress(raw,kind):
    # Synthetic perturbation, not simulated hardware or measured roundoff.
    a=copy.deepcopy(raw)
    if kind=='clean':return a
    d=POLICY['stress_delta']*(1 if kind=='plus' else -1)
    for rows in a:
        for b in rows:
            if .20<=b['confidence']<=.40:b['confidence']=float(np.float32(np.clip(b['confidence']+d,0,1)))
    return a

def policy_input(primary,donor,method):
    """Current + past raw proposals only. Same-frame paired matching optional.
    Proposal streaks are local geometric support, not person identities or tracker state.
    P1-P4 change scores before native ByteTrack, so can affect association AND births.
    P5 changes only the frame-global new-track threshold, not scores.
    """
    require(method in ['P1','P2','P3','P4','P5'],'Unknown policy')
    dual=method in ['P1','P3','P5'];require(not dual or donor is not None and len(primary)==len(donor),'Paired input missing')
    p=POLICY;prev=[];prev_hist=[];out=[];audit=[];births=[]
    for f,rows in enumerate(primary,1):
        m=iou(coords(prev),coords(rows));pm={j:i for i,j in match(m,p['history_iou'])}
        dm=iou(coords(rows),coords(donor[f-1])) if dual else None
        dp=dict(match(dm,p['history_iou'])) if dual else {}
        cur=[];hist=[];frame_risk=[]
        for j,b in enumerate(rows):
            c=float(b['confidence']);i=pm.get(j);prior=prev_hist[i] if i is not None else None
            run=(prior['run'] if prior else 0)+1 if c>=p['support_conf'] else 0
            past_iou=float(m[i,j]) if i is not None else 0.
            ema=(.5*prior['ema']+.5*c) if prior else c
            hist.append(dict(run=run,ema=ema))
            # Robustness risk is high if there is little consecutive support or geometry agreement.
            support=min(run/p['support_length'],1.)
            temporal=1.-(.7*support+.3*past_iou)
            # Risk only applies in the score band; high-confidence boxes are left unchanged.
            margin=max(0.,1.-abs(c-p['margin_center'])/p['margin_width'])
            donor_score=None;disagreement=None;paired_iou=None
            if dual:
                k=dp.get(j)
                if k is None:precision=1.
                else:
                    donor_score=float(donor[f-1][k]['confidence']);disagreement=abs(c-donor_score);paired_iou=float(dm[j,k]);precision=min(disagreement/p['precision_scale'],1.)
            elif method=='P4':
                # A single-stream threshold-proximity proxy, NOT measured numerical disagreement.
                precision=max(0.,1.-min(abs(c-.25),abs(c-p['base_birth']))/.05)
            else:precision=0.
            use_p=method in ['P1','P3','P4','P5'];use_t=method in ['P2','P3','P4','P5']
            penalty=margin*((p['precision_weight']*precision if use_p else 0)+(p['temporal_weight']*temporal if use_t else 0))
            risk=margin*((precision if use_p else 0)+(temporal if use_t else 0))/(int(use_p)+int(use_t))
            # Avoid using any GT or future frames. Never increase confidence.
            adjusted=c if method=='P5' or penalty==0 else float(np.float32(max(0.,c-penalty)))
            x=dict(b,confidence=adjusted);cur.append(x)
            if .25<=c<=.40 and run<p['support_length']:frame_risk.append(risk)
            audit.append(dict(frame=f,index=j,original_conf=c,adjusted_conf=adjusted,margin=margin,precision_risk=precision,temporal_risk=temporal,risk=risk,review_flag=int(risk>=p['review_risk']),support_run=run,past_iou=past_iou,causal_ema=ema,donor_conf=donor_score,abs_precision_delta=disagreement,paired_iou=paired_iou,**{k:b[k] for k in XY}))
        births.append(p['base_birth']+(p['max_birth']-p['base_birth'])*max(frame_risk,default=0.) if method=='P5' else p['base_birth'])
        out.append(cur);prev=rows;prev_hist=hist
    return out,audit,births

def plan():
    jobs=[]
    for v in GPU:
        for method in METHODS:jobs.append(dict(name=f'{v}__{method}__clean',base=v,method=method,stress='clean'))
        for k in ['plus','minus']:
            for method in ['B0','B1','B2','B5','P3','P4','P5']:jobs.append(dict(name=f'{v}__{method}__{k}',base=v,method=method,stress=k))
    require(len(jobs)==50,'Plan mismatch');return jobs

def prepare(job,raw):
    v=job['base'];m=job['method'];primary=stress(raw[v],job['stress']);tr=dict(CFG['tracker']);audit=[];birth=None
    if m=='B1':tr['new_track_thresh']=.35
    if m=='B2':tr.update(track_high_thresh=.35,new_track_thresh=.35)
    if m=='B5' or m.startswith('P'):tr['new_track_thresh']=POLICY['base_birth']
    if m.startswith('P'):
        donor=raw[GPU[1-GPU.index(v)]] if m in ['P1','P3','P5'] else None
        # Stress perturbs the primary only; dual stream remains unperturbed reference.
        primary,audit,bt=policy_input(primary,donor,m)
        if m=='P5':birth=bt
    return primary,tr,audit,birth

def assert_policy(raw):
    for v in GPU:
        donor=raw[GPU[1-GPU.index(v)]]
        for m in ['P1','P2','P3','P4','P5']:
            d=donor if m in ['P1','P3','P5'] else None
            a,log,t=policy_input(raw[v],d,m);short,logs,ts=policy_input(raw[v][:20],d[:20] if d else None,m)
            require(a[:20]==short and log[:len(logs)]==logs and t[:20]==ts,'Future leakage test failed')
            require(len(a)==len(raw[v]) and all(len(x)==len(y) for x,y in zip(a,raw[v])),'Membership changed')
            require(all(all(x[k]==y[k] for k in XY+['class_id']) and 0<=x['confidence']<=y['confidence'] for aa,bb in zip(a,raw[v]) for x,y in zip(aa,bb)),'Policy geometry/score invalid')
            require(all(POLICY['base_birth']<=x<=POLICY['max_birth'] for x in t),'Birth threshold out of range')
            if m=='P5':require(a==raw[v],'Birth-only method changed scores')
            if m in ['P2','P4']:require(policy_input(raw[v],donor,m)==(a,log,t),'Single-stream donor dependency')
    print('[POLICY PASS] prefix invariance, geometry, membership, score bounds, single-stream independence',flush=True)

def control_reference(v,m,archive_rows,d4):
    if m=='B0':return archive_rows.loc[archive_rows.stage==v+'_BYTETRACK'].iloc[0].to_dict()
    suffix={'B1':'NEW_TRACK_0.35','B2':'HIGH_NEW_0.35','B3':'OUTPUT_CONF_0.30','B4':'OUTPUT_MEAN5_0.30','B5':'NEW_TRACK_0.30'}.get(m)
    return d4[v+'__'+suffix] if suffix else None

def summarize(work,summary,sig,status,jobs):
    dump(work/'completion.json',dict(status=status,completed=len(summary),planned=len(jobs),claim='development prototype only'))
    atomic(work/'research_results.pkl',pickle.dumps(dict(signature=sig,results=summary),protocol=4))
    if not summary:return
    t=pd.DataFrame(summary);csv(work/'summary.csv',t)
    keys=['fp','fn','count_mae','HOTA','IDF1','recall','total_errors']
    pairs=[];sens=[]
    for (m,k),g in t.groupby(['method','stress']):
        if len(g)==2:
            a=g[g.base=='GPU_FP32'].iloc[0];b=g[g.base=='GPU_FP16'].iloc[0]
            pairs.append(dict(method=m,stress=k,**{f'abs_delta_{x}':abs(a[x]-b[x]) for x in keys}))
    for (v,m),g in t.groupby(['base','method']):
        if set(g.stress)=={'clean','plus','minus'}:
            a=g[g.stress=='clean'].iloc[0];q=g[g.stress!='clean'];sens.append(dict(base=v,method=m,**{f'max_abs_delta_{x}':float((q[x]-a[x]).abs().max()) for x in keys},worst_mae=float(g.count_mae.max()),worst_total_errors=int(g.total_errors.max()),min_recall=float(g.recall.min())))
    if pairs:csv(work/'precision_gap.csv',pairs)
    if sens:csv(work/'stress_sensitivity.csv',sens)
    comparisons=[]
    for _,a in t[t.method.str.startswith('P')].iterrows():
        for baseline in ['B0','B1','B2','B5']:
            b=t[(t.base==a.base)&(t.stress==a.stress)&(t.method==baseline)]
            if len(b):
                b=b.iloc[0];comparisons.append(dict(base=a.base,stress=a.stress,method=a.method,baseline=baseline,**{f'delta_{x}':a[x]-b[x] for x in keys},recall_preserved=bool(a.fn<=b.fn),pareto_fp_fn=bool(a.fp<=b.fp and a.fn<=b.fn and (a.fp<b.fp or a.fn<b.fn))))
    if comparisons:csv(work/'baseline_comparisons.csv',comparisons)

def run_job(work,job,raw,gt,tracks,archived,d4):
    dest=work/'experiments'/job['name'];done=dest/'result.json';m=job['method'];v=job['base'];a,tr,log,birth=prepare(job,raw)
    ih=sha(jb(dict(raw=a,tracker=tr,birth=birth)));jh=sha(jb(job))
    if done.exists():
        rec=read(done);require(rec['job_hash']==jh and rec['input_hash']==ih,'Resume input mismatch')
        for n,h in rec['artifact_hashes'].items():require(digest(dest/n)==h,'Resume artifact mismatch')
        return rec,False
    start=time.perf_counter()
    if m in ['B3','B4']:
        require(job['stress']=='clean','Filter baseline only clean')
        pred=causal_filter(tracks[v],dict(filter='confidence' if m=='B3' else 'mean5',threshold=.30));n=0;trace=[]
    else:pred,n,trace=track_replay(a,D,tr,birth)
    elapsed=time.perf_counter()-start
    sm,fr,pe,vis=score_frames(gt,pred,CFG['match_iou']);mot,_=eval_mot(gt,pred)
    rec=dict(**job,job_hash=jh,input_hash=ih,**sm,**{k:mot[k] for k in ['HOTA','MOTA','IDF1','DetA','AssA','IDSW','Frag','LocA']},total_errors=sm['fp']+sm['fn'],native_untracked_rows=n,replay_wall_seconds=elapsed,review_flags=sum(x['review_flag'] for x in log),modified_scores=sum(x['original_conf']!=x['adjusted_conf'] for x in log),mean_birth_threshold=float(np.mean(birth)) if birth else tr['new_track_thresh'])
    if job['stress']=='clean':
        ref=control_reference(v,m,archived,d4)
        if ref is not None:require(all(abs(rec[k]-ref[k])<1e-7 for k in ['fp','fn','count_mae','HOTA','MOTA','IDF1']),'Frozen comparator mismatch: '+job['name'])
    csv(dest/'frames.csv',fr);csv(dest/'matches.csv',pe);csv(dest/'visibility.csv',vis);csv(dest/'tracks.csv',[dict(frame=f,**b) for f,rows in enumerate(pred,1) for b in rows]);csv(dest/'state_trace.csv',trace)
    if log:csv(dest/'proposal_risk.csv',log)
    if birth:csv(dest/'birth_thresholds.csv',[dict(frame=i,threshold=x) for i,x in enumerate(birth,1)])
    dump(dest/'job.json',dict(job=job,tracker=tr,policy=POLICY if m.startswith('P') else None));rec['artifact_hashes']={p.name:digest(p) for p in dest.iterdir() if p.is_file() and p.name!='result.json' and not p.name.endswith('.tmp')};dump(done,rec)
    return rec,True

def main():
    print('='*76+'\nPRESENCEIQ V13.4 | PATU PROTOTYPE | CPU | DEVELOPMENT ONLY\n'+'='*76,flush=True)
    require(CFG['max_new_replays'] is None or type(CFG['max_new_replays']) is int and CFG['max_new_replays']>0,'Invalid replay limit')
    require(type(CFG['checkpoint_every']) is int and CFG['checkpoint_every']>0,'Invalid checkpoint frequency')
    if CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    p,q,r=acquire();d2sig,gt,raw,tracks,archived,_=load_d2(p);d4,d4sig=load_d4(q,p);jobs=plan();assert_policy(raw)
    env=deps()
    import types,marshal
    def norm(c):return c.replace(co_filename='',co_firstlineno=1,co_consts=tuple(norm(x) if isinstance(x,types.CodeType) else x for x in c.co_consts))
    code_hash=sha(b''.join(marshal.dumps(norm(f.__code__)) for _,f in sorted(globals().items()) if isinstance(f,types.FunctionType) and f.__module__==__name__))
    sig=dict(version=VERSION,d2_sha256=digest(p),d4_sha256=digest(q),policy=POLICY,methods=METHODS,plan_hash=sha(jb(jobs)),code_hash=code_hash,environment=env,protocol={k:CFG[k] for k in ['tracker','match_iou','pair_iou','operating_conf','coord_tol_px','confidence_tol']})
    work=Path(CFG['work'])/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);restore(r,work,sig);output=Path(CFG['output'])
    dump(work/'experiment_plan.json',jobs);dump(work/'provenance.json',dict(signature=sig,d2_signature=d2sig,d4_signature=d4sig,scope='001_W01 model-assisted candidate development only',unknown_visibility=[[79,49],[80,49],[81,49]],limits=['No named identity or attendance decisions','No future-frame or GT features','Score penalty affects association and activation; P5 only changes frame-level birth threshold','Dual stream requires two inference passes; no inference timing measured here','Single stream precision proxy is not measured numerical uncertainty','Synthetic +/- .005 score stress is not actual hardware error','No independent validation or winner selection','Review flags are proposal-level diagnostics, not calibrated probabilities']))
    summary=[];new=0;status='PARTIAL';err=work/'error.json'
    if err.exists():err.unlink()
    def snap(status):
        summarize(work,summary,sig,status,jobs)
        return archive(work,output/('PresenceIQ_V13_4_PATU_COMPLETE.zip' if status=='COMPLETE' else 'PresenceIQ_V13_4_PATU_checkpoint.zip'),sig,status)
    try:
        gates=[]
        for v in VARIANTS:
            tr,n,trace=track_replay(raw[v],D);g=replay_compare(tr,tracks[v]);mot,_=eval_mot(gt,tr);old=archived.loc[archived.stage==v+'_BYTETRACK'].iloc[0];ok=n==0 and all(x['passed'] for x in g) and all(abs(mot[k]-float(old[k]))<1e-7 for k in ['HOTA','MOTA','IDF1','IDSW','Frag']);csv(work/f'{v}_gate_frames.csv',g);gates.append(dict(variant=v,passed=ok));print('[REPLAY GATE]',v,ok,flush=True)
        csv(work/'replay_gates.csv',gates)
        # Constant schedule must equal the native fixed-threshold comparator.
        for v in GPU:
            cfg=dict(CFG['tracker'],new_track_thresh=POLICY['base_birth'])
            fixed,n1,_=track_replay(raw[v],D,cfg);scheduled,n2,_=track_replay(raw[v],D,cfg,[POLICY['base_birth']]*len(raw[v]))
            ok=n1==n2 and all(x['passed'] for x in replay_compare(fixed,scheduled));gates.append(dict(variant=v+'_constant_schedule',passed=ok));print('[SCHEDULE GATE]',v,ok,flush=True)
        csv(work/'replay_gates.csv',gates)
        if not all(x['passed'] for x in gates):status='REPLAY_EQUIVALENCE_BLOCKED'
        else:
            print('[PLAN]',len(jobs),'evaluations; 22 clean, 28 synthetic stress',flush=True)
            for i,j in enumerate(jobs,1):
                if CFG['max_new_replays'] is not None and new>=CFG['max_new_replays'] and not (work/'experiments'/j['name']/'result.json').exists():break
                rec,fresh=run_job(work,j,raw,gt,tracks,archived,d4);summary.append(rec);new+=int(fresh)
                print(f'[{"NEW" if fresh else "REUSE"} {i}/{len(jobs)}] {j["name"]} FP={rec["fp"]} FN={rec["fn"]} MAE={rec["count_mae"]:.3f} HOTA={rec["HOTA"]:.5f}',flush=True)
                if fresh and new%CFG['checkpoint_every']==0:snap('PARTIAL')
            status='COMPLETE' if len(summary)==len(jobs) else 'PARTIAL'
    except BaseException as e:
        status='PARTIAL_ERROR';dump(err,dict(type=type(e).__name__,message=str(e)));print('[ERROR]',repr(e),flush=True)
    final=snap(status);print('[STATUS]',status,len(summary),'/',len(jobs),flush=True)
    if summary:print(pd.DataFrame(summary)[['name','fp','fn','count_mae','HOTA','IDF1']].to_string(index=False),flush=True)
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(final))

if __name__=='__main__':main()
