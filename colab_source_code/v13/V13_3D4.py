# PresenceIQ V13.3D4 — fine-grained sensitivity and conventional baselines.
# Single-cell Colab. No inference, training, images, or named identity.
from pathlib import Path
import os,sys,json,hashlib,zipfile,math,time,pickle,inspect,subprocess,importlib.metadata as md,io,copy,platform
from types import SimpleNamespace
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
CFG=dict(
    input_zip='/content/PresenceIQ_V13_3D2_R2_COMPLETE.zip',
    d3_zip='/content/PresenceIQ_V13_3D3_COMPLETE.zip',
    resume_zip='', work='/content/presenceiq_v13_3d4', output='/content',
    mount_drive=False, auto_download=True, install_dependencies=True,
    max_new_replays=None, checkpoint_every=10, # None = all; positive = pause after that many new scenarios
    pair_iou=.50, coord_tol_px=.001, confidence_tol=.000001,
    ultralytics='8.4.212', trackeval='1.1.0', lap='0.5.14',
    match_iou=.50, operating_conf=.25,
    tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,
                 new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True),
)
VERSION='D4-v1-frozen-fine-grained'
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


def track_replay(raw,d,tracker=None):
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
def acquire():
    p=Path(CFG['input_zip']);q=Path(CFG['d3_zip']);r=Path(CFG['resume_zip']) if CFG['resume_zip'] else None
    if not p.is_file() or not q.is_file() or (r is not None and not r.is_file()):
        from google.colab import files
        print('Upload D2 COMPLETE + D3 COMPLETE ZIPs; optional D4 checkpoint.',flush=True)
        for name in files.upload():
            f=Path(name).resolve()
            with zipfile.ZipFile(f) as z:m=json.loads(z.read('manifest.json'))
            k=m.get('schema')
            if k=='presenceiq-d2-checkpoint-r2':p=f
            elif k=='presenceiq-d3-checkpoint-v1':q=f
            elif k=='presenceiq-d4-checkpoint-v1':r=f
            else:raise RuntimeError('Unexpected archive: '+name)
    require(p.is_file() and q.is_file(),'Both D2 and D3 COMPLETE ZIPs required')
    require(r is None or r.is_file(),'Resume ZIP missing');return p,q,r

def validate_d3(q,p):
    require(digest(q)==D3_SHA,'D3 is not the frozen audited archive')
    m,b=open_verified(q);s=m['signature'];require(m['schema']=='presenceiq-d3-checkpoint-v1' and m['status']=='COMPLETE' and s['input_sha256']==digest(p),'D3 provenance mismatch')
    require(s['protocol']['tracker']==CFG['tracker'],'Tracker protocol differs')
    c=json.loads(b['completion.json']);require(c['completed_replays']==c['planned_replays']==36 and c['status']=='COMPLETE','D3 incomplete')
    g=pd.read_csv(io.BytesIO(b['replay_gates.csv']));require(set(g.variant)==set(VARIANTS) and g.passed.eq(True).all(),'D3 replay gate failure')
    results={}
    for name,data in b.items():
        if name.startswith('replays/') and name.endswith('/result.json'):
            rec=json.loads(data);dest=name.rsplit('/',1)[0];require(rec['name']==dest.split('/')[-1],'Replay name mismatch')
            for n,h in rec['artifact_hashes'].items():require(sha(b[dest+'/'+n])==h,'Nested D3 hash mismatch')
            results[rec['name']]=rec
    require(len(results)==36,'D3 replay coverage mismatch')
    print('[D3 PASS]',len(b),'file hashes; 36 replay records',flush=True)
    return results,s

def make_plan(raw):
    A,B=raw['GPU_FP32'],raw['GPU_FP16']; pp=pairs_by_frame(A,B); pairs=[];targets=[]
    for f,ps in enumerate(pp,1):
        for i,j in ps:
            a,b=A[f-1][i],B[f-1][j];ac,bc=a['confidence'],b['confidence'];cross=(ac>=.25)!=(bc>=.25)
            row=dict(frame=f,a_index=i,b_index=j,a_conf=ac,b_conf=bc,delta=bc-ac,iou=float(iou(coords([a]),coords([b]))[0,0]),a_margin_high=ac-.25,b_margin_high=bc-.25,a_margin_low=ac-.10,b_margin_low=bc-.10,cross_high=cross,cross_low=(ac>.10)!=(bc>.10))
            pairs.append(row)
            if (f<=10 and min(abs(ac-.25),abs(bc-.25))<=.01) or cross:targets.append(row)
    require([(t['frame'],t['a_index'],t['b_index']) for t in targets if t['cross_high']]==[(6,23,23),(21,24,24),(30,24,24)],'Critical pair mismatch')
    require(len(targets)==11,'Unexpected near-threshold target count')
    jobs=[]
    def add(name,base,group,**kwargs):jobs.append(dict(name=base+'__'+name,base=base,group=group,**kwargs))
    for v,w in [('GPU_FP32','GPU_FP16'),('GPU_FP16','GPU_FP32')]:
        add('ALL_CONFIDENCE',v,'control',donor=w,mode='confidence',frames=list(range(1,101)))
        for f in range(1,11):
            add(f'FRAME_{f:03d}_ALL',v,'frame_all',donor=w,mode='all',frames=[f])
            add(f'FRAME_{f:03d}_CONF',v,'frame_confidence',donor=w,mode='confidence',frames=[f])
        for t in targets:
            i,j=(t['a_index'],t['b_index']) if v=='GPU_FP32' else (t['b_index'],t['a_index'])
            add(f'SINGLE_F{t["frame"]:03d}_I{i:02d}',v,'single_confidence',donor=w,mode='single',frames=[t['frame']],index=i,donor_index=j)
        # Absolute replacement scores on the matched frame-6 detection; include exact float32 threshold.
        for c in [.245,.248,.2499,.25,.2501,.252,.255]:
            add(f'F006_SCORE_{c:.4f}',v,'score_sweep',mode='score',frames=[6],index=23,score=c)
        for c in [.26,.28,.30,.35]:
            add(f'NEW_TRACK_{c:.2f}',v,'tracker_new_threshold',mode='tracker',tracker=dict(CFG['tracker'],new_track_thresh=c))
        for c in [.28,.30,.35]:
            add(f'HIGH_NEW_{c:.2f}',v,'tracker_high_new',mode='tracker',tracker=dict(CFG['tracker'],track_high_thresh=c,new_track_thresh=c))
        for c in [.30,.35,.40,.45]:
            add(f'OUTPUT_CONF_{c:.2f}',v,'baseline_current_confidence',mode='filter',filter='confidence',threshold=c)
            add(f'OUTPUT_MEAN5_{c:.2f}',v,'baseline_temporal_confidence',mode='filter',filter='mean5',threshold=c)
        for n in [2,3,5]:
            add(f'OUTPUT_CONFIRM_{n}',v,'baseline_confirmation',mode='filter',filter='confirmation',length=n)
    require(len(jobs)==114 and len({j['name'] for j in jobs})==114,'Plan coverage mismatch')
    return sorted(jobs,key=lambda j:j['group']!='control'),pairs,targets,pp

def replay_input(job,raw,pp):
    v=job['base'];base=raw[v];mode=job['mode'];a=copy.deepcopy(base)
    if mode in ('tracker','filter'):return a
    if mode=='score':
        a[job['frames'][0]-1][job['index']]['confidence']=float(np.float32(job['score']));return a
    donor=raw[job['donor']]
    for f in job['frames']:
        if mode=='all':a[f-1]=copy.deepcopy(donor[f-1]);continue
        if mode=='single':a[f-1][job['index']]['confidence']=donor[f-1][job['donor_index']]['confidence'];continue
        require(mode=='confidence','Unexpected intervention mode')
        pairs=pp[f-1] if v=='GPU_FP32' else [(j,i) for i,j in pp[f-1]]
        for i,j in pairs:a[f-1][i]['confidence']=donor[f-1][j]['confidence']
    return a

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
    m=dict(schema='presenceiq-d4-checkpoint-v1',signature=sig,status=status,file_hashes={n:digest(p) for n,p in paths.items()})
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,p in paths.items():z.write(p,n)
        z.writestr('manifest.json',jb(m))
    tmp.replace(out);print('[ZIP]',out,round(out.stat().st_size/2**20,2),'MiB',flush=True);return out

def restore(r,work,sig):
    if r is None:return
    m,b=open_verified(r);require(m['schema']=='presenceiq-d4-checkpoint-v1' and m['signature']==sig,'Resume signature/environment mismatch; use same pinned environment')
    for n,data in b.items():
        p=work/n
        # Derived tables are regenerated, not used to skip jobs.
        if p.exists() and p.read_bytes()!=data:
            require(n in ['completion.json','research_results.pkl','summary.csv','error.json'],'Local checkpoint conflict: '+n)
            continue
        atomic(p,data)
    print('[RESUME]',len(b),'verified artifacts',flush=True)

def output_record(work,job,arr,raw,gt,tr,n,trace,archived,baseline,d3):
    name=job['name'];v=job['base'];dest=work/'experiments'/name;done=dest/'result.json';ih=sha(jb(arr));jh=sha(jb(job));old=archived.loc[archived.stage==v+'_BYTETRACK'].iloc[0]
    sm,fr,pe,vis=score_frames(gt,tr,CFG['match_iou']);mot,_=eval_mot(gt,tr)
    obs=track_observations(gt,tr,name);life=trajectory_summary(obs)
    changed=[i for i,(a,b) in enumerate(zip(raw[v],arr),1) if a!=b]
    base_rows=track_observations(gt,baseline[v],v);base_un=base_rows.groupby('frame').matched.agg(lambda x:int((x==0).sum())).reindex(range(1,101),fill_value=0)
    fr['baseline_fp']=base_un.to_numpy();fr['delta_fp']=fr.fp-fr.baseline_fp
    altered=fr.loc[fr.delta_fp!=0,'frame'].tolist();after=max(job.get('frames',[]),default=0)
    rec=dict(name=name,base=v,group=job['group'],mode=job['mode'],job_hash=jh,input_hash=ih,changed_frames=changed,untracked_native_return_rows=n,**sm,**{k:mot[k] for k in ['HOTA','MOTA','IDF1','DetA','AssA','IDSW','Frag','LocA']},delta_fp=sm['fp']-int(old.fp),delta_fn=sm['fn']-int(old.fn),delta_mae=sm['count_mae']-float(old.count_mae),delta_hota=mot['HOTA']-float(old.HOTA),fp_changed_frames=len(altered),first_fp_change=min(altered,default=None),last_fp_change=max(altered,default=None),post_intervention_delta_fp=int(fr.loc[fr.frame>after,'delta_fp'].sum()) if after else None)
    if job['group']=='control':
        old3=d3[v+'__FROM__'+job['donor']+'__confidence'];require(all(abs(rec[k]-old3[k])<1e-7 for k in ['fp','fn','count_mae','HOTA','IDF1','MOTA']),'D3 confidence control mismatch')
    csv(dest/'frames.csv',fr);csv(dest/'matches.csv',pe);csv(dest/'visibility.csv',vis);csv(dest/'tracks.csv',[dict(frame=f,**b) for f,a in enumerate(tr,1) for b in a]);csv(dest/'lifetimes.csv',life)
    if trace is not None:csv(dest/'state_trace.csv',trace)
    dump(dest/'job.json',job)
    rec['artifact_hashes']={f.name:digest(f) for f in dest.iterdir() if f.is_file() and f.name!='result.json' and not f.name.endswith('.tmp')};dump(done,rec);return rec

def freeze_design(work,summary,complete):
    # No threshold selected and no PATU fit; design specification only.
    dump(work/'PATU_design_spec.json',dict(status='DIAGNOSTICS_COMPLETE_DESIGN_ONLY' if complete else 'PROVISIONAL',hypothesis='confidence margins and temporal confirmation can reduce precision-sensitive track activation',inputs='current/past confidence, threshold margin, consecutive support; optional paired precision disagreement as diagnostic or explicitly costed dual-inference feature',comparators=['unchanged ByteTrack','current confidence output filtering','causal five-observation confidence mean','causal consecutive-output confirmation','new-track threshold tuning','joint high/new threshold tuning'],constraints=['No named identity or attendance decisions','No future-frame evidence in online scoring','Unknown visibility stays in overall metrics','No label-dependent runtime features','No tuning on independent test windows','Report latency including extra inference if used'],next='independently review additional development and held-out windows; freeze policy and operating points before held-out evaluation',warning='001_W01 is a model-assisted development window; repeated interventions are not independent samples; no single best threshold or general FP16 claim selected'))
    if summary:
        t=pd.DataFrame(summary);cols=['name','base','group','fp','fn','count_mae','HOTA','IDF1','delta_fp','delta_fn','delta_mae','delta_hota']
        csv(work/'conventional_baselines.csv',t[t.group.str.startswith(('baseline_','tracker_'))][cols]);csv(work/'mechanism_results.csv',t[~t.group.str.startswith(('baseline_','tracker_'))][cols+['first_fp_change','last_fp_change','post_intervention_delta_fp']])

def main():
    print('='*76+'\nPRESENCEIQ V13.3D4 | CPU ONLY | DEVELOPMENT DIAGNOSTICS\n'+'='*76,flush=True)
    require(CFG['max_new_replays'] is None or type(CFG['max_new_replays']) is int and CFG['max_new_replays']>0,'Invalid replay limit');require(type(CFG['checkpoint_every']) is int and CFG['checkpoint_every']>0,'Invalid checkpoint frequency')
    if CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    p,q,r=acquire();d2sig,gt,raw,tracks,archived,oldenv=load_d2(p);d3,d3sig=validate_d3(q,p);jobs,pairs,targets,pp=make_plan(raw)
    root=Path(CFG['work']);root.mkdir(parents=True,exist_ok=True);output=Path(CFG['output']);
    protocol={k:CFG[k] for k in ['pair_iou','coord_tol_px','confidence_tol','ultralytics','trackeval','lap','match_iou','operating_conf','tracker']}
    # Code identity ignores file paths and line numbers; resume requires same Python/dependency environment.
    import types,marshal
    def norm(c):return c.replace(co_filename='',co_firstlineno=1,co_consts=tuple(norm(x) if isinstance(x,types.CodeType) else x for x in c.co_consts))
    code_hash=sha(b''.join(marshal.dumps(norm(f.__code__)) for n,f in sorted(globals().items()) if isinstance(f,types.FunctionType) and f.__module__==__name__))
    sig=dict(version=VERSION,d2_sha256=digest(p),d3_sha256=digest(q),protocol=protocol,plan_hash=sha(jb(jobs)),code_hash=code_hash,environment=None)
    try:env=deps()
    except Exception as e:
        work=root/'setup_blocked';work.mkdir(exist_ok=True);dump(work/'completion.json',dict(status='SETUP_BLOCKED',message=str(e)));csv(work/'threshold_margins.csv',pairs);csv(work/'single_confidence_targets.csv',targets);final=archive(work,output/'PresenceIQ_V13_3D4_SETUP_BLOCKED.zip',sig,'SETUP_BLOCKED');print('[BLOCKED]',str(e),flush=True)
        if CFG['auto_download']:
            from google.colab import files
            files.download(str(final))
        return
    sig['environment']=env;work=root/sha(jb(sig))[:16];work.mkdir(exist_ok=True);restore(r,work,sig)
    dump(work/'provenance.json',dict(signature=sig,d2_signature=d2sig,d3_signature=d3sig,scope='single development candidate window; post-NMS interventions; no inference or training',unknown_visibility=[[79,49],[80,49],[81,49]],limitations='no independent labels; threshold and confidence interventions can be off-manifold; state traces are not assignment-matrix traces; filters only change emitted outputs, not internal state'))
    csv(work/'threshold_margins.csv',pairs);csv(work/'single_confidence_targets.csv',targets);dump(work/'experiment_plan.json',jobs)
    print('[PLAN]',len(jobs),'experiments; groups:',dict(Counter(j['group'] for j in jobs)),flush=True)
    summary=[];new=0;status='PARTIAL';checkpoint=output/'PresenceIQ_V13_3D4_checkpoint.zip';error=work/'error.json'
    if error.exists():error.unlink()
    def snapshot(status,pack=True):
        freeze_design(work,summary,status=='COMPLETE');dump(work/'completion.json',dict(status=status,completed=len(summary),planned=len(jobs),claim='development only'))
        atomic(work/'research_results.pkl',pickle.dumps(dict(signature=sig,results=summary,targets=targets),protocol=4))
        if summary:csv(work/'summary.csv',summary)
        if pack:return archive(work,output/'PresenceIQ_V13_3D4_COMPLETE.zip' if status=='COMPLETE' else checkpoint,sig,status)
    try:
        gates=[]
        for v in VARIANTS:
            tr,n,trace=track_replay(raw[v],D);g=replay_compare(tr,tracks[v]);mot,_=eval_mot(gt,tr);old=archived.loc[archived.stage==v+'_BYTETRACK'].iloc[0];ok=n==0 and all(x['passed'] for x in g) and all(abs(mot[k]-float(old[k]))<1e-7 for k in ['HOTA','MOTA','IDF1','IDSW','Frag'])
            csv(work/f'{v}_gate_frames.csv',g);csv(work/f'{v}_baseline_state_trace.csv',trace);gates.append(dict(variant=v,passed=ok,untracked_rows=n));print('[REPLAY GATE]',v,ok,flush=True)
        csv(work/'replay_gates.csv',gates)
        if not all(g['passed'] for g in gates):status='REPLAY_EQUIVALENCE_BLOCKED'
        else:
            for i,job in enumerate(jobs,1):
                name=job['name'];v=job['base'];arr=replay_input(job,raw,pp);dest=work/'experiments'/name;done=dest/'result.json'
                if done.exists():
                    rec=read(done);require(rec['job_hash']==sha(jb(job)) and rec['input_hash']==sha(jb(arr)),'Cached experiment input mismatch')
                    for n,h in rec['artifact_hashes'].items():require(digest(dest/n)==h,'Cached artifact mismatch')
                    action='REUSE'
                else:
                    if CFG['max_new_replays'] is not None and new>=CFG['max_new_replays']:break
                    if job['mode']=='filter':tr=causal_filter(tracks[v],job);n=0;trace=None
                    else:tr,n,trace=track_replay(arr,D,job.get('tracker'))
                    rec=output_record(work,job,arr,raw,gt,tr,n,trace,archived,tracks,d3);new+=1;action='NEW'
                summary.append(rec);print(f'[{action} {i}/{len(jobs)}] {name} | FP={rec["fp"]} FN={rec["fn"]} MAE={rec["count_mae"]:.3f} HOTA={rec["HOTA"]:.5f}',flush=True)
                if action=='NEW' and new%CFG['checkpoint_every']==0:snapshot('PARTIAL')
            status='COMPLETE' if len(summary)==len(jobs) else 'PARTIAL'
    except BaseException as e:
        status='PARTIAL_ERROR';dump(error,dict(type=type(e).__name__,message=str(e)));print('[ERROR]',repr(e),flush=True)
    final=snapshot(status);print('[STATUS]',status,len(summary),'/',len(jobs),flush=True)
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(final))

if __name__=='__main__':main()
