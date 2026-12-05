# PresenceIQ V13.3D3 — offline temporal uncertainty / counterfactual replay.
# Single-cell Colab. No inference, training, images, or named identity.
from pathlib import Path
import os,sys,json,hashlib,zipfile,math,time,pickle,inspect,subprocess,importlib.metadata as md,io,copy,platform
from types import SimpleNamespace
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
CFG=dict(
    input_zip='/content/PresenceIQ_V13_3D2_R2_COMPLETE.zip',
    resume_zip='', work='/content/presenceiq_v13_3d3', output='/content',
    mount_drive=False, auto_download=True, install_dependencies=True,
    run_replays=True, max_new_replays=None, # None = all; positive = pause after that many new scenarios
    pair_iou=.50, coord_tol_px=.001, confidence_tol=.000001,
    ultralytics='8.4.212', trackeval='1.1.0', lap='0.5.14',
    match_iou=.50, operating_conf=.25,
    tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,
                 new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True),
)
VERSION='D3-v1-frozen-postNMS-replay'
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


def track_replay(raw,d):
    import torch,numpy as np
    from ultralytics.engine.results import Results
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.track import on_predict_postprocess_end
    settings=SimpleNamespace(**CFG['tracker'],device='cpu');kw={'args':settings}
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

def acquire():
    p=Path(CFG['input_zip']); r=Path(CFG['resume_zip']) if CFG['resume_zip'] else None
    if not p.is_file() or (r is not None and not r.is_file()):
        from google.colab import files
        print('Upload D2 COMPLETE ZIP; optionally upload D3 checkpoint ZIP together.',flush=True)
        for name in files.upload():
            q=Path(name).resolve()
            with zipfile.ZipFile(q) as z:m=json.loads(z.read('manifest.json'))
            if m.get('schema')=='presenceiq-d2-checkpoint-r2':p=q
            elif m.get('schema')=='presenceiq-d3-checkpoint-v1':r=q
            else:raise RuntimeError('Unexpected archive schema: '+name)
    require(p.is_file(),'Missing D2 ZIP'); return p,r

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

def static_analysis(work,gt,raw,tracks,archived):
    results=[];obs=[];all_pairs=[];all_frames=[];comparisons=[]
    for v in VARIANTS:
        for stage,pred in [('DETECTION',[[x for x in a if x['confidence']>=CFG['operating_conf']] for a in raw[v]]),('BYTETRACK',tracks[v])]:
            sm,fr,pe,vis=score_frames(gt,pred,CFG['match_iou']);name=v+'_'+stage;old=archived.loc[archived.stage==name].iloc[0]
            require(all(abs(sm[k]-float(old[k]))<1e-10 for k in sm),'Archived metric mismatch: '+name)
            results.append(dict(stage=name,**sm));csv(work/f'{name}_frames.csv',fr);csv(work/f'{name}_matches.csv',pe);csv(work/f'{name}_visibility.csv',vis)
        obs.append(track_observations(gt,tracks[v],v))
    for a,b in [('CPU_FP32','GPU_FP32'),('GPU_FP32','GPU_FP16')]:
        q,f=compare_detections(raw[a],raw[b],a,b);all_pairs.append(q);all_frames.append(f);m=q[q.status=='matched'];comparisons.append(dict(pair=a+'__'+b,matched=len(m),a_only=int((q.status=='a_only').sum()),b_only=int((q.status=='b_only').sum()),mean_iou=float(m.iou.mean()),mean_abs_conf_delta=float(m.confidence_delta.abs().mean()),raw_count_difference_frames=int((f.a_count!=f.b_count).sum()),operating_count_difference_frames=int((f.a_operating!=f.b_operating).sum()),matched_threshold_crossings=int(m.cross_operating.sum())))
    o=pd.concat(obs,ignore_index=True);t=trajectory_summary(o);q=pd.concat(all_pairs,ignore_index=True);fr=pd.concat(all_frames,ignore_index=True)
    csv(work/'baseline_recomputed.csv',results);csv(work/'cross_precision_pairs.csv',q);csv(work/'cross_precision_frames.csv',fr);csv(work/'cross_precision_summary.csv',comparisons);csv(work/'threshold_crossings.csv',q[q.cross_operating==1]);csv(work/'track_observations.csv',o);csv(work/'track_lifetimes.csv',t);csv(work/'candidate_track_mapping.csv',o[o.matched==1].groupby(['variant','track_id','candidate_id']).size().rename('matched_observations').reset_index())
    # Explicitly no tuning or fitted model: fixed direction, current/past features only.
    ranks=[]
    for v,g in o.groupby('variant'):
        for feature,direction in [('confidence',-1),('confidence_mean_last5',-1),('confidence_std_last5',1),('age_frames',-1),('emission_fraction',-1),('prev_box_iou',-1),('max_other_track_iou',1),('gap_frames',1)]:
            scores=g[feature]*direction; ranks.append(dict(variant=v,feature=feature,risk_direction=direction,observations=int(scores.notna().sum()),unmatched_auroc=auc(1-g.matched,scores),evaluation='in-window descriptive; not independent validation'))
    csv(work/'descriptive_feature_auc.csv',ranks)
    print('[BASELINE METRICS PASS] six stages independently reproduced',flush=True);print(pd.DataFrame(comparisons).to_string(index=False),flush=True)
    print('[UNMATCHED TRAJECTORIES]\n'+t[t.unmatched>0].sort_values(['variant','unmatched'],ascending=[True,False]).to_string(index=False),flush=True)
    return comparisons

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

def scenarios(raw):
    # Predeclared interventions. All are on post-NMS records, not neural activations.
    A=raw['GPU_FP32'];B=raw['GPU_FP16'];p=pairs_by_frame(A,B)
    def hybrid(base,donor,pair,mode):
        out=[]
        for x,y,pp in zip(base,donor,pair):
            mp=dict(pp);used=set(mp.values());a=[]
            for i,u in enumerate(x):
                if mode=='membership' and i not in mp:continue
                v=dict(u)
                if i in mp:
                    for k in (['confidence'] if mode=='confidence' else XY if mode=='geometry' else XY+['confidence'] if mode=='matched_both' else []):v[k]=y[mp[i]][k]
                a.append(v)
            if mode=='membership':a.extend(dict(v) for j,v in enumerate(y) if j not in used)
            out.append(a)
        return out
    jobs=[]
    for v,w in [('GPU_FP32','GPU_FP16'),('GPU_FP16','GPU_FP32')]:
        x,y=raw[v],raw[w];pp=p if v=='GPU_FP32' else [[(j,i) for i,j in a] for a in p];prefix=v+'__FROM__'+w
        for mode in ['confidence','geometry','matched_both','membership']:
            jobs.append((prefix+'__'+mode,v,mode,hybrid(x,y,pp,mode),list(range(1,101))))
        # Complete replacement is a positive control for donor output.
        jobs.append((prefix+'__ALL',v,'all',copy.deepcopy(y),list(range(1,101))))
        for start in range(1,101,10):
            end=min(start+9,100);jobs.append((prefix+f'__BLOCK_{start:03d}_{end:03d}',v,'frame_replace',[copy.deepcopy(y[i-1] if start<=i<=end else x[i-1]) for i in range(1,101)],list(range(start,end+1))))
        # These three frames are preselected from the audited matched threshold crossings.
        for f in [6,21,30]:jobs.append((prefix+f'__FRAME_{f:03d}',v,'frame_replace',[copy.deepcopy(y[i-1] if i==f else x[i-1]) for i in range(1,101)],[f]))
    return sorted(jobs,key=lambda x: x[2]!='all')

def archive(work,out,sig,status):
    paths={str(p.relative_to(work)):p for p in sorted(work.rglob('*')) if p.is_file() and not p.name.endswith('.tmp')}
    m=dict(schema='presenceiq-d3-checkpoint-v1',signature=sig,status=status,file_hashes={n:digest(p) for n,p in paths.items()})
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,p in paths.items():z.write(p,n)
        z.writestr('manifest.json',jb(m))
    tmp.replace(out);print('[ZIP]',out,round(out.stat().st_size/2**20,2),'MiB',flush=True);return out

def restore_checkpoint(r,work,sig):
    if r is None:return
    m,b=open_verified(r);require(m['schema']=='presenceiq-d3-checkpoint-v1' and m['signature']==sig,'Checkpoint input, code, protocol or replay environment mismatch')
    for n,data in b.items():
        p=work/n
        if p.exists():require(p.read_bytes()==data,'Local checkpoint conflict '+n)
        else:atomic(p,data)
    print('[RESUME]',len(b),'verified artifacts restored',flush=True)

def main():
    print('='*76+'\nPRESENCEIQ V13.3D3 | CPU-ONLY OFFLINE REPLAY | DEVELOPMENT ONLY\n'+'='*76,flush=True)
    require(CFG['max_new_replays'] is None or type(CFG['max_new_replays']) is int and CFG['max_new_replays']>0,'Invalid replay limit')
    if CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    p,r=acquire();d2sig,gt,raw,tracks,archived,oldenv=load_d2(p)
    # Always preserve static analysis, even if replay setup fails.
    output=Path(CFG['output']); root=Path(CFG['work']);root.mkdir(parents=True,exist_ok=True)
    static=root/'static';static.mkdir(exist_ok=True);comparisons=static_analysis(static,gt,raw,tracks,archived)
    dump(static/'static_provenance.json',dict(version=VERSION,input_sha256=digest(p),d2_signature=d2sig,original_environment=oldenv,scope='development only; cross-variant archived image hashes agree; original image bytes not in D2; no replay or inference in static analysis',unknown_visibility=[(79,49),(80,49),(81,49)],limitations='candidate-assisted annotations; no independent validation; AUC descriptive only'))
    protocol={k:CFG[k] for k in ['pair_iou','coord_tol_px','confidence_tol','ultralytics','trackeval','lap','match_iou','operating_conf','tracker']}
    # Hash functions rather than the editable configuration cell; changing only
    # a replay limit, paths, or download settings must not invalidate a checkpoint.
    import types,marshal
    funcs=[f for n,f in sorted(globals().items()) if isinstance(f,types.FunctionType) and f.__module__==__name__]
    def normalize_code(c):
        return c.replace(co_filename='',co_firstlineno=1,co_consts=tuple(normalize_code(x) if isinstance(x,types.CodeType) else x for x in c.co_consts))
    try:code_hash=sha('\n'.join(inspect.getsource(f) for f in funcs).encode())
    except (OSError,TypeError):code_hash=sha(b''.join(marshal.dumps(normalize_code(f.__code__)) for f in funcs))
    env=None;sig=dict(version=VERSION,input_sha256=digest(p),protocol=protocol,code_hash=code_hash,environment=None)
    if not CFG['run_replays']:
        require(r is None,'Resume checkpoint only in replay mode')
        dump(static/'completion.json',dict(status='STATIC_ONLY',replays=0,claim='development only'))
        atomic(static/'research_results.pkl',pickle.dumps(dict(comparisons=comparisons),protocol=4))
        final=archive(static,output/'PresenceIQ_V13_3D3_STATIC_ONLY.zip',sig,'STATIC_ONLY')
    else:
        try:env=deps()
        except Exception as e:
            dump(static/'completion.json',dict(status='REPLAY_SETUP_BLOCKED',error=str(e),replays=0));final=archive(static,output/'PresenceIQ_V13_3D3_REPLAY_SETUP_BLOCKED.zip',sig,'REPLAY_SETUP_BLOCKED');print('[BLOCKED]',str(e),flush=True)
        else:
            sig['environment']=env;work=root/sha(jb(sig))[:16];work.mkdir(exist_ok=True);restore_checkpoint(r,work,sig)
            for f in static.iterdir():
                if f.is_file() and f.name not in ('completion.json','research_results.pkl'):atomic(work/f.name,f.read_bytes())
            dump(work/'provenance.json',dict(signature=sig,original_environment=oldenv,d2_signature=d2sig,scope='single model-assisted development window; no independent labels; unknown retained',replay='native callback; fixed raw float32 reconstruction; no neural inference',interventions='post-NMS observational replacements, not full precision causal effects; ordering and hybrid combinations may be off-manifold',features='online current/past only, descriptive AUC; no fitted PATU model'))
            status='PARTIAL';new=0;summary=[];jobs=scenarios(raw)
            if (work/'error.json').exists():(work/'error.json').unlink()
            csv(work/'replay_plan.csv',[dict(name=n,base=b,mode=m,requested_frames=f,input_hash=sha(jb(a))) for n,b,m,a,f in jobs])
            try:
                # Gate all three native replay baselines, including TrackEval aggregates.
                gates=[]
                for v in VARIANTS:
                    tr,n,trace=track_replay(raw[v],D);g=replay_compare(tr,tracks[v]);mot,_=eval_mot(gt,tr);old=archived.loc[archived.stage==v+'_BYTETRACK'].iloc[0];ok=n==0 and all(x['passed'] for x in g) and all(abs(mot[k]-float(old[k]))<1e-7 for k in ['HOTA','MOTA','IDF1','IDSW','Frag'])
                    csv(work/f'{v}_replay_gate_frames.csv',g);csv(work/f'{v}_tracker_state_trace.csv',trace);gates.append(dict(variant=v,passed=ok,failed_frames=sum(not x['passed'] for x in g),untracked_native_return_rows=n,**{k:mot[k] for k in ['HOTA','MOTA','IDF1','IDSW','Frag']}));print('[REPLAY GATE]',v,ok,flush=True)
                csv(work/'replay_gates.csv',gates)
                if not all(g['passed'] for g in gates):status='REPLAY_EQUIVALENCE_BLOCKED'
                else:
                    for i,(name,base,mode,arr,frames) in enumerate(jobs,1):
                        dest=work/'replays'/name;done=dest/'result.json'; ih=sha(jb(arr)); changed=[f for f,(x,y) in enumerate(zip(raw[base],arr),1) if x!=y]
                        if done.exists():
                            rec=read(done);require(rec['input_hash']==ih,'Cached replay input mismatch')
                            for n,h in rec['artifact_hashes'].items():require(digest(dest/n)==h,'Cached artifact mismatch')
                            print('[REUSE]',name,flush=True)
                        else:
                            if CFG['max_new_replays'] is not None and new>=CFG['max_new_replays']:break
                            tr,n,trace=track_replay(arr,D);sm,fr,pe,vis=score_frames(gt,tr,CFG['match_iou']);mot,_=eval_mot(gt,tr);old=archived.loc[archived.stage==base+'_BYTETRACK'].iloc[0];o=track_observations(gt,tr,name)
                            if mode=='all':
                                donor=name.split('__FROM__')[1].split('__')[0];require(all(g['passed'] for g in replay_compare(tr,tracks[donor])),'Full donor replay control failed')
                            csv(dest/'frames.csv',fr);csv(dest/'matches.csv',pe);csv(dest/'tracks.csv',[dict(frame=f,**b) for f,a in enumerate(tr,1) for b in a]);csv(dest/'lifetimes.csv',trajectory_summary(o));csv(dest/'visibility.csv',vis)
                            if mode in ('all','confidence','geometry','matched_both','membership'):csv(dest/'tracker_state_trace.csv',trace)
                            rec=dict(name=name,base=base,mode=mode,intervention_frames=frames,actually_changed_frames=changed,input_hash=ih,untracked_native_return_rows=n,**sm,**{k:mot[k] for k in ['HOTA','MOTA','IDF1','DetA','AssA','IDSW','Frag']},delta_fp=sm['fp']-int(old.fp),delta_fn=sm['fn']-int(old.fn),delta_mae=sm['count_mae']-float(old.count_mae),delta_hota=mot['HOTA']-float(old.HOTA),artifact_hashes={f.name:digest(f) for f in dest.iterdir() if f.is_file() and f.name!='result.json'})
                            dump(done,rec);new+=1
                        summary.append(rec);print(f'[REPLAY {i}/{len(jobs)}] {name} | FP={rec["fp"]} FN={rec["fn"]} MAE={rec["count_mae"]:.3f} HOTA={rec["HOTA"]:.4f}',flush=True)
                        csv(work/'counterfactual_summary.csv',summary)
                    status='COMPLETE' if len(summary)==len(jobs) else 'PARTIAL'
            except BaseException as e:
                dump(work/'error.json',dict(type=type(e).__name__,message=str(e)));status='PARTIAL_ERROR';print('[ERROR]',repr(e),flush=True)
            dump(work/'completion.json',dict(status=status,completed_replays=len(summary),planned_replays=len(jobs),claim='development only; no independent validation'))
            atomic(work/'research_results.pkl',pickle.dumps(dict(comparisons=comparisons,replays=summary,signature=sig),protocol=4))
            final=archive(work,output/('PresenceIQ_V13_3D3_COMPLETE.zip' if status=='COMPLETE' else 'PresenceIQ_V13_3D3_checkpoint.zip'),sig,status)
            if summary:
                print(pd.DataFrame(summary)[['name','fp','fn','count_mae','HOTA','delta_fp','delta_mae']].to_string(index=False),flush=True)
            print('[STATUS]',status,len(summary),'/',len(jobs),flush=True)
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(final))

if __name__=='__main__':main()
