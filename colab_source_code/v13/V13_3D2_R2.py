# PresenceIQ V13.3D2 R2 — automatic CPU/GPU, one-cell Colab, development pilot only.
# Upload the original D1 annotation package and the complete reviewed candidate JSON.
# No training, no named identities, no attendance decisions, no Drive output writes.
from pathlib import Path
import os, sys, json, hashlib, zipfile, math, time, tempfile, shutil, pickle, inspect, subprocess, importlib.metadata as md
from types import SimpleNamespace
from collections import Counter

CFG = dict(
    package='/content/PresenceIQ_V13_3D1_001_W01_ANNOTATION_READY.zip',
    review='/content/PresenceIQ_001_W01_complete_candidate_1-100.json',
    resume_zip='',  # set to uploaded R2 ZIP path, or upload it together with inputs in a fresh runtime
    model='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt',
    work='/content/presenceiq_v13_3d2', output='/content',
    variants=['CPU_FP32','GPU_FP32','GPU_FP16'],  # requested full protocol
    hardware_mode='AUTO',  # AUTO / CPU_ONLY / REQUIRE_GPU
    restart_partial_on_environment_change=True, # restart incomplete variant only; never mix environments
    mount_drive=True, auto_download=True,
    ultralytics='8.4.212', trackeval='1.1.0', lap='0.5.14',
    imgsz=640, nms_iou=.70, max_det=300, raw_conf=.10, operating_conf=.25,
    tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,
                 new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True),
    match_iou=.50, max_new_frames=None, # None: run all; positive integer: stop and export checkpoint
)
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
PACKAGE_ID='edaf2b96443715bcaa6ed4b9174beaa0141a96fb35444b8bc7f4b67e20832327'
XY=['x1','y1','x2','y2']; RAW=XY+['confidence','class_id']; TRACK=RAW+['track_id']
VIS={None:'unknown',.25:'heavily_occluded',.5:'partially_visible',.75:'mostly_visible',1:'fully_visible'}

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
def package_review(pp,rp):
    with zipfile.ZipFile(pp) as z:
        m=json.loads(z.read('manifest.json')); hashes=m['file_hashes']; names=z.namelist()
        require(len(names)==len(set(names)) and set(names)==set(hashes)|{'manifest.json'},'Package manifest mismatch')
        require(m['status']=='ANNOTATION_READY_UNREVIEWED','Wrong package status')
        for n,h in hashes.items(): require(sha(z.read(n))==h,'Package hash mismatch '+n)
        d=json.loads(z.read('package.json'))
        require(d['package_id']==m['package_id']==PACKAGE_ID and sha(jb({k:v for k,v in d.items() if k!='package_id'}))==PACKAGE_ID,'Package identity mismatch')
        require(d['window']=='001_W01' and d['split']=='val' and len(d['frames'])==100,'Unexpected development window')
        for f in d['frames']: require(sha(z.read(f['file']))==f['sha256'],'Image hash mismatch')
    s=read(rp);require(s['schema']=='presenceiq-d1-review-v1' and s['package_id']==PACKAGE_ID and s['window']==d['window'],'Review identity mismatch')
    require(len(s['frames'])==100,'Incomplete review')
    for i,(f,p) in enumerate(zip(s['frames'],d['frames']),1):
        require(f['index']==p['index']==i and f['source_frame']==p['source_frame']==d['start']+(i-1)*d['stride'],'Frame mapping mismatch')
        require(f['status']=='reviewed' and f['review']['checks']==[True]*3 and f['review']['revision']==f['revision'],'Frame not validly reviewed: '+str(i))
        ids=set()
        for b in f['boxes']:
            require(type(b['id']) is int and b['id']>0 and b['id'] not in ids,'Invalid or duplicate ID')
            ids.add(b['id']);a=[b[k] for k in XY];require(all(type(x) in (int,float) and math.isfinite(x) for x in a),'Invalid box')
            require(0<=a[0]<a[2]<=d['width'] and 0<=a[1]<a[3]<=d['height'] and b['visibility'] in VIS,'Invalid box extent or visibility')
    return d,s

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

def install():
    specs={'ultralytics':CFG['ultralytics'],'trackeval':CFG['trackeval'],'lap':CFG['lap']}
    for k,v in specs.items():
        if version(k)!=v:
            require(k not in sys.modules,'Restart runtime before changing '+k)
            subprocess.check_call([sys.executable,'-m','pip','install','-q',k+'=='+v]+(['--no-deps'] if k=='trackeval' else []))
    require(all(version(k)==v for k,v in specs.items()),'Dependency version mismatch')

def select_variants(requested, mode, cuda):
    require(mode in ('AUTO','CPU_ONLY','REQUIRE_GPU'),'Invalid hardware_mode')
    require(requested and len(set(requested))==len(requested) and set(requested)<={'CPU_FP32','GPU_FP32','GPU_FP16'},'Invalid variants')
    if mode=='REQUIRE_GPU' and any(v.startswith('GPU') for v in requested):
        require(cuda,'GPU required by configuration; choose AUTO or enable GPU')
    active=[v for v in requested if v=='CPU_FP32' or (cuda and mode!='CPU_ONLY')]
    return active,[v for v in requested if v not in active]

def inputs():
    pp,rp=Path(CFG['package']),Path(CFG['review']); res=Path(CFG['resume_zip']) if CFG['resume_zip'] else None
    def existing_input(p):
        if p.is_file():return p
        candidates=sorted(p.parent.glob(p.stem+' (*)'+p.suffix))
        return candidates[0] if len(candidates)==1 else p
    pp,rp=existing_input(pp),existing_input(rp)
    if not(pp.is_file() and rp.is_file()) or (res is not None and not res.is_file()):
        from google.colab import files
        print('Upload D1 ANNOTATION_READY ZIP and complete_candidate_1-100 JSON. Optional: R2 checkpoint ZIP.',flush=True)
        uploaded=[Path(x).resolve() for x in files.upload()]
        for p in uploaded:
            if p.suffix=='.json' and read(p).get('schema')=='presenceiq-d1-review-v1':rp=p
            elif p.suffix=='.zip':
                with zipfile.ZipFile(p) as z:
                    if 'manifest.json' in z.namelist():
                        m=json.loads(z.read('manifest.json'))
                        if m.get('status')=='ANNOTATION_READY_UNREVIEWED':pp=p
                        elif m.get('schema')=='presenceiq-d2-checkpoint-r2':res=p
                        elif m.get('schema')=='presenceiq-d2-checkpoint-v1':raise RuntimeError('Old D2 checkpoint not compatible with R2; use original package and review JSON for a fresh R2 run')
    require(pp.is_file() and rp.is_file(),'Input files missing');return pp,rp,res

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
    output=[]; no_id_rows=0
    for f in raw:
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
    return output,no_id_rows

def checkpoint(work,out,signature,status,download):
    files={str(p.relative_to(work)):p for p in sorted(work.rglob('*')) if p.is_file() and not p.name.endswith('.tmp')}
    m=dict(schema='presenceiq-d2-checkpoint-r2',status=status,signature=signature,file_hashes={n:digest(p) for n,p in files.items()})
    out=Path(out);tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,p in files.items():z.write(p,n)
        z.writestr('manifest.json',jb(m))
    tmp.replace(out);print('[ZIP]',out,round(out.stat().st_size/2**20,2),'MiB',flush=True)
    if download:
        from google.colab import files as cf
        cf.download(str(out))
    return out

def restore(res,work,sig):
    if res is None:return
    require(res.is_file(),'Resume ZIP not found')
    with zipfile.ZipFile(res) as z:
        m=json.loads(z.read('manifest.json'));require(m['schema']=='presenceiq-d2-checkpoint-r2' and m['signature']==sig,'Resume protocol/environment/input mismatch')
        require(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(m['file_hashes'])|{'manifest.json'},'Resume member mismatch')
        for n,h in m['file_hashes'].items():
            require(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n,'Unsafe resume path')
            b=z.read(n);require(sha(b)==h,'Resume hash mismatch '+n)
            p=work/n
            if p.exists():require(digest(p)==h,'Local cache conflicts with uploaded checkpoint: '+n)
            else:atomic(p,b)

def main():
    from IPython.display import display
    print('='*76+'\nPRESENCEIQ V13.3D2 R2 | AUTO CPU/GPU | DEVELOPMENT ONLY\n'+'='*76)
    pp,rp,res=inputs();d,s=package_review(pp,rp);gt=gt_arrays(s)
    unknown=[(f['index'],b['id']) for f in s['frames'] for b in f['boxes'] if b['visibility'] is None]
    print('[REVIEW VERIFIED]',len(gt),'frames;',sum(map(len,gt)),'boxes; unknown:',unknown,flush=True)
    if CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    model_path=Path(CFG['model']);require(model_path.is_file() and digest(model_path)==MODEL_SHA,'Frozen model missing or hash mismatch')
    require(len(set(CFG['variants']))==len(CFG['variants']) and set(CFG['variants'])<= {'CPU_FP32','GPU_FP32','GPU_FP16'} and CFG['variants'],'Invalid variants')
    install()
    import numpy as np,pandas as pd,cv2,torch
    from ultralytics import YOLO
    active,pending_hardware=select_variants(CFG['variants'],CFG['hardware_mode'],torch.cuda.is_available())
    print('[HARDWARE]', 'GPU: '+torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only',flush=True)
    print('[ACTIVE]',active,'[PENDING HARDWARE]',pending_hardware,flush=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env={k:version(k) for k in ['ultralytics','trackeval','lap','numpy','scipy','torch','opencv-python','pandas']};env.update(python=sys.version.split()[0],cv2=cv2.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,tf32=False)
    import platform
    cpuinfo=Path('/proc/cpuinfo')
    env.update(machine=platform.machine(),cpu=next((x.split(':',1)[1].strip() for x in cpuinfo.read_text().splitlines() if x.startswith('model name')),platform.processor()) if cpuinfo.exists() else platform.processor(),torch_threads=torch.get_num_threads(),cudnn=torch.backends.cudnn.version())
    protocol={k:CFG[k] for k in ['variants','ultralytics','trackeval','lap','imgsz','nms_iou','max_det','raw_conf','operating_conf','tracker','match_iou']}
    sig=dict(version='D2-jpeg-development-r2',package_sha256=digest(pp),review_sha256=digest(rp),model_sha256=MODEL_SHA,protocol=protocol,input='verified D1 JPEG copies; cold-start 100 sampled frames; no warmup video context')
    work=Path(CFG['work'])/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);restore(res,work,sig)
    dump(work/'signature.json',sig);atomic(work/'candidate_review.json',rp.read_bytes())
    dump(work/'current_environment.json',env)
    dump(work/'limitations.json',dict(second_review='not established',unknown_visibility=unknown,entry_frames_74_78='potential missing candidate labels; not silently corrected',reviewer_codes=sorted({f['review']['reviewer'] for f in s['frames']}),reviewer_note='codes do not establish independent reviewers',scope='one development window; annotation proposals derived from same model family; no independent benchmark',visibility='all boxes included in overall scores; unknown separate in subgroup recall; no visibility-specific FP attribution',tracker='native callback replay on fixed float32 pre-tracker detections; no IDs means not a track; buffer measured in sampled frames'))
    # Sanity checks: perfect identity/geometry, empty outputs, and IoU matching.
    perfect=[[dict(x,track_id=x['id']) for x in a] for a in gt]
    q,_=eval_mot(gt,perfect);require(all(abs(q[k]-1)<1e-9 for k in ['HOTA','MOTA','IDF1']),'TrackEval perfect self-test failed')
    q,_=eval_mot(gt,[[] for _ in gt]);require(all(abs(q[k])<1e-9 for k in ['HOTA','MOTA','IDF1']),'TrackEval empty self-test failed')
    print('[PASS] TrackEval perfect and empty prediction sanity tests',flush=True)
    out=Path(CFG['output']);out.mkdir(parents=True,exist_ok=True);zipout=out/'PresenceIQ_V13_3D2_R2_checkpoint.zip';completed=[];summaries=[];visibility=[];raw_all={};track_all={};new=0
    provenance={}
    def save_score(name,pred,tracking=False):
        a,f,p,v=score_frames(gt,pred,CFG['match_iou']);f.insert(0,'stage',name);p.insert(0,'stage',name);v.insert(0,'stage',name)
        a['stage']=name; a['evaluation']='candidate_development';
        if tracking:
            m,details=eval_mot(gt,pred);a.update(m);dump(work/(name+'_trackeval.json'),{k:{n:np.asarray(x).tolist() for n,x in y.items()} for k,y in details.items()})
        f.to_csv(work/(name+'_frames.csv'),index=False);p.to_csv(work/(name+'_matches.csv'),index=False);v.to_csv(work/(name+'_visibility.csv'),index=False)
        # Unknown remains separately reported for transparency, not included in known visibility comparison.
        summaries.append(a);visibility.append(v);print('[SCORE]',name,'MAE',round(a['count_mae'],4),'F1',round(a['f1'],4), 'HOTA',round(a.get('HOTA',float('nan')),4),flush=True)
    def tables():
        if summaries:
            pd.DataFrame(summaries).to_csv(work/'summary.csv',index=False);pd.concat(visibility,ignore_index=True).to_csv(work/'visibility_summary.csv',index=False)
            atomic(work/'research_results.pkl',pickle.dumps(dict(signature=sig,summary=summaries,raw=raw_all,tracks=track_all,variant_provenance=provenance),protocol=4))
    def record_status(status):
        dump(work/'completion.json',dict(status=status,variants=completed,requested_variants=CFG['variants'],pending_variants=[v for v in CFG['variants'] if v not in completed],reviewed_frames=100,claim='development pilot only'))
        dump(work/'variant_provenance.json',provenance)
    # Same-family annotation suggestions are a descriptive reference, NOT an independent baseline.
    save_score('D1_PROPOSALS_DESCRIPTIVE',[f['suggestions'] for f in d['frames']]);tables()
    try:
        with zipfile.ZipFile(pp) as z:
            for variant in CFG['variants']:
                device='cpu' if variant=='CPU_FP32' else 0;half=variant=='GPU_FP16';folder=work/'raw'/variant;folder.mkdir(parents=True,exist_ok=True)
                meta=folder/'environment.json'
                expected={f"{f['index']:03d}.json" for f in d['frames']}
                existing={p.name for p in folder.glob('[0-9][0-9][0-9].json')}
                require(existing<=expected,'Unexpected cached frames')
                full=existing==expected
                prior=read(meta) if meta.exists() else None
                require(not existing or prior is not None,'Cached inference has no environment provenance')
                if not full and variant not in active:
                    print('[PENDING]',variant,'— unavailable in this runtime',flush=True);continue
                if not full and prior is not None and prior!=env:
                    require(CFG['restart_partial_on_environment_change'],'Partial cache environment changed; restart variant or use same environment')
                    print('[RESTART PARTIAL VARIANT]',variant,'— environment changed; no mixing of frame results',flush=True)
                    for name in existing:(folder/name).unlink()
                    existing=set();prior=None
                if prior is None:dump(meta,env);prior=env
                if full:print('[REUSE COMPLETE INFERENCE]',variant,'— original environment retained',flush=True)
                provenance[variant]=dict(inference_environment=prior,tracking_evaluation_environment=env,complete_inference_reused=full)
                model=None;raw=[];timing=[]
                print('\n[VARIANT]',variant,flush=True)
                for f in d['frames']:
                    p=folder/f"{f['index']:03d}.json"
                    if p.is_file():r=read(p);require(r['frame']==f['index'] and r['image_hash']==f['sha256'] and r['variant']==variant,'Cache frame mismatch')
                    else:
                        if CFG['max_new_frames'] is not None and new>=CFG['max_new_frames']:
                            record_status('PARTIAL');tables();checkpoint(work,zipout,sig,'PARTIAL',CFG['auto_download']);return
                        if model is None:
                            model=YOLO(str(model_path));require(model.names[0].lower()=='person','Class 0 is not person')
                        img=cv2.imdecode(np.frombuffer(z.read(f['file']),np.uint8),cv2.IMREAD_COLOR);require(img is not None and img.shape[:2]==(d['height'],d['width']),'Image decode failed')
                        if device!='cpu':torch.cuda.synchronize()
                        t=time.perf_counter();result=model.predict(img,device=device,half=half,classes=[0],conf=CFG['raw_conf'],imgsz=CFG['imgsz'],iou=CFG['nms_iou'],max_det=CFG['max_det'],verbose=False)[0]
                        if device!='cpu':torch.cuda.synchronize()
                        elapsed=(time.perf_counter()-t)*1000
                        require(bool(model.predictor.model.fp16)==half,'Backend precision mismatch')
                        a=result.boxes.data.detach().cpu().float().numpy();require(a.ndim==2 and a.shape[1]==6,'Unexpected detection shape');boxes=[];degenerate=0
                        for row in a:
                            x1,y1,x2,y2,c,cls=map(float,row);require(all(map(math.isfinite,row)) and cls==0 and 0<=c<=1,'Invalid prediction')
                            if x2<=x1 or y2<=y1:degenerate+=1;continue
                            boxes.append(dict(zip(RAW,[x1,y1,x2,y2,c,cls])))
                        r=dict(frame=f['index'],image_hash=f['sha256'],variant=variant,boxes=boxes,elapsed_ms=elapsed,degenerate=degenerate);dump(p,r);new+=1
                    raw.append(r['boxes']);timing.append(dict(frame=r['frame'],elapsed_ms=r['elapsed_ms'],degenerate=r['degenerate']))
                    if f['index']%10==0:print(f"  {variant} {f['index']}/100 | detections {len(r['boxes'])}",flush=True)
                if model is not None:del model
                if torch.cuda.is_available():torch.cuda.empty_cache()
                raw_all[variant]=raw;pd.DataFrame(timing).to_csv(work/(variant+'_timing.csv'),index=False)
                for label,rows,cols in [('raw',raw,RAW)]:pd.DataFrame([dict(frame=i,**b) for i,a in enumerate(rows,1) for b in a],columns=['frame']+cols).to_csv(work/(variant+'_'+label+'.csv'),index=False)
                save_score(variant+'_DETECTION',[ [b for b in a if b['confidence']>=CFG['operating_conf']] for a in raw])
                # Replay entire sequence from frame 1 on every resume; never restore a partial tracker state.
                tracks,no_id=track_replay(raw,d);track_all[variant]=tracks
                pd.DataFrame([dict(frame=i,**b) for i,a in enumerate(tracks,1) for b in a],columns=['frame']+TRACK).to_csv(work/(variant+'_tracks.csv'),index=False)
                dump(work/(variant+'_tracker_audit.json'),dict(untracked_native_return_rows=no_id,tracker_output_policy='only rows with valid anonymous track IDs',sample_rate=d['fps']/d['stride']))
                save_score(variant+'_BYTETRACK',tracks,True);completed.append(variant);tables()
        status='COMPLETE' if set(completed)==set(CFG['variants']) else 'PARTIAL_HARDWARE_PENDING'
        record_status(status);tables()
        print('[STATUS]',status,'completed:',completed,'pending:',[v for v in CFG['variants'] if v not in completed],flush=True)
        print('\nDEVELOPMENT PILOT RESULTS (rates 0–1; MOTA may be negative)');df=pd.DataFrame(summaries);display(df[[k for k in ['stage','tp','fp','fn','f1','count_mae','count_bias','exact_count','HOTA','DetA','AssA','MOTA','IDF1','IDSW','Frag'] if k in df]].round(5));display(pd.concat(visibility,ignore_index=True))
        finalzip=out/('PresenceIQ_V13_3D2_R2_COMPLETE.zip' if status=='COMPLETE' else 'PresenceIQ_V13_3D2_R2_CPU_OR_PARTIAL.zip')
        checkpoint(work,finalzip,sig,status,CFG['auto_download'])
    except BaseException:
        record_status('PARTIAL');tables();checkpoint(work,zipout,sig,'PARTIAL',False);print('Checkpoint saved locally; download it before resetting runtime.',flush=True);raise

if __name__=='__main__':main()
