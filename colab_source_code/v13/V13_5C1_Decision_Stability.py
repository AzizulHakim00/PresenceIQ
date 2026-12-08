# PresenceIQ V13.5C1 | numerical decision stability | development only
# Single-cell Colab: real paired GPU inference, CPU tracker replay, no GT scoring.
from pathlib import Path
import os,sys,io,json,zipfile,hashlib,math,time,inspect,copy,subprocess,importlib.metadata as md
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
CFG=dict(package='/content/PresenceIQ_V13_5A_001_W02_ANNOTATION_READY.zip',
    model='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt',
    mount_drive=True, work='/content/presenceiq_v135c1', output='/content',
    resume_zip='', persist_checkpoint_to_drive=False,
    drive_checkpoint='/content/drive/MyDrive/PresenceIQ/checkpoints/V13_5C1_checkpoint.zip',
    checkpoint_every=20, max_new_frames=None, auto_download=True,
    ultralytics='8.4.212', lap='0.5.14', imgsz=640, nms_iou=.70, max_det=300, raw_conf=.10,
    tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True))
VERSION='V13.5C1-decision-stability-v1'
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
PACKAGE_SHA='a011aa0b7964f57387a0fc9130f96471baac725ce59a99828be9e1a45eb194f3'
PACKAGE_ID='2e5432234bc1fcd3ea0d46dfc37e52416e3ae765a637325ad6d44669bd12ba7c'
PROVENANCE_SHA='2d738f10fa70378b85e38e09cfe08abb857866b1dcc1c975d7409a49ce43309a'
XY=['x1','y1','x2','y2'];RAW=XY+['confidence','class_id'];TRACK=RAW+['track_id']
MODES=['GPU_FP32','GPU_FP16']; MARGIN=.01; PAIR_IOU=.5; SEED=42

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def jb(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def read(p):return json.loads(Path(p).read_bytes())
def atomic(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_bytes(b);t.replace(p)
def dump(p,x):atomic(p,jb(x))
def version(k):
    try:return md.version(k)
    except md.PackageNotFoundError:return None
def checked_zip(p):
    with zipfile.ZipFile(p) as z:
        names=z.namelist();m=json.loads(z.read('manifest.json'));h=m['file_hashes']
        require(len(names)==len(set(names)) and set(names)==set(h)|{'manifest.json'},'ZIP membership mismatch')
        require(all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in names),'Unsafe ZIP path')
        for n,v in h.items():require(sha(z.read(n))==v,'ZIP hash mismatch '+n)
        return m

def package(p):
    require(digest(p)==PACKAGE_SHA,'Wrong original W02 package (not repair or review ZIP)')
    m=checked_zip(p)
    with zipfile.ZipFile(p) as z:
        d=json.loads(z.read('package.json'))
        require(d['package_id']==m['package_id']==PACKAGE_ID and sha(jb({k:v for k,v in d.items() if k!='package_id'}))==PACKAGE_ID,'Package ID')
        require(d['window']=='001_W02' and d['provenance']['research_role']=='development' and len(d['frames'])==100 and (d['width'],d['height'])==(1920,1080),'Wrong window')
        for i,f in enumerate(d['frames'],1):require(f['index']==i and f['source_frame']==21642+3*(i-1) and sha(z.read(f['file']))==f['sha256'],'Frame alignment')
    return d

def iou(a,b):
    a=np.asarray([[x[k] for k in XY] for x in a],float).reshape(-1,4);b=np.asarray([[x[k] for k in XY] for x in b],float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-15)
def match(m,t=PAIR_IOU):
    if not m.size:return []
    a,b=linear_sum_assignment(-((m>=t)*(min(m.shape)+1+m)))
    return [(int(i),int(j)) for i,j in zip(a,b) if m[i,j]>=t]

def configs():
    b=CFG['tracker'];return {'B0':dict(b),'B1':dict(b,new_track_thresh=.35),'B2':dict(b,track_high_thresh=.35,new_track_thresh=.35),'B5':dict(b,new_track_thresh=.30)}

def intervention(primary,reference,tracker,kind):
    # Score-only, paired post-NMS intervention; no geometry/membership change.
    thresholds=sorted(set(tracker[k] for k in ('track_low_thresh','track_high_thresh','new_track_thresh')))
    out=copy.deepcopy(primary);audit=[];rng=np.random.default_rng(SEED)
    for f,(a,b) in enumerate(zip(primary,reference),1):
        m=iou(a,b);pairs=match(m);near=[(i,j) for i,j in pairs if min(abs(a[i]['confidence']-t) for t in thresholds)<=MARGIN]
        chosen=near if kind=='MARGIN' else pairs if kind=='ALL' else [pairs[k] for k in rng.choice(len(pairs),size=len(near),replace=False)] if kind=='RANDOM' and near else []
        for i,j in chosen:
            old=a[i]['confidence'];new=b[j]['confidence'];out[f-1][i]['confidence']=new
            audit.append(dict(frame=f,primary_index=i,reference_index=j,old=old,new=new,pair_iou=float(m[i,j]),crossings=sum((old>=t)!=(new>=t) for t in thresholds)))
        require(len(out[f-1])==len(a) and all(all(x[k]==y[k] for k in XY+['class_id']) for x,y in zip(out[f-1],a)),'Intervention changed geometry or membership')
    return out,audit

def disagreement(reference,other):
    rows=[]
    for f,(a,b) in enumerate(zip(reference,other),1):
        m=iou(a,b);p=match(m);rows.append(dict(frame=f,reference_count=len(a),other_count=len(b),absolute_count_difference=abs(len(a)-len(b)),matched=len(p),unmatched_reference=len(a)-len(p),unmatched_other=len(b)-len(p),mean_matched_iou=float(np.mean([m[i,j] for i,j in p])) if p else None))
    return dict(mean_absolute_count_disagreement=float(np.mean([x['absolute_count_difference'] for x in rows])),frames_with_count_disagreement=sum(x['absolute_count_difference']>0 for x in rows),unmatched_reference=sum(x['unmatched_reference'] for x in rows),unmatched_other=sum(x['unmatched_other'] for x in rows),total_unmatched=sum(x['unmatched_reference']+x['unmatched_other'] for x in rows)),rows

def raw_pairs(a,b):
    rows=[];unmatched=[]
    for f,(x,y) in enumerate(zip(a,b),1):
        m=iou(x,y);p=match(m);ix={i for i,j in p};iy={j for i,j in p}
        unmatched.append(dict(frame=f,fp16_only=len(x)-len(ix),fp32_only=len(y)-len(iy)))
        for i,j in p:
            c=x[i]['confidence'];d=y[j]['confidence'];rows.append(dict(frame=f,fp16_index=i,fp32_index=j,iou=float(m[i,j]),fp16=c,fp32=d,absolute_delta=abs(c-d),**{'cross_'+str(t).replace('.','p'):int((c>=t)!=(d>=t)) for t in [.10,.25,.30,.35]}))
    return rows,unmatched

def validate_raw(r,f,v):
    require(r['frame']==f['index'] and r['image_hash']==f['sha256'] and r['variant']==v,'Cached frame identity')
    for b in r['boxes']:
        require(set(b)==set(RAW) and all(math.isfinite(b[k]) for k in RAW) and b['class_id']==0 and 0<=b['confidence']<=1 and 0<=b['x1']<b['x2']<=1920 and 0<=b['y1']<b['y2']<=1080,'Invalid raw geometry')

def save_csv(p,rows,columns=None):
    atomic(p,pd.DataFrame(rows,columns=columns).to_csv(index=False).encode())

def checkpoint(work,p,sig,status):
    paths={str(f.relative_to(work)):f for f in sorted(work.rglob('*')) if f.is_file() and not f.name.endswith('.tmp')}
    m=dict(schema=VERSION,status=status,signature=sig,file_hashes={n:digest(f) for n,f in paths.items()});p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,f in paths.items():z.write(f,n)
        z.writestr('manifest.json',jb(m))
    tmp.replace(p);return p

def restore(p,work,sig):
    m=checked_zip(p);require(m['schema']==VERSION and m['signature']==sig,'Checkpoint input or environment mismatch; do not mix precision streams across environments')
    with zipfile.ZipFile(p) as z:
        for n,h in m['file_hashes'].items():
            dst=work/n
            if dst.exists():require(digest(dst)==h,'Local cache conflict '+n)
            else:atomic(dst,z.read(n))

def find_package():
    p=Path(CFG['package'])
    if p.is_file():return p
    for q in p.parent.glob('*W02*ANNOTATION_READY*.zip'):
        if digest(q)==PACKAGE_SHA:return q
    from google.colab import files
    print('Upload ORIGINAL W02 annotation-ready ZIP only (not automatic alignment ZIP).')
    for n in files.upload():
        q=Path(n)
        if q.is_file() and digest(q)==PACKAGE_SHA:return q
    raise RuntimeError('Original W02 package not found')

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
        predictor.results=[Results(orig_img=dummy,path='001_W02.avi',names={0:'person'},boxes=torch.from_numpy(a.copy()))]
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



def main():
    print('PRESENCEIQ V13.5C1 | W02 PAIRED PRECISION | DEVELOPMENT ONLY | NO GROUND TRUTH SCORING',flush=True)
    if CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    import torch,cv2
    require(torch.cuda.is_available(),'Select a Colab GPU runtime (T4 recommended). CPU cannot perform the required GPU FP16 comparison.')
    for k in ('ultralytics','lap'):
        if version(k)!=CFG[k]:
            require(k not in sys.modules,'Restart runtime before changing '+k)
            subprocess.check_call([sys.executable,'-m','pip','install','-q',k+'=='+CFG[k]])
    from ultralytics import YOLO
    require(all(version(k)==CFG[k] for k in ('ultralytics','lap')),'Pinned dependency mismatch')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=Path(CFG['model']);require(model.is_file() and digest(model)==MODEL_SHA,'Frozen model mismatch')
    pp=find_package();d=package(pp)
    env={k:version(k) for k in ['ultralytics','lap','torch','numpy','scipy','pandas','opencv-python']};env.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cv2=cv2.__version__,python=sys.version.split()[0],tf32=False)
    sig=dict(version=VERSION,package_sha256=PACKAGE_SHA,model_sha256=MODEL_SHA,provenance_archive_sha256=PROVENANCE_SHA,environment=env,protocol={k:CFG[k] for k in ('imgsz','nms_iou','max_det','raw_conf','tracker')},margin=MARGIN,pair_iou=PAIR_IOU,seed=SEED)
    work=Path(CFG['work'])/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);out=Path(CFG['output']);out.mkdir(parents=True,exist_ok=True)
    ck=out/'PresenceIQ_V13_5C1_checkpoint.zip';driveck=Path(CFG['drive_checkpoint']);res=Path(CFG['resume_zip']) if CFG['resume_zip'] else driveck if CFG['persist_checkpoint_to_drive'] and driveck.exists() else None
    if res is not None:restore(res,work,sig)
    dump(work/'protocol.json',sig)
    def save(status,download=False):
        dump(work/'completion.json',dict(status=status,raw_frame_records=sum(len(list((work/'raw'/v).glob('*.json'))) for v in MODES),ground_truth_used=False))
        p=checkpoint(work,ck,sig,status)
        if CFG['persist_checkpoint_to_drive']:
            driveck.parent.mkdir(parents=True,exist_ok=True);atomic(driveck,p.read_bytes())
        print('[CHECKPOINT]',p,flush=True)
        if download and CFG['auto_download']:
            from google.colab import files
            files.download(str(p))
    raw={};new=0
    try:
        with zipfile.ZipFile(pp) as z:
            for v in MODES:
                half=v=='GPU_FP16';folder=work/'raw'/v;folder.mkdir(parents=True,exist_ok=True);det=None;raw[v]=[]
                require(set(x.name for x in folder.glob('*.json'))<={f'{i:03d}.json' for i in range(1,101)},'Unexpected cache files')
                for f in d['frames']:
                    p=folder/f"{f['index']:03d}.json"
                    if p.is_file():r=read(p)
                    else:
                        if CFG['max_new_frames'] is not None and new>=CFG['max_new_frames']:save('PARTIAL',True);return
                        if det is None:
                            det=YOLO(str(model));require(str(det.names[0]).lower()=='person','Class 0 mismatch')
                        img=cv2.imdecode(np.frombuffer(z.read(f['file']),np.uint8),cv2.IMREAD_COLOR);require(img is not None and img.shape[:2]==(1080,1920),'Decode failure')
                        torch.cuda.synchronize();t=time.perf_counter();result=det.predict(img,device=0,half=half,classes=[0],conf=CFG['raw_conf'],imgsz=CFG['imgsz'],iou=CFG['nms_iou'],max_det=CFG['max_det'],verbose=False)[0];torch.cuda.synchronize()
                        require(bool(det.predictor.model.fp16)==half,'Actual backend precision mismatch')
                        a=result.boxes.data.detach().cpu().float().numpy();require(a.ndim==2 and a.shape[1]==6,'Unexpected prediction shape')
                        r=dict(frame=f['index'],image_hash=f['sha256'],variant=v,elapsed_ms=(time.perf_counter()-t)*1000,boxes=[dict(zip(RAW,map(float,x))) for x in a if x[2]>x[0] and x[3]>x[1]])
                        validate_raw(r,f,v);dump(p,r);new+=1
                        if new%CFG['checkpoint_every']==0:save('PARTIAL')
                    validate_raw(r,f,v);raw[v].append(r['boxes'])
                    if f['index']%10==0:print(f"[INFERENCE] {v}: {f['index']}/100",flush=True)
                del det;torch.cuda.empty_cache()
        a,b=raw['GPU_FP16'],raw['GPU_FP32'];p,u=raw_pairs(a,b);save_csv(work/'paired_proposals.csv',p);save_csv(work/'unmatched_proposals.csv',u)
        summaries=[]
        for name,tr in configs().items():
            ref,no,trace=track_replay(b,d,tr);again,_,_=track_replay(b,d,tr);require(jb(ref)==jb(again),'Deterministic replay gate failed '+name)
            for kind in ['REFERENCE_FP32','NONE','MARGIN','RANDOM','ALL']:
                inp,edits=(b,[]) if kind=='REFERENCE_FP32' else intervention(a,b,tr,kind)
                tracks,untracked,_=track_replay(inp,d,tr);s,frames=disagreement(ref,tracks);s.update(baseline=name,method=kind,selected_pairs=len(edits),changed_scores=sum(e['old']!=e['new'] for e in edits),threshold_crossings=sum(e['crossings'] for e in edits),native_untracked_rows=untracked)
                summaries.append(s);dest=work/'replays'/name/kind;save_csv(dest/'frames.csv',frames);save_csv(dest/'tracks.csv',[dict(frame=i,**x) for i,f in enumerate(tracks,1) for x in f],['frame']+TRACK);save_csv(dest/'interventions.csv',edits,['frame','primary_index','reference_index','old','new','pair_iou','crossings'])
                print('[REPLAY]',name,kind,'count disagreement',round(s['mean_absolute_count_disagreement'],4),'unmatched',s['total_unmatched'],flush=True)
            save_csv(work/'summary.csv',summaries);save('PARTIAL_REPLAYS')
        dump(work/'limitations.json',dict(scope='W02 only, same development video as W01; no accuracy or ground truth metrics',reference='FP32 is a comparator, not truth',intervention='post-NMS paired score replacement only; geometry and membership unchanged',margin='selection based on FP16 threshold margin among matched proposals; both full precision streams already computed',random='one fixed-seed equal-budget per-frame comparator, descriptive',timing='inference logs include first-call overhead; no selective compute speedup measured',tracker='native CPU callback replay; deterministic self-repeat is not native online equivalence',training='historical provenance supported not proven',next='Use results to design PATU V2; no held-out evaluation or policy freeze'))
        save('COMPLETE');final=out/'PresenceIQ_V13_5C1_COMPLETE.zip';checkpoint(work,final,sig,'COMPLETE');print(pd.DataFrame(summaries).to_string(index=False));print('[OUTPUT]',final,flush=True)
        if CFG['auto_download']:
            from google.colab import files
            files.download(str(final))
    except BaseException:
        save('PARTIAL_ERROR');raise

if __name__=='__main__':main()
