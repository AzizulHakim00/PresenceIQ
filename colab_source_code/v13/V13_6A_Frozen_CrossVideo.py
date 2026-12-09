# PresenceIQ V13.6A | frozen cross-video numerical stability | no ground truth
# Single-cell Colab. Stage COLLECT on T4, then REPLAY on CPU.
from pathlib import Path
import os, sys, io, json, hashlib, zipfile, time, math, inspect, subprocess, importlib.metadata as md, shutil, tempfile, copy
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
CFG=dict(stage='COLLECT', root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    drive_dir='/content/drive/MyDrive/PresenceIQ/V13_6A_frozen',
    output_dir='/content', max_new_frames=None, max_new_jobs=None,
    checkpoint_every_frames=20, auto_download=True, install_dependencies=True)
VERSION='V13.6A-frozen-cross-video-v1'
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
DATASET_CENTRAL_SHA='a1a39f318bcf44065e601c4c937c4ad6657fcaa2b2cd60a3ea3c412853bb9a86'
DATASET_SIZE=9998708352
MODEL_REL='training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt'
ARCHIVE_REL='downloads/part1/part1.zip'
FIXTURE_SHA='67e448ddb6bab69d8a18e4d952f5acdba2482face4642df5da85aad9bac65ba1'
PLAN_ARCHIVE_SHA='9d5335b7882e0e4f8d9a5470a53515dbc0f2a5d334d41cbe3ffde279935d9f9c'
FROZEN_SOURCE_SHA='212e9722e4f7a46008b1556896b5acb4561c4997111a254b8484819e6822c556'
WINDOW_PLAN=[{'window': '006_W01', 'group': '006', 'split': 'test', 'start': 2856, 'end': 3156, 'stride': 3, 'fps': 25.0, 'frames': 8868, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/006.avi', 'role': 'previously_used_detector_test_group'}, {'window': '006_W02', 'group': '006', 'split': 'test', 'start': 5712, 'end': 6012, 'stride': 3, 'fps': 25.0, 'frames': 8868, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/006.avi', 'role': 'previously_used_detector_test_group'}, {'window': '012_W01', 'group': '012', 'split': 'val', 'start': 4998, 'end': 5298, 'stride': 3, 'fps': 25.0, 'frames': 15296, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/012.avi', 'role': 'additional_development_video'}, {'window': '012_W02', 'group': '012', 'split': 'val', 'start': 9997, 'end': 10297, 'stride': 3, 'fps': 25.0, 'frames': 15296, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/012.avi', 'role': 'additional_development_video'}, {'window': '013_W01', 'group': '013', 'split': 'test', 'start': 8275, 'end': 8575, 'stride': 3, 'fps': 25.0, 'frames': 25125, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/013.avi', 'role': 'previously_used_detector_test_group'}, {'window': '013_W02', 'group': '013', 'split': 'test', 'start': 16550, 'end': 16850, 'stride': 3, 'fps': 25.0, 'frames': 25125, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/013.avi', 'role': 'previously_used_detector_test_group'}, {'window': '017_W01', 'group': '017', 'split': 'test', 'start': 3723, 'end': 4023, 'stride': 3, 'fps': 25.0, 'frames': 11471, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/017.avi', 'role': 'previously_used_detector_test_group'}, {'window': '017_W02', 'group': '017', 'split': 'test', 'start': 7447, 'end': 7747, 'stride': 3, 'fps': 25.0, 'frames': 11471, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/017.avi', 'role': 'previously_used_detector_test_group'}]
XY=['x1','y1','x2','y2'];RAW=XY+['confidence','class_id'];TRACK=RAW+['track_id']

BASELINES=("B0","B1")
TRACKERS={b:dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,new_track_thresh=.25 if b=='B0' else .35,track_buffer=30,match_thresh=.80,fuse_score=True) for b in BASELINES}

POLICY=dict(history=20,min_history=3,cold=.5,margin=.01,support=.30,residual=.80,ambiguity=.15,overlap=.45,lost_age=3,count_scale=3.,weights=[.25,.35,.40],flex_slack=2,abstain_floor=.50)

METRICS=['mean_absolute_count_disagreement','total_unmatched','id_partition_disagreements','global_id_agreement']


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def jb(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):return hashlib.sha256(x).hexdigest()


def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()


def atomic(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_bytes(b);os.replace(t,p)


def dump(p,x):atomic(p,jb(x)+b'\n')


def read(p):return json.loads(Path(p).read_bytes())


def csv(p,rows,cols=None):atomic(p,pd.DataFrame(rows,columns=cols).to_csv(index=False).encode())


def version(k):
    try:return md.version(k)
    except md.PackageNotFoundError:return None


def verify_zip(p,expected=None):
    if expected:require(digest(p)==expected,'Archive fingerprint mismatch '+str(p))
    with zipfile.ZipFile(p) as z:
        names=z.namelist();m=json.loads(z.read('manifest.json'));h=m['file_hashes'];require(len(names)==len(set(names)) and set(names)==set(h)|{'manifest.json'},'Archive inventory mismatch');require(all(sha(z.read(n))==v for n,v in h.items()),'Archive member hash failure');return m


def iou(a,b):
    x=np.array([[q[k] for k in XY] for q in a],float).reshape(-1,4);y=np.array([[q[k] for k in XY] for q in b],float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(x[:,None,2:],y[None,:,2:])-np.maximum(x[:,None,:2],y[None,:,:2])).prod(2);return inter/np.maximum((x[:,2:]-x[:,:2]).prod(1)[:,None]+(y[:,2:]-y[:,:2]).prod(1)[None,:]-inter,1e-15)


def match(m):
    if not m.size:return []
    a,b=linear_sum_assignment(-((m>=.5)*(min(m.shape)+1+m)));return [(int(i),int(j)) for i,j in zip(a,b) if m[i,j]>=.5]


class NativeSession:
    def __init__(self,tracker,window):
        import torch
        from ultralytics.engine.results import Results
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.track import on_predict_postprocess_end
        self.torch=torch;self.Results=Results;self.callback=on_predict_postprocess_end
        kw={'args':SimpleNamespace(**tracker,device='cpu')}
        if 'frame_rate' in inspect.signature(BYTETracker).parameters:kw['frame_rate']=30
        self.tr=BYTETracker(**kw);self.dummy=np.zeros((1080,1920,3),np.uint8)
        self.predictor=SimpleNamespace(args=SimpleNamespace(task='detect',mode='track'),dataset=SimpleNamespace(mode='image',bs=1),trackers=[self.tr],vid_path=[None],results=[],save_dir=Path('/content'),_feats=None,device=torch.device('cpu'))
        self.window=window;self.prev=[];self.no_id_rows=0
    def state(self):
        active=[x for x in self.tr.tracked_stracks if x.is_activated];unconfirmed=sum(not x.is_activated for x in self.tr.tracked_stracks);recent_lost=sum(0<=self.tr.frame_id-x.frame_id<=POLICY['lost_age'] for x in self.tr.lost_stracks)
        return dict(active=len(active),unconfirmed=unconfirmed,recent_lost=recent_lost)
    def step(self,raw):
        a=np.array([[b[k] for k in RAW] for b in raw],dtype=np.float32).reshape(-1,6)
        self.predictor.results=[self.Results(orig_img=self.dummy,path=self.window+'.avi',names={0:'person'},boxes=self.torch.from_numpy(a.copy()))]
        self.callback(self.predictor,persist=True);box=self.predictor.results[0].boxes;arr=box.data.detach().cpu().numpy() if box is not None else np.empty((0,6));require(arr.ndim==2 and arr.shape[1] in (6,7),'Unexpected native output');out=[]
        if arr.shape[1]==7:
            for r in arr:
                x1,y1,x2,y2,tid,c,cls=map(float,r);require(tid.is_integer() and tid>0 and cls==0 and all(map(math.isfinite,r)) and x2>x1 and y2>y1,'Invalid track');out.append(dict(zip(TRACK,[x1,y1,x2,y2,c,cls,int(tid)])))
        else:self.no_id_rows+=len(arr)
        require(len({q['track_id'] for q in out})==len(out),'Duplicate track ID');self.prev=out;return out


def top3(a):
    a=np.asarray(a,float).ravel();return float(np.sort(a)[-3:].sum()/3) if a.size else 0.


def peak(a):return float(np.max(a)) if np.size(a) else 0.


def features(primary,previous,tracks,state,tr):
    c=np.asarray([q['confidence'] for q in primary]);th=np.asarray(sorted(set([tr['track_low_thresh'],tr['track_high_thresh'],tr['new_track_thresh']])));margin=top3(np.exp(-np.min(abs(c[:,None]-th),axis=1)/.01)) if len(c) else 0.
    eligible=[q for q in primary if q['confidence']>=tr['track_low_thresh']];confident=[q for q in primary if q['confidence']>=tr['track_high_thresh']];a=iou(tracks,eligible);best=a.max(1) if a.shape[1] else np.zeros(len(tracks));second=np.sort(a,axis=1)[:,-2] if a.shape[1]>1 else np.zeros(len(tracks));supported=best>=.30
    residual=np.where(supported,np.clip((.80-best)/(.80-.30),0,1),0.);amb=np.where(second>=.30,np.clip(1-(best-second)/.15,0,1),0.);o=iou(eligible,eligible);np.fill_diagonal(o,0);crowd=top3(np.clip((o.max(1)-.45)/(1-.45),0,1)) if len(eligible) else 0.
    geometry=max(top3(residual),top3(amb),crowd);missing=float(np.mean(~supported)) if len(tracks) else 0.;a2=iou(confident,tracks);new=float(np.mean(a2.max(1)<.30)) if a2.size else 0.;shock=min(abs(len(primary)-len(previous))/3.,1.) if previous is not None else 0.;life=min((state['unconfirmed']+state['recent_lost'])/max(state['active'],3),1.);member=float(np.mean([missing,new,shock,life]));old=float(np.dot([.25,.35,.40],[margin,geometry,member]))
    # New risk: focus on birth-threshold ambiguity among unsupported proposals,
    # high-risk spatial events and unsupported active tracks; no current donor access.
    pm=iou(eligible,tracks);novel=pm.max(1)<.30 if pm.shape[1] else np.ones(len(eligible),bool);scores=np.array([q['confidence'] for q in eligible]);birth=peak(np.exp(-abs(scores[novel]-tr['new_track_thresh'])/.025));association=max(peak(amb),peak(residual),crowd);missing_event=min(float(np.sum(~supported))/2,1.);life_event=min((state['unconfirmed']+state['recent_lost'])/2,1.);membership=max(missing_event,life_event,shock);confidence=max(margin,birth)
    return dict(old_risk=old,old_confidence=margin,old_geometry=geometry,old_membership=member,birth_risk=birth,confidence_risk=confidence,geometry_risk=association,membership_risk=membership,missing_support=missing,raw_count_shock=shock,lifecycle_risk=life_event,prior_active=state['active'],prior_unconfirmed=state['unconfirmed'],prior_recent_lost=state['recent_lost'])

WEIGHTS={'V21':(.25,.35,.40),'NO_C':(0,.35,.40),'NO_G':(.25,0,.40),'NO_M':(.25,.35,0),'G_ONLY':(0,1,0),'M_ONLY':(0,0,1),'ABSTAIN':(.25,.35,.40)}


class Selector:
    def __init__(self,m,k,seed,n=100):
        self.m=m;self.k=k;self.n=n;self.count=0;self.hist=[];self.used=set();self.blocks={};self.fixed=set()
        if m in ('PATU_V2','INIT_BLOCK'):
            for j,block in enumerate(np.array_split(np.arange(1,n+1),k)):
                for f in block:self.blocks[int(f)]=(j,int(block[-1]),len(block))
        if m=='INIT_PERIODIC':self.fixed=set(np.floor(np.linspace(0,n-1,k)).astype(int)+1)
        if m=='INIT_RANDOM':self.fixed={1}|set(np.random.default_rng(seed).choice(np.arange(2,n+1),k-1,replace=False).tolist())
    def decide(self,f,r):
        m=self.m;k=self.k;score=r['old_risk'];threshold=None;reason='not_selected';take=False;cap=None;floor=None
        if m in WEIGHTS:
            ww=np.asarray(WEIGHTS[m]);score=float(np.dot(ww,[r['confidence_risk'],r['geometry_risk'],r['membership_risk']])/ww.sum())
        if m=='FP32':take=True;reason='all'
        elif m=='FP16':reason='none'
        elif m in ('INIT_PERIODIC','INIT_RANDOM'):take=f in self.fixed;reason='fixed_schedule' if take else reason
        elif m in ('PATU_V2','INIT_BLOCK'):
            j,end,length=self.blocks[f];hist=self.hist[-20:];threshold=float(np.quantile(hist,1-1/length)) if len(hist)>=3 else .5
            if j not in self.used:
                if f==1 and m=='INIT_BLOCK':take=True;reason='initialization'
                elif f==end:take=True;reason='quota_deadline'
                elif score>=threshold:take=True;reason='risk_trigger'
                if take:self.used.add(j)
            else:reason='block_already_used'
        else:
            # Flexible quota envelope; can spend consecutive calls; only past risk
            # and known length, never future features. Exact K except ABSTAIN.
            hist=self.hist[-20:];threshold=float(np.quantile(hist,1-k/self.n)) if len(hist)>=3 else .5
            cap=min(k,math.ceil(k*f/self.n)+2);floor=max(0,math.floor(k*f/self.n)-2)
            if m=='ABSTAIN':threshold=max(threshold,POLICY['abstain_floor'])
            if self.count<k:
                if f==1 and m!='FLEX_V2':take=True;reason='initialization'
                elif m!='ABSTAIN' and k-self.count==self.n-f+1:take=True;reason='quota_deadline'
                elif m!='ABSTAIN' and self.count<floor:take=True;reason='quota_floor'
                elif self.count<cap and score>=threshold:take=True;reason='risk_trigger'
                elif self.count>=cap:reason='quota_cap'
        self.hist.append(score);self.count+=int(take);return take,dict(score=score,threshold=threshold,reason=reason,verified=take,verification_count=self.count,quota_cap=cap,quota_floor=floor)


def score(ref,other):
    counts={};matches=[];frames=[];ious=[];n1=sum(map(len,ref));n2=sum(map(len,other));ids1=sorted({q['track_id'] for f in ref for q in f});ids2=sorted({q['track_id'] for f in other for q in f});idx1={x:i for i,x in enumerate(ids1)};idx2={x:i for i,x in enumerate(ids2)};mat=np.zeros((len(ids1),len(ids2)),int)
    for f,(a,b) in enumerate(zip(ref,other),1):
        m=iou(a,b);pp=match(m);frames.append(dict(frame=f,reference_count=len(a),other_count=len(b),absolute_count_difference=abs(len(a)-len(b)),matched=len(pp),unmatched_reference=len(a)-len(pp),unmatched_other=len(b)-len(pp)))
        for i,j in pp:
            x=a[i]['track_id'];y=b[j]['track_id'];mat[idx1[x],idx2[y]]+=1;ious.append(float(m[i,j]));matches.append(dict(frame=f,reference_id=x,other_id=y,iou=float(m[i,j])))
    aa,bb=linear_sum_assignment(-mat) if mat.size else ([],[]);n=len(matches);mapped=int(sum(mat[i,j] for i,j in zip(aa,bb)));d=dict(mean_absolute_count_disagreement=float(np.mean([r['absolute_count_difference'] for r in frames])),total_unmatched=n1+n2-2*n,id_partition_disagreements=n-mapped,global_id_agreement=2*mapped/max(n1+n2,1),unmatched_reference=n1-n,unmatched_other=n2-n,reference_observations=n1,other_observations=n2,matched_observations=n,global_id_consistent_matches=mapped,mean_matched_iou=float(np.mean(ious)) if ious else None);return d,frames,matches


def gate(a,b):
    rows=[]
    for f,(x,y) in enumerate(zip(a,b),1):
        xx={q['track_id']:q for q in x};yy={q['track_id']:q for q in y};same=set(xx)==set(yy);dx=max([abs(xx[i][k]-yy[i][k]) for i in xx.keys()&yy.keys() for k in XY] or [0]);dc=max([abs(xx[i]['confidence']-yy[i]['confidence']) for i in xx.keys()&yy.keys()] or [0]);rows.append(dict(frame=f,passed=bool(same and dx<=.001 and dc<=.000001),coordinate_delta=dx,confidence_delta=dc))
    return rows


def jobkey(j):return f"jobs/{j['window']}/{j['baseline']}/{j['method']}_{j['budget']:03d}_{j['seed']}"


BUDGETS=(10,20,30)
SEEDS=(42,43,44)

METHODS=('PATU_V2','V21','PERIODIC','CONFIDENCE','INIT_PERIODIC','RANDOM','INIT_RANDOM')
PRECISIONS=('GPU_FP32','GPU_FP16')
DETECTOR=dict(imgsz=640,conf=.10,iou=.70,max_det=300,classes=[0],jpeg_quality=95,seed=42,tf32=False)
def plan():
    out=[]
    for w in WINDOW_PLAN:
        for b in BASELINES:
            out.extend(dict(window=w['window'],baseline=b,method=m,budget=k,seed=0) for m,k in [('FP16',0),('FP32',100)])
            for k in BUDGETS:
                for m in METHODS:
                    for s in (SEEDS if m in ('RANDOM','INIT_RANDOM') else (0,)):
                        out.append(dict(window=w['window'],baseline=b,method=m,budget=k,seed=s))
    return out
DESIGN=json.loads(jb(dict(version=VERSION,model_sha256=MODEL_SHA,dataset_central_sha256=DATASET_CENTRAL_SHA,dataset_size=DATASET_SIZE,plan_archive_sha256=PLAN_ARCHIVE_SHA,development_fixture_sha256=FIXTURE_SHA,frozen_c5_source_sha256=FROZEN_SOURCE_SHA,windows=WINDOW_PLAN,detector=DETECTOR,tracker_configs=TRACKERS,policy=POLICY,weights=WEIGHTS,plan=plan(),primary_budget=20,primary_endpoints=['total_unmatched','id_partition_disagreements'],secondary_endpoints=['mean_absolute_count_disagreement','global_id_agreement'],raw_record_schema='paired frame fingerprints, both proposal lists, degenerate-dropped counts',limits='FP32 is not truth; no GT or speed claim; fixed 100-frame horizon; video 012 is additional development; 006/013/017 previously used detector-test groups; no policy tuning on new windows')))
DESIGN_SHA=sha(jb(DESIGN))

class FrozenSelector(Selector):
    # Restore the original C4 fixed-block controls, including the old confidence
    # margin. C5 V21, V2 and initialization controls are inherited unmodified.
    def __init__(self,m,k,seed,n=100):
        super().__init__(m,k,seed,n)
        if m in ('PERIODIC','RANDOM','CONFIDENCE'):
            rng=np.random.default_rng(seed)
            for j,block in enumerate(np.array_split(np.arange(1,n+1),k)):
                for f in block:self.blocks[int(f)]=(j,int(block[-1]),len(block))
                if m=='PERIODIC':self.fixed.add(int(block[(len(block)-1)//2]))
                if m=='RANDOM':self.fixed.add(int(rng.choice(block)))
    def decide(self,f,r):
        if self.m not in ('PERIODIC','RANDOM','CONFIDENCE'):return super().decide(f,r)
        score=r['old_confidence'] if self.m=='CONFIDENCE' else r['old_risk'];threshold=None;reason='not_selected';take=False
        if self.m in ('PERIODIC','RANDOM'):
            take=f in self.fixed;reason='fixed_schedule' if take else reason
        else:
            j,end,length=self.blocks[f];hist=self.hist[-20:];threshold=float(np.quantile(hist,1-1/length)) if len(hist)>=3 else .5
            if j not in self.used:
                if f==end:take=True;reason='quota_deadline'
                elif score>=threshold:take=True;reason='risk_trigger'
                if take:self.used.add(j)
            else:reason='block_already_used'
        self.hist.append(score);self.count+=int(take)
        return take,dict(score=score,threshold=threshold,reason=reason,verified=take,verification_count=self.count,quota_cap=None,quota_floor=None)

def run(primary,donor,j,session_factory=NativeSession):
    require(len(primary)==100,'Invalid primary length');tr=TRACKERS[j['baseline']];ss=session_factory(tr,j['window']);sel=FrozenSelector(j['method'],j['budget'],j['seed']);prev=None;tracks=[];trace=[]
    for f,a in enumerate(primary,1):
        r=features(a,prev,ss.prev,ss.state(),tr);take,d=sel.decide(f,r)
        chosen=donor[f-1] if take else a  # donor access AFTER causal selection
        tracks.append(ss.step(chosen));trace.append(dict(frame=f,**r,**d,chosen_precision='FP32' if take else 'FP16'));prev=a
    require(sel.count==j['budget'],'Wrong exact verification quota');return tracks,trace,ss.no_id_rows

def validate_boxes(a):
    require(isinstance(a,list) and all(set(q)==set(RAW) and all(math.isfinite(q[k]) for k in RAW) and q['class_id']==0 and 0<=q['confidence']<=1 and q['x2']>q['x1'] and q['y2']>q['y1'] for q in a),'Invalid proposal')

def save_record(p,payload):
    dump(p,dict(payload=payload,sha256=sha(jb(payload))))
def load_record(p):
    r=read(p);require(set(r)=={'payload','sha256'} and sha(jb(r['payload']))==r['sha256'],'Record digest mismatch '+str(p));return r['payload']

def init_env():
    for k,v in [('ultralytics','8.4.212'),('lap','0.5.14')]:
        if version(k)!=v:
            require(CFG['install_dependencies'] and k not in sys.modules,'Restart runtime or install pinned '+k);subprocess.check_call([sys.executable,'-m','pip','install','-q',k+'=='+v])
        require(version(k)==v,'Dependency mismatch '+k)
    import torch,cv2
    torch.set_num_threads(1);cv2.setNumThreads(1)
    env={k:version(k) for k in ['ultralytics','lap','numpy','scipy','pandas','torch','opencv-python']};env.update(python=sys.version.split()[0],cv2=cv2.__version__,torch_threads=torch.get_num_threads(),cv2_threads=cv2.getNumThreads())
    return torch,cv2,env

def fingerprint(z):
    h=hashlib.sha256()
    for i in z.infolist():h.update(json.dumps([i.filename,i.file_size,i.CRC,i.compress_size],ensure_ascii=False).encode());h.update(b'\n')
    return h.hexdigest()

def zip_payload(p,members,schema,status,signature):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        hashes={}
        for n,v in sorted(members.items()):
            if isinstance(v,Path):hashes[n]=digest(v);z.write(v,n)
            else:hashes[n]=sha(v);z.writestr(n,v)
        z.writestr('manifest.json',jb(dict(schema=schema,status=status,signature=signature,file_hashes=hashes)))
    os.replace(tmp,p)

def validate_shard(obj,w,sig):
    require(obj['signature']==sig and obj['window']==w,'Raw shard provenance mismatch')
    require(isinstance(obj['video_sha256'],str) and len(obj['video_sha256'])==64,'Missing video hash')
    rec=obj['records'];require(len(rec)<=100,'Invalid frame count')
    for i,r in enumerate(rec,1):
        require(r['frame']==i and r['source_frame']==w['start']+(i-1)*w['stride'],'Frame mapping mismatch')
        require(len(r['jpeg_sha256'])==len(r['decoded_bgr_sha256'])==64,'Missing pixel fingerprints')
        require(set(r['boxes'])==set(PRECISIONS),'Incomplete precision pair')
        require(set(r['degenerate_dropped'])==set(PRECISIONS) and all(type(n) is int and n>=0 for n in r['degenerate_dropped'].values()),'Missing degenerate-box audit')
        for a in r['boxes'].values():validate_boxes(a)
    return obj

def collect(drive,torch,cv2,env):
    require(torch.cuda.is_available(),'Select T4 GPU runtime for COLLECT; no inference started')
    require(type(CFG['checkpoint_every_frames']) is int and CFG['checkpoint_every_frames']>0,'Invalid checkpoint interval')
    torch.manual_seed(42);np.random.seed(42);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),tf32=False)
    sig=json.loads(jb(dict(design_sha256=DESIGN_SHA,environment=env)));rawdir=drive/'raw_shards';rawdir.mkdir(parents=True,exist_ok=True)
    lock=drive/'collection_signature.json'
    if lock.exists():require(read(lock)==sig,'Collection environment differs from saved GPU run. Restore matching runtime or use a new drive_dir; do not mix streams.')
    root=Path(CFG['root']);archive=root/ARCHIVE_REL;weights=root/MODEL_REL
    require(archive.is_file() and archive.stat().st_size==DATASET_SIZE,'Dataset ZIP missing or wrong size: '+str(archive));require(weights.is_file() and digest(weights)==MODEL_SHA,'Frozen model missing or SHA mismatch: '+str(weights))
    from ultralytics import YOLO
    with zipfile.ZipFile(archive) as z:
        require(fingerprint(z)==DATASET_CENTRAL_SHA,'Dataset central-directory fingerprint changed')
        dump(lock,sig);dump(drive/'design.json',DESIGN)
        print('[PASS] Frozen model and audited dataset inventory; GPU',env['gpu'],flush=True)
        local=Path('/content/presenceiq_136a_tmp');local.mkdir(parents=True,exist_ok=True)
        local_model=local/'best.pt';shutil.copyfile(weights,local_model);require(digest(local_model)==MODEL_SHA,'Local model changed')
        models={v:YOLO(str(local_model)) for v in PRECISIONS};require(all(m.names[0].lower()=='person' for m in models.values()),'Unexpected class 0')
        new=0
        for group in sorted({w['group'] for w in WINDOW_PLAN}):
            ww=[w for w in WINDOW_PLAN if w['group']==group];shards={}
            for w in ww:
                p=rawdir/(w['window']+'.json');shards[w['window']]=validate_shard(load_record(p),w,sig) if p.exists() else None
            if all(o is not None and len(o['records'])==100 for o in shards.values()):print('[SKIP VERIFIED]',group,flush=True);continue
            member=z.getinfo(ww[0]['member']);require(shutil.disk_usage(local).free>member.file_size+250*2**20,'Not enough temporary disk for one source video')
            with tempfile.TemporaryDirectory(dir=local) as td:
                vp=Path(td)/'source.avi';print('[EXTRACT]',group,flush=True)
                with z.open(member) as src,open(vp,'wb') as dst:shutil.copyfileobj(src,dst,8<<20)
                vh=digest(vp);targets={}
                for w in ww:
                    o=shards[w['window']]
                    if o is None:o=dict(signature=sig,window=w,video_sha256=vh,records=[]);shards[w['window']]=o
                    require(o['video_sha256']==vh,'Source video hash changed')
                    for i in range(len(o['records']),100):targets[w['start']+i*w['stride']]=(w,i+1)
                if not targets:continue
                cap=cv2.VideoCapture(str(vp));require(cap.isOpened(),'Cannot decode source video')
                try:
                    require(abs(cap.get(cv2.CAP_PROP_FPS)-ww[0]['fps'])<.01 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==ww[0]['frames'],'Source metadata differs from audited plan')
                    for n in range(max(targets)+1):
                        require(cap.grab(),'Decode failed at source frame '+str(n))
                        if n not in targets:
                            if n and n%2000==0:print('[DECODE]',group,n,flush=True)
                            continue
                        w,i=targets[n];o=shards[w['window']];require(i==len(o['records'])+1,'Noncontiguous checkpoint')
                        if CFG['max_new_frames'] is not None and new>=CFG['max_new_frames']:
                            for win,ob in shards.items():save_record(rawdir/(win+'.json'),ob)
                            print('[PAUSED] Raw pairs saved to Drive. Rerun COLLECT.',flush=True);return
                        ok,fr=cap.retrieve();require(ok and fr.shape==(w['height'],w['width'],3),'Frame shape mismatch')
                        ok,enc=cv2.imencode('.jpg',fr,[cv2.IMWRITE_JPEG_QUALITY,95]);require(ok,'JPEG encoding failed');jpg=enc.tobytes();img=cv2.imdecode(enc,cv2.IMREAD_COLOR);require(img is not None and img.shape==fr.shape,'JPEG decode failed')
                        pair={};dropped={}
                        for v in PRECISIONS:
                            m=models[v];half=v=='GPU_FP16';result=m.predict(img,device=0,half=half,classes=[0],conf=.10,imgsz=640,iou=.70,max_det=300,verbose=False)[0]
                            require(bool(m.predictor.model.fp16)==half,'Backend precision mismatch '+v)
                            arr=result.boxes.data.detach().cpu().float().numpy() if result.boxes is not None else np.empty((0,6));require(arr.ndim==2 and arr.shape[1]==6,'Unexpected detector box representation')
                            # Degenerate boxes are rejected consistently, recorded explicitly.
                            a=[dict(zip(RAW,map(float,row))) for row in arr if row[2]>row[0] and row[3]>row[1]];validate_boxes(a);pair[v]=a;dropped[v]=int(len(arr)-len(a))
                        o['records'].append(dict(frame=i,source_frame=n,jpeg_sha256=sha(jpg),decoded_bgr_sha256=sha(fr.tobytes()),boxes=pair,degenerate_dropped=dropped));new+=1
                        if i%CFG['checkpoint_every_frames']==0 or i==100:
                            save_record(rawdir/(w['window']+'.json'),o);print('[RAW]',w['window'],f'{i}/100','new pairs',new,flush=True)
                finally:
                    cap.release()
                    for win,ob in shards.items():save_record(rawdir/(win+'.json'),ob)
        members={'design.json':jb(DESIGN),'collection_signature.json':jb(sig)}
        for w in WINDOW_PLAN:
            p=rawdir/(w['window']+'.json');obj=validate_shard(load_record(p),w,sig);require(len(obj['records'])==100,'Missing raw pairs');members['raw/'+p.name]=p
        final=drive/'PresenceIQ_V13_6A_RAW_COMPLETE.zip';localzip=Path(CFG['output_dir'])/final.name;zip_payload(localzip,members,VERSION+'-raw','COMPLETE',sig);atomic(final,localzip.read_bytes());verify_zip(final)
        print('[RAW COMPLETE] 800 paired frames / 1600 inferences:',final,flush=True)
        print('Switch Colab to CPU, set CFG stage=REPLAY, rerun. Raw archive saved on Drive.',flush=True)

def fixture(drive):
    name='PresenceIQ_V13_6A_Frozen_Development_Fixture.zip';p=drive/name;local=Path('/content')/name
    if not p.exists():
        if not local.is_file():
            from google.colab import files
            print('Upload '+name,flush=True);u=files.upload();matches=[Path(n) for n in u if Path(n).is_file() and digest(n)==FIXTURE_SHA];require(len(matches)==1,'Exact development fixture required');local=matches[0]
        require(digest(local)==FIXTURE_SHA,'Development fixture SHA mismatch');atomic(p,local.read_bytes())
    m=verify_zip(p,FIXTURE_SHA);require(m['status']=='COMPLETE','Incomplete fixture');return p

def read_raw(p):
    m=verify_zip(p);require(m['schema']==VERSION+'-raw' and m['status']=='COMPLETE','Wrong or partial raw archive');raw={}
    with zipfile.ZipFile(p) as z:
        require(json.loads(z.read('design.json'))==DESIGN,'Frozen design changed');sig=json.loads(z.read('collection_signature.json'));require(m['signature']==sig and sig['design_sha256']==DESIGN_SHA,'Raw protocol mismatch')
        for w in WINDOW_PLAN:
            obj=json.loads(z.read('raw/'+w['window']+'.json'));require(sha(jb(obj['payload']))==obj['sha256'],'Raw shard checksum failure');v=validate_shard(obj['payload'],w,sig);require(len(v['records'])==100,'Incomplete raw window');raw[w['window']]={p:[r['boxes'][p] for r in v['records']] for p in PRECISIONS}
    return raw,sig

def csvbytes(rows,cols=None):return pd.DataFrame(rows,columns=cols).to_csv(index=False).encode()
def flat_tracks(t):return [dict(frame=i,**q) for i,fr in enumerate(t,1) for q in fr]
def parse_tracks(b):
    d=pd.read_csv(io.BytesIO(b),float_precision='round_trip');require(list(d.columns)==['frame']+TRACK and not d.duplicated(['frame','track_id']).any() and d.frame.between(1,100).all(),'Invalid archived track table');return [d.loc[d.frame==i,TRACK].to_dict('records') for i in range(1,101)]
def run_gates(fix,drive,sig):
    rows=[]
    with zipfile.ZipFile(fix) as z:
        jobs=json.loads(z.read('gates.json'));require(len(jobs)==20,'Unexpected gate plan')
        for j in jobs:
            raw=json.loads(z.read('raw/'+j['window']+'.json'));p=jobkey(j)+'/';t,tr,no=run(raw['GPU_FP16'],raw['GPU_FP32'],j);expected=parse_tracks(z.read(p+'tracks.csv'));prior=pd.read_csv(io.BytesIO(z.read(p+'selection_trace.csv')));g=gate(expected,t);schedule=prior.loc[prior.verified,'frame'].tolist();ok=all(x['passed'] for x in g) and schedule==[x['frame'] for x in tr if x['verified']] and no==json.loads(z.read(p+'result.json'))['native_untracked_rows']
            rows.append(dict(**j,passed=bool(ok),max_coordinate_delta=max(x['coordinate_delta'] for x in g),max_confidence_delta=max(x['confidence_delta'] for x in g)));atomic(drive/'development_gates.csv',csvbytes(rows));print('[DEVELOPMENT GATE]',len(rows),'/20',j['window'],j['baseline'],j['method'],ok,flush=True);require(ok,'Frozen development reconstruction failed; do not relax tolerances. Send development_gates.csv.')
    return rows

def receipt(path,j,sig):
    m=verify_zip(path);require(set(m['file_hashes'])=={'result.json','tracks.csv','frames.csv','matches.csv','selection_trace.csv'},'Incomplete job receipt');require(m['schema']==VERSION+'-job' and m['status']=='COMPLETE' and m['signature']==dict(job=j,run=sig),'Job receipt mismatch')
    with zipfile.ZipFile(path) as z:
        r=json.loads(z.read('result.json'));require(all(r[k]==v for k,v in j.items()) and r['verified_frames']==j['budget'],'Receipt quota/identity mismatch');t=parse_tracks(z.read('tracks.csv'));return r,t

def summaries(rows):
    df=pd.DataFrame(rows);roles={w['window']:w for w in WINDOW_PLAN};df['group']=df.window.map(lambda w:roles[w]['group']);df['role']=df.window.map(lambda w:roles[w]['role'])
    # First collapse random repetitions within each window, then average windows
    # within video, then video groups within stratum. No frame-level pseudo-replication.
    keys=['role','group','window','baseline','method','budget'];per=df.groupby(keys,as_index=False)[METRICS].mean();vid=per.groupby(['role','group','baseline','method','budget'],as_index=False)[METRICS].mean();agg=vid.groupby(['role','baseline','method','budget'],as_index=False)[METRICS].mean();n=vid.groupby(['role','baseline','method','budget'],as_index=False).group.nunique().rename(columns={'group':'n_video_groups'});agg=agg.merge(n,on=['role','baseline','method','budget']);return df,per,vid,agg

def replay(drive,torch,cv2,env):
    p=drive/'PresenceIQ_V13_6A_RAW_COMPLETE.zip';require(p.is_file(),'Run COLLECT on GPU first; complete raw archive is not on Drive');raw,collection=read_raw(p);fix=fixture(drive)
    sig=json.loads(jb(dict(design_sha256=DESIGN_SHA,raw_sha256=digest(p),environment=env,fixture_sha256=FIXTURE_SHA)));work=drive/'replay'/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);print('[REPLAY CACHE]',work,flush=True);dump(work/'protocol.json',sig)
    # Native development gates run on every restart, before examining new outcomes.
    gates=run_gates(fix,work,sig);print('[PASS] All 20 frozen development gates',flush=True)
    jobs=plan();rows=[];refs={};new=0;members={}
    for j in jobs:
        w,b,m,k=j['window'],j['baseline'],j['method'],j['budget'];key=(w,b);dest=work/(jobkey(j)+'.zip');d=raw[w]
        # Reference is reconstructed once per window/configuration before any policy.
        if key not in refs:
            refj=dict(window=w,baseline=b,method='FP32',budget=100,seed=0);a,tr,no=run(d['GPU_FP16'],d['GPU_FP32'],refj);a2,tr2,no2=run(d['GPU_FP16'],d['GPU_FP32'],refj);require(all(g['passed'] for g in gate(a,a2)) and no==no2,'New FP32 deterministic repeat failed '+w+'/'+b);refs[key]=(a,tr,no)
        ref=refs[key][0];cached=dest.exists()
        if cached:r,t=receipt(dest,j,sig)
        else:
            if CFG['max_new_jobs'] is not None and new>=CFG['max_new_jobs']:
                print('[PAUSED]',len(rows),'verified jobs; rerun REPLAY. All completed receipts saved to Drive.',flush=True);return
            if m=='FP32':t,tr,no=refs[key]
            else:t,tr,no=run(d['GPU_FP16'],d['GPU_FP32'],j)
            if m=='FP16':t2,tr2,no2=run(d['GPU_FP16'],d['GPU_FP32'],j);require(all(g['passed'] for g in gate(t,t2)) and no==no2,'New FP16 deterministic repeat failed '+w+'/'+b)
            met,fr,ma=score(ref,t);r=dict(**j,**met,verified_frames=sum(x['verified'] for x in tr),native_untracked_rows=no,verification_frame_list=';'.join(str(x['frame']) for x in tr if x['verified']),risk_trigger_calls=sum(x['reason']=='risk_trigger' for x in tr));require(r['verified_frames']==k,'Exact quota violation')
            payload={'result.json':jb(r),'tracks.csv':csvbytes(flat_tracks(t),['frame']+TRACK),'frames.csv':csvbytes(fr),'matches.csv':csvbytes(ma,['frame','reference_id','other_id','iou']),'selection_trace.csv':csvbytes(tr)}
            # Atomic per-job receipt; no need to repack the entire archive each job.
            local=Path('/content/presenceiq_136a_job.zip');zip_payload(local,payload,VERSION+'-job','COMPLETE',dict(job=j,run=sig));atomic(dest,local.read_bytes());receipt(dest,j,sig);new+=1
        rows.append(r);members[jobkey(j)+'.zip']=dest
        print('[CACHE]' if cached else '[NEW]',f'{len(rows)}/{len(jobs)}',w,b,m,k,j['seed'],'unmatched',r['total_unmatched'],'IDdiff',r['id_partition_disagreements'],flush=True)
        if len(rows)%8==0 or len(rows)==len(jobs):atomic(work/'progress.csv',csvbytes(rows))
    require(len(rows)==560,'Incomplete fixed plan');df,per,vid,agg=summaries(rows)
    members.update({'design.json':jb(DESIGN),'protocol.json':jb(sig),'development_gates.csv':csvbytes(gates),'summary.csv':df.to_csv(index=False).encode(),'window_means.csv':per.to_csv(index=False).encode(),'video_means.csv':vid.to_csv(index=False).encode(),'stratum_means.csv':agg.to_csv(index=False).encode(),'raw/paired_raw_archive.zip':p,'completion.json':jb(dict(status='COMPLETE',completed_jobs=len(rows),planned_jobs=560,development_gates_passed=20,ground_truth_used=False))})
    final=Path(CFG['output_dir'])/'PresenceIQ_V13_6A_COMPLETE.zip';zip_payload(final,members,VERSION,'COMPLETE',sig);verify_zip(final);dst=drive/final.name;atomic(dst,final.read_bytes());print('[OUTPUT]',dst,flush=True)
    print(agg[agg.budget.isin([0,20,100])].to_string(index=False))
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(final))

def main():
    require(CFG['stage'] in ('COLLECT','REPLAY'),'Set stage to COLLECT or REPLAY')
    from google.colab import drive
    drive.mount('/content/drive');d=Path(CFG['drive_dir']);d.mkdir(parents=True,exist_ok=True)
    torch,cv2,env=init_env();print('PRESENCEIQ V13.6A |',CFG['stage'],'| FROZEN CROSS-VIDEO | NO GT',flush=True);print('[DESIGN]',DESIGN_SHA,'560 policy jobs, 20 development gates',flush=True)
    if CFG['stage']=='COLLECT':collect(d,torch,cv2,env)
    else:replay(d,torch,cv2,env)
if __name__=='__main__':main()
