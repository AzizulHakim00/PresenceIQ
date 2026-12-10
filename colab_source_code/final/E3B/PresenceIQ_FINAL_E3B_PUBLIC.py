# PresenceIQ FINAL-E3B — restricted offline IndoorCrowd benchmark
# Single cell. COLLECT on T4, then REPLAY on CPU. No surveillance/re-ID use.
CFG=dict(stage='COLLECT', accept_dataset_terms=False,
    archive=None, input_dir='/content', weights=None,
    root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    drive_dir='/content/drive/MyDrive/PresenceIQ/FINAL_E3B',
    fixture_path='/content/drive/MyDrive/PresenceIQ/V13_6A_frozen/PresenceIQ_V13_6A_Frozen_Development_Fixture.zip',
    install_dependencies=True, max_new_frames=None, max_new_jobs=None,
    checkpoint_every_frames=10, auto_download=True)
from pathlib import Path


import os, sys, io, json, hashlib, zipfile, time, math, inspect, subprocess, importlib.metadata as md, shutil, tempfile, copy


from types import SimpleNamespace


import numpy as np


import pandas as pd


from scipy.optimize import linear_sum_assignment


MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'


MODEL_REL='training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt'


FIXTURE_SHA='67e448ddb6bab69d8a18e4d952f5acdba2482face4642df5da85aad9bac65ba1'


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


SEEDS=(42,43,44)


METHODS=('PATU_V2','V21','PERIODIC','CONFIDENCE','INIT_PERIODIC','RANDOM','INIT_RANDOM')


PRECISIONS=('GPU_FP32','GPU_FP16')


DETECTOR=dict(imgsz=640,conf=.10,iou=.70,max_det=300,classes=[0],jpeg_quality=95,seed=42,tf32=False)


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
    require(len(primary)==len(donor) and len(primary) in (50,100),'Invalid primary length');tr=TRACKERS[j['baseline']];ss=session_factory(tr,j['window']);sel=FrozenSelector(j['method'],j['budget'],j['seed'],n=len(primary));prev=None;tracks=[];trace=[]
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


def zip_payload(p,members,schema,status,signature):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        hashes={}
        for n,v in sorted(members.items()):
            if isinstance(v,Path):hashes[n]=digest(v);z.write(v,n)
            else:hashes[n]=sha(v);z.writestr(n,v)
        z.writestr('manifest.json',jb(dict(schema=schema,status=status,signature=signature,file_hashes=hashes)))
    os.replace(tmp,p)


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



import base64,zlib,re,warnings
from pathlib import PurePosixPath
def obj_rows(o):
    if isinstance(o,list):
        require(all(isinstance(x,dict) for x in o),'Objects list is not records');return o
    require(isinstance(o,dict),'Unexpected objects representation')
    require('bbox' in o and 'track_id' in o,'Missing bbox/track_id arrays')
    require(isinstance(o['bbox'],list),'bbox is not an array')
    n=len(o['bbox']);keys=[k for k,v in o.items() if isinstance(v,list)]
    require(all(len(o[k])==n for k in keys),'Unequal objects array lengths')
    return [{k:o[k][i] for k in keys} for i in range(n)]

def int_exact(v):
    require(v is not None and not isinstance(v,bool),'Missing/non-integer index')
    f=float(v);require(math.isfinite(f) and f.is_integer(),'Noninteger index');return int(f)

def frame_number(name):
    # Author's sample_frames.py and benchmark_mot.py explicitly use frame_00001.jpg.
    # Never use row index, lexicographic order, or global image ID as time.
    base=PurePosixPath(str(name).replace('\\','/')).name
    m=re.fullmatch(r'frame_(\d+)\.(?:jpg|jpeg|png)',base,re.I)
    return int(m.group(1)) if m else None


def box_diagnostic(b,w,h):
    if not isinstance(b,(list,tuple)) or len(b)!=4:return 'malformed'
    try:x,y,bw,bh=map(float,b)
    except Exception:return 'malformed'
    if not all(map(math.isfinite,(x,y,bw,bh))):return 'nonfinite'
    if bw<=0 or bh<=0:return 'nonpositive_size'
    if x+bw<=0 or y+bh<=0 or x>=w or y>=h:return 'fully_outside'
    if x<0 or y<0 or x+bw>w or y+bh>h:
        if x>=-1 and y>=-1 and x+bw<=w+1 and y+bh<=h+1:return 'boundary_1px'
        return 'partially_outside'
    return 'inside'



def canon(x):return sha(json.dumps(x,sort_keys=True,allow_nan=False).encode())
def fixture_external(d):
    p=Path(CFG['fixture_path'])
    if not p.is_file():
        for q in Path('/content').glob('*Fixture*.zip'):
            if digest(q)==FIXTURE_SHA:
                atomic(p,q.read_bytes());break
    if not p.is_file():
        from google.colab import files
        print('Upload the EXACT PresenceIQ_V13_6A_Frozen_Development_Fixture.zip, not a raw or results ZIP.',flush=True);u=files.upload();hits=[Path(n) for n in u if Path(n).is_file() and digest(n)==FIXTURE_SHA];require(len(hits)==1,'Exact V13.6A development fixture required');atomic(p,hits[0].read_bytes())
    verify_zip(p,FIXTURE_SHA);return p

def init_trackeval():
    if version('trackeval')!='1.1.0':
        require(CFG['install_dependencies'] and 'trackeval' not in sys.modules,'Restart runtime for pinned TrackEval');subprocess.check_call([sys.executable,'-m','pip','install','-q','--no-deps','trackeval==1.1.0'])
    import trackeval
    require(version('trackeval')=='1.1.0','TrackEval mismatch');return trackeval


AUDIT_SHA='f7fe8784b950abdb7e28e3395bdf732461bb609c00a52a58cd57a8cc1f5e6ad0'
CANDIDATE_SOURCE_SHA='558a549bd3f39ad4416e6ea96ede40e983cd1f790aca3c529c7ba80d701c544f'
PLAN_BYTES_SHA='981222b5ad52187dc336cae18c7f7e374a8c11c8ebbd10138a4491db1ec5cb03'
RECEIPTS={'acs_ec': {'member': 'PresenceIQ_Final_Research/IndoorCrowd/acs_ec-00000-of-00001.parquet', 'sha256': '2d0cdeef7f2d99c6b18a61ea25205c71e307053634f516a969ee98d91015be23', 'size': 42614010}, 'acs_eg': {'member': 'PresenceIQ_Final_Research/IndoorCrowd/acs_eg-00000-of-00001.parquet', 'sha256': 'ad9cfb68c68b832c59a6c046b447113d91b228358743f0f230315b621949ea56', 'size': 34439164}, 'ie_central': {'member': 'PresenceIQ_Final_Research/IndoorCrowd/ie_central-00000-of-00001.parquet', 'sha256': 'c4b4c101bfb36a0205f86c75830211fcbe931e5f04470c6a421c4b3a2d08d99c', 'size': 149326713}, 'r_central': {'member': 'PresenceIQ_Final_Research/IndoorCrowd/r_central-00000-of-00001.parquet', 'sha256': 'b99754a397609c2e96ea5b40f3e2cde90eb7382b2f1dfbdf90ea237b7dcbc4d8', 'size': 83053542}}
EXPECTED_ROWS={'acs_ec':174,'acs_eg':215,'ie_central':536,'r_central':380}
PACKED_PLAN_PATH=Path(CFG['input_dir'])/'PresenceIQ_FINAL_E3B_private_plan.b64'
VERSION='FINAL-E3B-indoor-frozen-v1'
packed=zlib.decompress(base64.b64decode(PACKED_PLAN_PATH.read_text(encoding='ascii').strip()));require(sha(packed)==PLAN_BYTES_SHA,'Embedded plan corrupted')
CANDIDATES=json.loads(packed)
WINDOWS=[];SELECTED={s:{} for s in RECEIPTS};PLAN=[]
for cohort in ('primary100','diagnostic50'):
    for w in CANDIDATES[cohort]:
        n=w['frame_count'];key=f"{w['scene']}_{w['sequence_key']}_{n}"
        require(n==len(w['rows']) and all(r['clean'] and not r['flags'] and r['sequence_key']==w['sequence_key'] and r['scene']==w['scene'] for r in w['rows']),'Bad audit selection')
        require([r['frame'] for r in w['rows']]==list(range(w['rows'][0]['frame'],w['rows'][0]['frame']+n)),'Noncontiguous window')
        require(len({(r['width'],r['height'],r['file_parent_key']) for r in w['rows']})==1,'Inconsistent clip metadata')
        WINDOWS.append(dict(w,window=key,cohort=cohort))
        for r in w['rows']:
            prev=SELECTED[w['scene']].setdefault(r['row'],r);require(prev==r,'Overlap mismatch')
        for b in BASELINES:
            for method,k in [('FP16',0),('FP32',n)]+[(m,n//5) for m in METHODS]:
                for seed in SEEDS if method in ('RANDOM','INIT_RANDOM') else (0,):PLAN.append(dict(window=key,baseline=b,method=method,budget=k,seed=seed))
require(len(WINDOWS)==10 and len(PLAN)==260 and sum(map(len,SELECTED.values()))==500,'Unexpected frozen plan size')
DESIGN=dict(version=VERSION,audit_archive_sha256=AUDIT_SHA,audit_candidate_sha256=CANDIDATE_SOURCE_SHA,embedded_plan_sha256=PLAN_BYTES_SHA,model_sha256=MODEL_SHA,fixture_sha256=FIXTURE_SHA,parquet_receipts=RECEIPTS,windows=WINDOWS,plan=PLAN,detector={k:v for k,v in DETECTOR.items() if k!='jpeg_quality'},trackers=TRACKERS,policy=POLICY,weights=WEIGHTS,trackeval='1.1.0',primary_budget_fraction=.2,limits=['Offline noncommercial anonymous benchmark only, no surveillance or re-identification','Published 2552 tracking frames versus 1305 actual rows; only preselected clean windows; two primary recordings, eight diagnostic recordings, overlap across cohorts','Author benchmark uses TLWH; category 0 person; use released top-left XYWH directly without +/-1 shift, area and annotation hashes verified','Consecutive filename indices within recording; cadence unresolved (3 vs 5 FPS); no time, dwell or speed claims','Native tracker frame_rate=30 where supported to preserve frozen policy, in sample steps, not actual capture FPS','No GT-dependent prediction filtering, no interpolation, no clipping of GT, no model tuning, no new training','Not official leaderboard; label completeness and source coordinate origin not independently established; two primary clips are descriptive only','Diagnostic 50-frame windows use identical policy formulas with known horizon 50 and budget 10; separate from primary; not independent additional samples'])
DESIGN=json.loads(jb(DESIGN));DESIGN_SHA=sha(jb(DESIGN))

def _local_parquets(root,folder,dirs,files):
    rel=Path(folder).relative_to(root);dirs[:]=[d for d in dirs if d not in ('drive','.config','sample_data') and not d.startswith('.') and len(rel.parts)<3]
    return [Path(folder)/n for n in files if n.lower().endswith('.parquet')]

def discover(root):
    root=Path(root);require(root.is_dir(),'Missing input folder '+str(root));found={};candidates=[]
    if CFG['archive'] is not None:
        p=Path(CFG['archive']);require(p.is_file() and zipfile.is_zipfile(p),'Configured archive missing/incomplete: '+str(p));candidates=[p]
    else:
        candidates=sorted(root.glob('*.zip'))
    for p in candidates:
        if not zipfile.is_zipfile(p):print('[UPLOAD INCOMPLETE OR INVALID]',p.name);continue
        with zipfile.ZipFile(p) as z:
            for s,v in RECEIPTS.items():
                hits=[i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename.replace('\\','/')).name==PurePosixPath(v['member']).name and i.file_size==v['size']]
                if len(hits)==1 and s not in found:found[s]=(p,hits[0].filename)
    for s,v in RECEIPTS.items():
        if s in found:continue
        for p in sorted(q for folder,dirs,files in os.walk(root) for q in _local_parquets(root,folder,dirs,files)):
            if p.stat().st_size!=v['size']:continue
            if digest(p)==v['sha256']:found[s]=(p,None);break
    if set(found)!=set(RECEIPTS):
        print('[ACTION REQUIRED] Upload the combined 741.99 MiB ZIP or all four original IndoorCrowd Parquet files to /content. Missing:',sorted(set(RECEIPTS)-set(found)));return None
    return found

def verified_inputs(found,td):
    paths={}
    for s,(p,member) in found.items():
        q=Path(td)/(s+'.parquet') if member else p
        if member:
            with zipfile.ZipFile(p) as z,z.open(member) as src,q.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
        require(q.stat().st_size==RECEIPTS[s]['size'] and digest(q)==RECEIPTS[s]['sha256'],'Dataset fingerprint mismatch '+s)
        paths[s]=q;print('[PIN PASS]',s,flush=True)
    return paths

def checked_row(row,r,cv2):
    s=r['scene'];rec=row['recording_id'];fn=row['file_name'];require(canon([s,rec])[:24]==r['sequence_key'] and canon(str(PurePosixPath(fn.replace('\\','/')).parent))[:16]==r['file_parent_key'],'Recording mismatch')
    require(frame_number(fn)==r['frame'] and int_exact(row['image_id'])==r['image_id'] and row['type']=='tracking' and str(row['scene']).lower().replace('-','_')==s,'Frame identity mismatch')
    image=row['image'];b=bytes(image['bytes'] if isinstance(image,dict) else image);require(sha(b)==r['image_sha256'],'Image hash mismatch');im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR);w,h=r['width'],r['height'];require(im is not None and im.shape==(h,w,3) and (row['width'],row['height'])==(w,h),'Decode mismatch')
    gt=[];hashes=[]
    for o in obj_rows(row['objects']):
        tid=int_exact(o['track_id']);cat=o['category'];bb=o['bbox'];require(tid>=0 and cat==0 and box_diagnostic(bb,w,h)=='inside','Unclean GT row');x,y,bw,bh=map(float,bb);ar=float(o['area']);require(math.isfinite(ar) and abs(ar-bw*bh)<=max(1,abs(bw*bh)*.001),'GT area mismatch');hashes.append(canon([tid,cat,repr(bb)]));gt.append(dict(track_id=tid,x1=x,y1=y,x2=x+bw,y2=y+bh))
    require(canon(hashes)==r['annotation_sha256'] and len(gt)==r['raw_objects']==len({q['track_id'] for q in gt}),'Annotation digest or IDs mismatch')
    return im,gt

def iter_selected(paths,cv2):
    import pyarrow.parquet as pq
    for s,p in paths.items():
        pf=pq.ParquetFile(p);require(pf.metadata.num_rows==EXPECTED_ROWS[s],'Row count mismatch '+s);i=-1;seen=set()
        for batch in pf.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                i+=1
                if i not in SELECTED[s]:continue
                r=SELECTED[s][i];im,gt=checked_row(row,r,cv2);seen.add(i);yield s,i,r,im,gt
        require(seen==set(SELECTED[s]) and i+1==EXPECTED_ROWS[s],'Incomplete selected input '+s)

def rawcheck(o,r,sig):
    require(o['signature']==sig and o['audit']==r and len(o['decoded_sha256'])==64 and set(o['boxes'])==set(PRECISIONS),'Raw record mismatch')
    require(len(o['gt'])==r['raw_objects'] and len({q['track_id'] for q in o['gt']})==len(o['gt']),'GT count mismatch')
    for a in o['boxes'].values():validate_boxes(a)
    return o

def collect(d,torch,cv2,env,found):
    weights=Path(CFG['weights']) if CFG['weights'] else Path(CFG['root'])/MODEL_REL
    require(weights.is_file() and digest(weights)==MODEL_SHA,'Frozen model missing or fingerprint mismatch: '+str(weights))
    torch.manual_seed(42);np.random.seed(42);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),tf32=False,pyarrow=version('pyarrow'))
    sig=dict(design_sha256=DESIGN_SHA,environment=env,model_sha256=MODEL_SHA)
    cache=d/'raw_shards';cache.mkdir(exist_ok=True);lock=cache/'signature.json'
    if lock.exists():require(read(lock)==sig,'GPU environment changed: restore matching runtime; do not mix checkpoints')
    with tempfile.TemporaryDirectory(dir='/content') as td:
        paths=verified_inputs(found,td)
        # All chosen frames checked before any inference; no model-based exclusions.
        n=sum(1 for _ in iter_selected(paths,cv2));require(n==500,'Preflight incomplete');print('[PREFLIGHT PASS] 500 unique image/annotation pairs; no inference yet',flush=True)
        dump(lock,sig)
        from ultralytics import YOLO
        models={v:YOLO(str(weights)) for v in PRECISIONS};require(all(m.names[0].lower()=='person' for m in models.values()),'Unexpected model class')
        done=new=0;members={'design.json':jb(DESIGN),'signature.json':jb(sig)}
        for s,i,r,im,gt in iter_selected(paths,cv2):
            p=cache/f'{s}_{i:05d}.json';name='raw/'+p.name
            if p.exists():rawcheck(load_record(p),r,sig)
            else:
                if CFG['max_new_frames'] is not None and new>=CFG['max_new_frames']:print('[PAUSED]',done,'pairs visited; rerun COLLECT');return
                pair={};drop={};cap={}
                for v in PRECISIONS:
                    m=models[v];half=v=='GPU_FP16';result=m.predict(im,device=0,half=half,classes=[0],conf=.10,imgsz=640,iou=.70,max_det=300,verbose=False)[0];require(bool(m.predictor.model.fp16)==half,'Precision mismatch');a=result.boxes.data.detach().cpu().float().numpy();require(a.ndim==2 and a.shape[1]==6 and np.isfinite(a).all(),'Unexpected proposal format');boxes=[dict(zip(RAW,map(float,row))) for row in a if row[2]>row[0] and row[3]>row[1]];validate_boxes(boxes);pair[v]=boxes;drop[v]=len(a)-len(boxes);cap[v]=len(a)==300
                o=dict(signature=sig,audit=r,decoded_sha256=sha(im.tobytes()),boxes=pair,gt=gt,degenerate_dropped=drop,cap_reached=cap);rawcheck(o,r,sig);save_record(p,o);new+=1
            members[name]=p;done+=1
            if done%CFG['checkpoint_every_frames']==0:print('[PAIR]',done,'/500',flush=True)
        require(done==500,'Incomplete collection');final=d/'PresenceIQ_FINAL_E3B_RAW_COMPLETE.zip';zip_payload(final,members,VERSION+'-raw','COMPLETE',sig);verify_zip(final);print('[RAW COMPLETE]',final,'500 unique paired frames, 1000 planned inference calls; switch stage=REPLAY and CPU',flush=True)

def trackeval_score(gt,pred,te):
    # Direct official metric classes on all valid person annotations; no MOT distractor filtering.
    require(len(gt)==len(pred)>0,'Sequence length mismatch')
    def remap(frames):
        ids=sorted({int(q['track_id']) for f in frames for q in f});m={i:k for k,i in enumerate(ids)};return [np.asarray([m[int(q['track_id'])] for q in f],dtype=int) for f in frames],len(ids)
    g,ng=remap(gt);p,npred=remap(pred)
    require(all(len(set(x))==len(x) for x in g+p),'Duplicate frame ID in metric input')
    data=dict(num_timesteps=len(gt),num_gt_ids=ng,num_tracker_ids=npred,num_gt_dets=sum(map(len,g)),num_tracker_dets=sum(map(len,p)),gt_ids=g,tracker_ids=p,similarity_scores=[iou(a,b) for a,b in zip(gt,pred)])
    h=te.metrics.HOTA({'PRINT_CONFIG':False}).eval_sequence(data);c=te.metrics.CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}).eval_sequence(data);i=te.metrics.Identity({'THRESHOLD':.5,'PRINT_CONFIG':False}).eval_sequence(data)
    gc=np.array(list(map(len,gt)));pc=np.array(list(map(len,pred)));diff=pc-gc
    out=dict(HOTA=float(np.mean(h['HOTA'])),DetA=float(np.mean(h['DetA'])),AssA=float(np.mean(h['AssA'])),IDF1=float(i['IDF1']),MOTA=float(c['MOTA']),IDSW=int(c['IDSW']),FP=int(c['CLR_FP']),FN=int(c['CLR_FN']),TP=int(c['CLR_TP']),count_MAE=float(np.mean(abs(diff))),count_RMSE=float(np.sqrt(np.mean(diff**2))),count_bias=float(np.mean(diff)),GT_observations=int(gc.sum()),pred_observations=int(pc.sum()));require(all(math.isfinite(v) for v in out.values()),'Nonfinite metrics');require(out['TP']+out['FN']==out['GT_observations'] and out['TP']+out['FP']==out['pred_observations'],'Metric conservation failure');return out

def metric_gate(te):
    g=[[dict(track_id=0,x1=0,y1=0,x2=10,y2=10)] for _ in range(4)];p=[[dict(q,track_id=1) for q in f] for f in g];a=trackeval_score(g,p,te);require(all(abs(a[k]-1)<1e-8 for k in ['HOTA','DetA','AssA','IDF1','MOTA']) and a['count_MAE']==0,'Perfect gate failed');p[2:]=[[dict(q,track_id=2) for q in f] for f in p[2:]];b=trackeval_score(g,p,te);require(b['IDF1']<1 and b['AssA']<1 and b['count_MAE']==0,'ID switch gate failed');c=trackeval_score(g,[[] for _ in g],te);require(c['FN']==4 and c['FP']==0 and c['count_MAE']==1,'Empty prediction gate failed');print('[METRIC GATES PASS] perfect, ID switch, empty prediction',flush=True)

def export_review(d,final):
    m=verify_zip(final);out=d/'PresenceIQ_FINAL_E3B_REVIEW.zip'
    with zipfile.ZipFile(final) as z:
        names=['protocol.json','development_gates.csv','summary.csv','window_means.csv','macro_means.csv','completion.json','ground_truth_counts.csv']
        payload={n:z.read(n) for n in names}
    payload['review_provenance.json']=jb(dict(full_archive_sha256=digest(final),design_sha256=DESIGN_SHA,audit_archive_sha256=AUDIT_SHA,limits=DESIGN['limits'],scope='Aggregate metrics, anonymous per-frame counts and historical gate summaries only; no images, boxes, track IDs or source recordings. Share only if dataset terms permit.'))
    zip_payload(out,payload,VERSION+'-review','COMPLETE',m['signature']);verify_zip(out);print('[REVIEW EXPORT]',out,flush=True);return out

def replay(d,env):
    p=d/'PresenceIQ_FINAL_E3B_RAW_COMPLETE.zip';require(p.is_file(),'Complete COLLECT first');m=verify_zip(p);require(m['schema']==VERSION+'-raw' and m['status']=='COMPLETE','Wrong raw archive');fix=fixture_external(d);te=init_trackeval();env['trackeval']=version('trackeval');sig=dict(design_sha256=DESIGN_SHA,raw_sha256=digest(p),fixture_sha256=FIXTURE_SHA,environment=env);work=d/'replay'/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);dump(work/'protocol.json',sig)
    gates=run_gates(fix,work,sig);require(len(gates)==20,'Missing reconstruction gates');metric_gate(te)
    raw={};rows=[];members={};refs={};new=0
    with zipfile.ZipFile(p) as z:
        require(json.loads(z.read('design.json'))==DESIGN,'Frozen design mismatch');cs=json.loads(z.read('signature.json'));require(cs==m['signature'] and cs['design_sha256']==DESIGN_SHA,'Raw signature mismatch')
        for s,rs in SELECTED.items():
            for i,r in rs.items():
                a=json.loads(z.read(f'raw/{s}_{i:05d}.json'));require(sha(jb(a['payload']))==a['sha256'],'Raw digest mismatch');raw[(s,i)]=rawcheck(a['payload'],r,cs)
        for w in WINDOWS:
            s=w['window'];rs=[raw[(w['scene'],r['row'])] for r in w['rows']];a=[r['boxes']['GPU_FP16'] for r in rs];b32=[r['boxes']['GPU_FP32'] for r in rs];gt=[r['gt'] for r in rs];n=w['frame_count']
            def factory(tr,window):
                ss=NativeSession(tr,window);ss.dummy=np.zeros((w['rows'][0]['height'],w['rows'][0]['width'],3),np.uint8);return ss
            for j in [v for v in PLAN if v['window']==s]:
                b,k,method=j['baseline'],j['budget'],j['method'];key=(s,b);dest=work/(jobkey(j)+'.zip')
                if key not in refs:
                    refj=dict(window=s,baseline=b,method='FP32',budget=n,seed=0);ref,tr,no=run(a,b32,refj,factory);rep,_,no2=run(a,b32,refj,factory);require(all(g['passed'] for g in gate(ref,rep)) and no==no2,'FP32 repeat failed');refs[key]=(ref,tr,no)
                if dest.exists():
                    mm=verify_zip(dest);require(mm['signature']==dict(job=j,run=sig) and mm['status']=='COMPLETE','Cached receipt mismatch')
                    with zipfile.ZipFile(dest) as zz:r=json.loads(zz.read('result.json'))
                    require(all(r[x]==v for x,v in j.items()) and r['verified_frames']==k,'Cached quota mismatch')
                else:
                    if CFG['max_new_jobs'] is not None and new>=CFG['max_new_jobs']:print('[PAUSED]',len(rows),'jobs saved');return
                    if method=='FP32':t,tr,no=refs[key]
                    else:t,tr,no=run(a,b32,j,factory)
                    if method=='FP16':
                        rep,_,no2=run(a,b32,j,factory);require(all(g['passed'] for g in gate(t,rep)) and no==no2,'FP16 repeat failed')
                    num,fr,ma=score(refs[key][0],t);acc=trackeval_score(gt,t,te);r=dict(**j,**num,**acc,cohort=w['cohort'],scene=w['scene'],sequence_key=w['sequence_key'],frame_count=n,verified_frames=sum(v['verified'] for v in tr),native_untracked_rows=no,gt_sha256=sha(jb(gt)));require(r['verified_frames']==k,'Budget mismatch');payload={'result.json':jb(r),'tracks.csv':csvbytes(flat_tracks(t),['frame']+TRACK),'frames.csv':csvbytes(fr),'matches.csv':csvbytes(ma,['frame','reference_id','other_id','iou']),'selection_trace.csv':csvbytes(tr)};zip_payload(dest,payload,VERSION+'-job','COMPLETE',dict(job=j,run=sig));verify_zip(dest);new+=1
                rows.append(r);members[jobkey(j)+'.zip']=dest;print('[JOB]',len(rows),'/',len(PLAN),w['cohort'],w['scene'],b,method,k,j['seed'],'HOTA',round(r['HOTA'],4),'IDF1',round(r['IDF1'],4),'MAE',round(r['count_MAE'],4),flush=True)
    require(len(rows)==260,'Incomplete replay');gt_counts=[dict(window=w['window'],cohort=w['cohort'],scene=w['scene'],frame=i,reference_count=len(raw[(w['scene'],r['row'])]['gt'])) for w in WINDOWS for i,r in enumerate(w['rows'],1)];df=pd.DataFrame(rows);metrics=METRICS+['HOTA','DetA','AssA','IDF1','MOTA','IDSW','FP','FN','TP','count_MAE','count_RMSE','count_bias'];per=df.groupby(['cohort','window','scene','sequence_key','baseline','method','budget'],as_index=False)[metrics].mean();agg=per.groupby(['cohort','baseline','method','budget'],as_index=False)[metrics].mean();agg['n_windows']=agg.cohort.map({'primary100':2,'diagnostic50':8});members.update({'design.json':jb(DESIGN),'protocol.json':jb(sig),'development_gates.csv':csvbytes(gates),'summary.csv':df.to_csv(index=False).encode(),'window_means.csv':per.to_csv(index=False).encode(),'macro_means.csv':agg.to_csv(index=False).encode(),'raw/paired_raw_archive.zip':p,'ground_truth_counts.csv':csvbytes(gt_counts),'completion.json':jb(dict(status='COMPLETE',jobs=260,unique_frames=500,primary_windows=2,diagnostic_windows=8,official_leaderboard=False))});final=d/'PresenceIQ_FINAL_E3B_COMPLETE.zip';zip_payload(final,members,VERSION,'COMPLETE',sig);verify_zip(final);print(agg[['cohort','baseline','method','budget','HOTA','IDF1','MOTA','count_MAE']].to_string(index=False));print('[FINAL-E3B COMPLETE]',final,flush=True);review=export_review(d,final)
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(review))

def main():
    print('PRESENCEIQ',VERSION,'|',CFG['stage'],'| 500 unique pairs | 260 replay jobs',flush=True)
    if not CFG['accept_dataset_terms']:
        print('Review https://huggingface.co/datasets/sebnae/IndoorCrowd and the accepted agreement. Enable accept_dataset_terms=True ONLY if offline noncommercial benchmark and cloud processing are permitted. No surveillance or personal re-identification; no data read.');return
    require(CFG['stage'] in ('COLLECT','REPLAY'),'Set stage COLLECT or REPLAY')
    from google.colab import drive
    drive.mount('/content/drive');d=Path(CFG['drive_dir']);d.mkdir(parents=True,exist_ok=True)
    final=d/'PresenceIQ_FINAL_E3B_COMPLETE.zip';raw=d/'PresenceIQ_FINAL_E3B_RAW_COMPLETE.zip'
    if final.is_file():
        mm=verify_zip(final);require(mm['schema']==VERSION and mm['signature']['design_sha256']==DESIGN_SHA,'Existing final design mismatch');print('[ALREADY COMPLETE]',final);review=export_review(d,final)
        if CFG['auto_download']:
            from google.colab import files
            files.download(str(review))
        return
    if CFG['stage']=='COLLECT' and raw.is_file():
        mm=verify_zip(raw);require(mm['signature']['design_sha256']==DESIGN_SHA,'Existing raw design mismatch');print('[RAW ALREADY COMPLETE] Switch stage=REPLAY, CPU. No additional inference.');return
    if CFG['stage']=='COLLECT':
        import torch
        if not torch.cuda.is_available():print('[ACTION REQUIRED] Select T4 GPU for COLLECT.');return
        found=discover(CFG['input_dir'])
        if found is None:return
        if version('pyarrow') is None:require(CFG['install_dependencies'],'pyarrow missing');subprocess.check_call([sys.executable,'-m','pip','install','-q','pyarrow'])
    torch,cv2,env=init_env();warnings.filterwarnings('ignore',message='.*half.*deprecated.*')
    if CFG['stage']=='COLLECT':collect(d,torch,cv2,env,found)
    else:replay(d,env)

if __name__=='__main__':main()
