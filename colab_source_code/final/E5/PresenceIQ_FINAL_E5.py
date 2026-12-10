# PresenceIQ FINAL-E5 | measured online sequential efficiency | T4 GPU
# Existing AIRC classroom development frames only; no training, no accuracy claims.
CFG=dict(accept_airc_terms=False, input_dir='/content',
    airc_root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    drive_dir='/content/drive/MyDrive/PresenceIQ/FINAL_E5',
    weights=None, w01_zip=None, w02_zip=None, fixture_path=None,
    install_dependencies=True, max_new_jobs=None, auto_download=True)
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




INPUTS={'001_W01': {'name': 'PresenceIQ_V13_3D1_001_W01_ANNOTATION_READY.zip', 'size': 49431394, 'sha256': '024f8a0a4b4e56a498e4ce86265b9a75f3d62ba649dbf75d836d9a3346ae3357'}, '001_W02': {'name': 'PresenceIQ_V13_5A_001_W02_ANNOTATION_READY.zip', 'size': 50093988, 'sha256': 'a011aa0b7964f57387a0fc9130f96471baac725ce59a99828be9e1a45eb194f3'}}

import gc, random, warnings, platform, uuid
VERSION='FINAL-E5-online-efficiency-v1'
VARIANTS=[('FP32',100,0),('FP16',0,0),('PATU_V2',20,0),('V21',20,0),('PERIODIC',20,0),('INIT_RANDOM',20,42),('INIT_RANDOM',20,43),('INIT_RANDOM',20,44)]
REPEATS=3
WARMUP=10
N=100
DESIGN=dict(version=VERSION,inputs=INPUTS,model_sha256=MODEL_SHA,fixture_sha256=FIXTURE_SHA,
    detector=DETECTOR,trackers=TRACKERS,policy=POLICY,variants=VARIANTS,repeats=REPEATS,
    warmup_per_model=WARMUP,frames_per_job=N,order_seed=27182,
    workload='two pre-existing development windows from one AIRC recording; offline decoded BGR, batch=1',
    timed_scope='synchronized serial model.predict, CPU transfer/validation, causal selection and native tracker; no disk/decode/model load/warmup',
    fixed_schedule='no unnecessary adaptive features for fixed controls',
    memory='per-job isolated model residency; PyTorch allocator peaks, not whole-device VRAM',
    limitations=['one recording, one GPU/runtime class, no camera/IO/deployment claims','no GT accuracy evaluated','known 100-frame horizon; no claimed live attendance or energy measurement','sequential synchronization and instrumentation overhead included'])
# JSON normalizes tuples for checkpoint comparisons.
DESIGN=json.loads(jb(DESIGN)); DESIGN_SHA=sha(jb(DESIGN))

def make_plan():
    jobs=[]
    for rep in range(1,REPEATS+1):
        block=[dict(window=w,baseline=b,method=m,budget=k,seed=s,repeat=rep) for w in INPUTS for b in BASELINES for m,k,s in VARIANTS]
        random.Random(27182+rep).shuffle(block);jobs.extend(block)
    for i,j in enumerate(jobs):j['order']=i+1;j['key']=f"{j['window']}_{j['baseline']}_{j['method']}_{j['seed']}_r{j['repeat']}"
    return jobs
PLAN=make_plan()

def locate(explicit,name,expected,size=None):
    if explicit:
        p=Path(explicit);require(p.is_file(),'Missing configured input: '+str(p));require((size is None or p.stat().st_size==size) and digest(p)==expected,'Configured input fingerprint mismatch: '+str(p));return p
    # Only search the PresenceIQ research tree, not unrelated Drive contents.
    roots=[Path(CFG['input_dir']),Path('/content/drive/MyDrive/PresenceIQ')]
    for root in roots:
        if not root.is_dir():continue
        for p in sorted(root.rglob(name)) if root.name=='PresenceIQ' else sorted(root.glob('*.zip')):
            if not p.is_file() or (size is not None and p.stat().st_size!=size):continue
            if size is None and 'Fixture' not in p.name:continue
            if digest(p)==expected:return p
    # Accept renamed duplicate downloads in research tree, filtered by size.
    if size is not None and roots[1].is_dir():
        for p in roots[1].rglob('*.zip'):
            if p.is_file() and p.stat().st_size==size and digest(p)==expected:return p
    return None

def read_images(p,cv2,window):
    m=verify_zip(p,INPUTS[window]['sha256']);frames=[]
    with zipfile.ZipFile(p) as z:
        names=[f'frames/{i:06d}.jpg' for i in range(1,N+1)]
        require(set(names)=={n for n in m['file_hashes'] if n.startswith('frames/')},'Frame inventory mismatch')
        for n in names:
            b=z.read(n);im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
            require(im is not None and im.shape==(1080,1920,3),'Unexpected image shape '+n);frames.append(im)
    return frames

def predict_boxes(m,im,half):
    r=m.predict(im,device=0,half=half,classes=[0],conf=.10,imgsz=640,iou=.70,max_det=300,verbose=False)[0]
    require(bool(m.predictor.model.fp16)==half,'Backend precision mismatch')
    a=r.boxes.data.detach().cpu().float().numpy() if r.boxes is not None else np.empty((0,6))
    require(a.ndim==2 and a.shape[1]==6 and np.isfinite(a).all(),'Unexpected detector output')
    boxes=[dict(zip(RAW,map(float,row))) for row in a if row[2]>row[0] and row[3]>row[1]];validate_boxes(boxes);return boxes

def online_loop(j,images,infer,sync,session_factory=NativeSession,clock=time.perf_counter):
    # Pure FP32 uses one FP32 call; hybrids always pay FP16 + optional FP32.
    tr=TRACKERS[j['baseline']];ss=session_factory(tr,j['window']);sel=FrozenSelector(j['method'],j['budget'],j['seed'],len(images));prev=None;rows=[];out=[]
    adaptive=j['method'] in ('PATU_V2','V21');pure=j['method'] in ('FP32','FP16')
    sync();loop_start=clock()
    for i,im in enumerate(images,1):
        t=clock();a=infer(im,j['method']=='FP32');sync();t1=clock()
        if pure:take=j['method']=='FP32'
        else:
            r=features(a,prev,ss.prev,ss.state(),tr) if adaptive else {'old_risk':0.}
            take,_=sel.decide(i,r)
        t2=clock();chosen=infer(im,True) if take and not pure else a
        if take and not pure:sync()
        t3=clock();tracks=ss.step(chosen);t4=clock();prev=a
        rows.append(dict(frame=i,primary_ms=(t1-t)*1000,selection_ms=(t2-t1)*1000,extra_fp32_ms=(t3-t2)*1000 if take and not pure else 0.,dispatch_ms=0. if take and not pure else (t3-t2)*1000,tracker_ms=(t4-t3)*1000,total_ms=(t4-t)*1000,verified=bool(take),fp16_calls=int(j['method']!='FP32'),fp32_calls=int(take),proposal_count=len(chosen),track_count=len(tracks)))
        out.append(tracks)
    sync();wall=clock()-loop_start
    require(sum(r['verified'] for r in rows)==j['budget'],'Verification quota mismatch');require(sum(r['fp16_calls'] for r in rows)==(0 if j['method']=='FP32' else len(images)),'FP16 call count mismatch')
    # Output hash contains no trajectory IDs or boxes themselves.
    return rows,sha(jb(out)),wall

def system_snapshot():
    try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
    except Exception:return None

def bench(j,images,weights,torch):
    from ultralytics import YOLO
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    start_snapshot=system_snapshot();start=time.perf_counter();models={}
    try:
        modes=[True] if j['method']=='FP32' else [False] if j['method']=='FP16' else [False,True]
        for fp32 in modes:
            models[fp32]=YOLO(str(weights));require(models[fp32].names[0].lower()=='person','Unexpected class')
            for im in images[:WARMUP]:predict_boxes(models[fp32],im,not fp32)
        torch.cuda.synchronize();setup=time.perf_counter()-start
        resident_alloc=torch.cuda.memory_allocated();resident_reserved=torch.cuda.memory_reserved();torch.cuda.reset_peak_memory_stats()
        rows,output_hash,wall=online_loop(j,images,lambda im,fp32:predict_boxes(models[fp32],im,not fp32),torch.cuda.synchronize)
        mem=dict(resident_allocated_bytes=resident_alloc,resident_reserved_bytes=resident_reserved,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        return dict(job=j,frames=rows,output_sha256=output_hash,loop_wall_seconds=wall,setup_seconds=setup,memory=mem,before_gpu=start_snapshot,after_gpu=system_snapshot())
    finally:
        models.clear();gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()

def summarize_one(p):
    j=p['job'];r=p['frames'];n=len(r);require(n==N and [x['frame'] for x in r]==list(range(1,N+1)),'Frame inventory mismatch')
    require(sum(x['fp32_calls'] for x in r)==j['budget'] and sum(x['fp16_calls'] for x in r)==(0 if j['method']=='FP32' else N),'Call accounting mismatch')
    for x in r:
        require(all(math.isfinite(x[k]) and x[k]>=0 for k in ('primary_ms','selection_ms','extra_fp32_ms','dispatch_ms','tracker_ms','total_ms')) and x['total_ms']>0,'Invalid timing')
        require(abs(x['total_ms']-sum(x[k] for k in ('primary_ms','selection_ms','extra_fp32_ms','dispatch_ms','tracker_ms'))) <= max(.1,x['total_ms']*.001),'Timing component mismatch')
    a=np.array([x['total_ms'] for x in r]);return dict(**j,n_frames=n,fp32_calls=sum(x['fp32_calls'] for x in r),fp16_calls=sum(x['fp16_calls'] for x in r),mean_ms=float(a.mean()),p50_ms=float(np.percentile(a,50)),p95_ms=float(np.percentile(a,95)),p99_ms=float(np.percentile(a,99)),service_fps=float(1000/a.mean()),loop_fps=n/p['loop_wall_seconds'],primary_mean_ms=float(np.mean([x['primary_ms'] for x in r])),selection_mean_ms=float(np.mean([x['selection_ms'] for x in r])),extra_fp32_mean_ms=float(np.mean([x['extra_fp32_ms'] for x in r])),tracker_mean_ms=float(np.mean([x['tracker_ms'] for x in r])),setup_seconds=p['setup_seconds'],**p['memory'],output_sha256=p['output_sha256'],schedule_sha256=sha(jb([x['frame'] for x in r if x['verified']])),session=p['session'])

def aggregate(records):
    df=pd.DataFrame(records);keys=['window','baseline','repeat'];ref=df[df.method=='FP32'][keys+['mean_ms','loop_fps']].rename(columns={'mean_ms':'fp32_mean_ms','loop_fps':'fp32_loop_fps'});require(not ref.duplicated(keys).any(),'Duplicate matched references')
    df=df.merge(ref,on=keys,how='left',validate='many_to_one');df['speedup_vs_fp32']=df.fp32_mean_ms/df.mean_ms;df['latency_reduction_pct']=100*(1-df.mean_ms/df.fp32_mean_ms)
    # Average random seeds within each matched block before macro aggregation.
    nums=['mean_ms','p50_ms','p95_ms','p99_ms','service_fps','loop_fps','selection_mean_ms','extra_fp32_mean_ms','tracker_mean_ms','peak_allocated_bytes','peak_reserved_bytes','speedup_vs_fp32','latency_reduction_pct']
    blocks=df.groupby(keys+['method'],as_index=False)[nums].mean();macro=blocks.groupby('method',as_index=False)[nums].mean();macro['matched_blocks']=macro.method.map(blocks.groupby('method').size())
    stability=df.groupby(['window','baseline','method','seed']).agg(repeats=('repeat','size'),distinct_output_hashes=('output_sha256','nunique'),distinct_schedule_hashes=('schedule_sha256','nunique')).reset_index()
    return df,blocks,macro,stability

def main():
    print('PRESENCEIQ FINAL-E5 | T4 | measured online efficiency | 96 jobs',flush=True)
    if not CFG['accept_airc_terms']:
        print('[STOP] Confirm AIRC data terms permit private offline academic cloud processing, then set accept_airc_terms=True. No data read.');return
    import torch
    if not torch.cuda.is_available():print('[STOP] Select T4 GPU.');return
    require('T4' in torch.cuda.get_device_name(0),'Use Tesla T4 for the fixed hardware protocol')
    from google.colab import drive,files
    drive.mount('/content/drive');d=Path(CFG['drive_dir']);d.mkdir(parents=True,exist_ok=True)
    final=d/'PresenceIQ_FINAL_E5_COMPLETE.zip'
    if final.is_file():
        m=verify_zip(final);require(m['signature']['design_sha256']==DESIGN_SHA,'Existing archive has different design');print('[ALREADY COMPLETE]',final)
        if CFG['auto_download']:files.download(str(final))
        return
    inputs={}
    for w,v in INPUTS.items():
        p=locate(CFG['w01_zip' if w.endswith('W01') else 'w02_zip'],v['name'],v['sha256'],v['size'])
        if p is None:print('[MISSING]',v['name'],'upload to /content or specify path in CFG');return
        inputs[w]=p;print('[INPUT PIN PASS]',w,flush=True)
    fix=locate(CFG['fixture_path'],'PresenceIQ_V13_6A_Frozen_Development_Fixture.zip',FIXTURE_SHA,2071817)
    if fix is None:print('[MISSING] PresenceIQ_V13_6A_Frozen_Development_Fixture.zip; upload to /content or specify fixture_path');return
    weights=Path(CFG['weights']) if CFG['weights'] else Path(CFG['airc_root'])/MODEL_REL
    require(weights.is_file() and digest(weights)==MODEL_SHA,'Frozen model missing or hash mismatch: '+str(weights));print('[MODEL PIN PASS]')
    torch,cv2,env=init_env();torch.manual_seed(42);np.random.seed(42);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cpu=platform.processor(),tf32=False,driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip())
    try:env['cpu_model']=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
    except Exception:pass
    sig=dict(design_sha256=DESIGN_SHA,environment=env);lock=d/'signature.json';session=str(uuid.uuid4());cache=d/'jobs';cache.mkdir(exist_ok=True)
    if lock.exists():require(read(lock)==sig,'Runtime environment changed. Restore original runtime versions or use a new drive_dir; do not mix benchmarks.')
    else:dump(lock,sig)
    verify_zip(fix,FIXTURE_SHA);gates=run_gates(fix,d,sig);require(len(gates)==20 and all(x['passed'] for x in gates),'Historical reconstruction failure')
    images={w:read_images(p,cv2,w) for w,p in inputs.items()};print('[FRAME PASS] 200 verified private images',flush=True)
    # Ultralytics logs warnings for deprecated half argument; keep pinned API and suppress only that warning.
    import logging
    from ultralytics.utils import LOGGER
    class HalfWarningFilter(logging.Filter):
        def filter(self,record):return not ('half' in record.getMessage() and 'deprecated' in record.getMessage())
    for handler in LOGGER.handlers:handler.addFilter(HalfWarningFilter())
    records=[];payloads=[];new=0
    for j in PLAN:
        p=cache/(j['key']+'.json')
        if p.exists():
            o=load_record(p);require(o['signature']==sig and o['job']==j,'Checkpoint mismatch')
        else:
            if CFG['max_new_jobs'] is not None and new>=CFG['max_new_jobs']:break
            o=bench(j,images[j['window']],weights,torch);o.update(signature=sig,session=session);summarize_one(o);save_record(p,o);new+=1
        records.append(summarize_one(o));payloads.append(o);print('[JOB]',len(records),'/96',j['key'],f"{records[-1]['mean_ms']:.3f} ms",flush=True)
    if len(records)!=len(PLAN):print('[PAUSED]',len(records),'completed; rerun same notebook to resume.');return
    df,blocks,macro,stability=aggregate(records);require(len(df)==96 and len(blocks)==72,'Aggregate shape mismatch')
    members={'design.json':jb(DESIGN),'job_plan.json':jb(PLAN),'signature.json':jb(sig),'development_gates.csv':d/'development_gates.csv','job_metrics.csv':df.to_csv(index=False).encode(),'matched_blocks.csv':blocks.to_csv(index=False).encode(),'macro_metrics.csv':macro.to_csv(index=False).encode(),'repeat_stability.csv':stability.to_csv(index=False).encode(),'frame_timings.csv':csvbytes([dict(key=o['job']['key'],**r) for o in payloads for r in o['frames']]),'job_environment.csv':csvbytes([dict(key=o['job']['key'],session=o['session'],before_gpu=o['before_gpu'],after_gpu=o['after_gpu']) for o in payloads])}
    zip_payload(final,members,VERSION,'COMPLETE',sig);verify_zip(final);print(macro[['method','mean_ms','p95_ms','loop_fps','speedup_vs_fp32']].to_string(index=False));print('[E5 COMPLETE]',final,flush=True)
    if CFG['auto_download']:files.download(str(final))

if __name__=='__main__':main()
