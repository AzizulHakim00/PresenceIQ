# PresenceIQ V13.7A — frozen external MOT17 sampled benchmark
# Single-cell Google Colab. Read official dataset terms first.
CFG=dict(stage='COLLECT', accept_dataset_terms=False, download_if_missing=True,
    root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    drive_dir='/content/drive/MyDrive/PresenceIQ/V13_7A_MOT17',
    dataset_zip='/content/drive/MyDrive/PresenceIQ/external_datasets/MOT17.zip',
    fixture_path='/content/drive/MyDrive/PresenceIQ/V13_6A_frozen/PresenceIQ_V13_6A_Frozen_Development_Fixture.zip',
    install_dependencies=True, max_new_frames=None, max_new_jobs=None,
    checkpoint_every_frames=20, auto_download=True)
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


# New external protocol; no tuning or model fitting on MOT17.
import configparser, re, warnings, urllib.parse
VERSION='V13.7A-MOT17-frozen-v1'
URL='https://motchallenge.net/data/MOT17.zip'
SEQ_LENGTHS={'02':600,'04':1050,'05':837,'09':525,'10':654,'11':900,'13':750}
# Single central, contiguous 100-frame window per unique training sequence.
WINDOWS=[dict(window='MOT17-'+s+'-FRCNN',length=n,start=(n-100)//2+1,end=(n-100)//2+100) for s,n in SEQ_LENGTHS.items()]
PLAN=[]
for w in WINDOWS:
    for b in BASELINES:
        for m,k in [('FP16',0),('FP32',100)]+[(m,20) for m in METHODS]:
            for seed in SEEDS if m in ('RANDOM','INIT_RANDOM') else (0,):
                PLAN.append(dict(window=w['window'],baseline=b,method=m,budget=k,seed=seed))
DESIGN=dict(version=VERSION,source=URL,model_sha256=MODEL_SHA,fixture_sha256=FIXTURE_SHA,windows=WINDOWS,plan=PLAN,detector=DETECTOR,trackers=TRACKERS,policy=POLICY,weights=WEIGHTS,trackeval='1.1.0',primary_budget=20,primary_accuracy=['HOTA','IDF1'],secondary=['MOTA','DetA','AssA','count_MAE','count_RMSE'],limits=['Local MOT17-train center crops, not official full-length test leaderboard','No use of supplied public detections; frozen classroom detector, no training on MOT17 in this experiment','Original MOT JPEG decoded directly, no re-encoding; original frame cadence; native tracker frame-rate parameter fixed at 30 where available, as in V13.6A','One independent sequence unit per underlying video; seed means first','FP32 agreement not accuracy; no runtime speed claims','Count metrics reported both before and after distractor preprocessing; latter use GT-dependent filtering and are not deployment counts'])
DESIGN=json.loads(jb(DESIGN)); DESIGN_SHA=sha(jb(DESIGN))

def fixture_external(d):
    p=Path(CFG['fixture_path'])
    if not p.is_file():
        from google.colab import files
        print('Upload the EXACT PresenceIQ_V13_6A_Frozen_Development_Fixture.zip, not a raw or results ZIP.',flush=True);u=files.upload();hits=[Path(n) for n in u if Path(n).is_file() and digest(n)==FIXTURE_SHA];require(len(hits)==1,'Exact V13.6A development fixture required');atomic(p,hits[0].read_bytes())
    verify_zip(p,FIXTURE_SHA);return p

def obtain_dataset():
    p=Path(CFG['dataset_zip']);p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        require(CFG['download_if_missing'],'Place official MOT17.zip at '+str(p))
        part=p.with_name(p.name+'.part');print('[DOWNLOAD] Official MOT17 archive (large, persistent partial file)',flush=True)
        subprocess.check_call(['curl','--fail','--location','--retry','4','--retry-delay','3','--continue-at','-','--output',str(part),URL])
        require(zipfile.is_zipfile(part),'Download not a valid ZIP; obtain official archive manually.');os.replace(part,p)
    require(zipfile.is_zipfile(p),'Invalid MOT17 ZIP. Restore official archive.')
    return p

def locate(z,s,tail):
    hits=[n for n in z.namelist() if n.endswith('/train/'+s+'/'+tail) or n=='train/'+s+'/'+tail]
    require(len(hits)==1,'Expected unique training member '+s+'/'+tail);return hits[0]

def metadata(z,w):
    s=w['window'];name=locate(z,s,'seqinfo.ini');c=configparser.ConfigParser();c.read_string(z.read(name).decode('utf-8-sig'));q=c['Sequence'];n=int(q['seqLength']);require(n==w['length'],'Unexpected MOT17 sequence length '+s)
    require(q['imDir']=='img1' and q['imExt'].lower()=='.jpg','Unexpected MOT image layout');return dict(width=int(q['imWidth']),height=int(q['imHeight']),fps=int(q['frameRate']),length=n,prefix=name.rsplit('/',1)[0])

def gt_slice(data,w):
    rows=[];seen=set();n=w['length']
    for line in data.decode('utf-8-sig').splitlines():
        if not line.strip():continue
        a=[float(x) for x in line.split(',')];require(len(a)>=9 and all(math.isfinite(v) for v in a[:9]),'Invalid MOT GT row');f,tid,x,y,bw,bh,mark,cls,vis=a[:9];require(f.is_integer() and tid.is_integer() and mark.is_integer() and cls.is_integer() and 1<=f<=n and bw>0 and bh>0 and (int(f),int(tid)) not in seen,'Invalid/duplicate GT row');seen.add((int(f),int(tid)))
        if w['start']<=f<=w['end']:
            rows.append([int(f)-w['start']+1,int(tid),x,y,bw,bh,int(mark),int(cls),vis])
    require(rows and any(a[6]!=0 and a[7]==1 for a in rows),'No valid pedestrian GT');return ''.join(','.join(str(v) for v in r)+'\n' for r in rows).encode()

def raw_validate(o,w,sig):
    require(o['signature']==sig and o['window']==w and len(o['records'])<=100,'Raw provenance or length mismatch')
    for i,r in enumerate(o['records'],1):
        require(r['frame']==i and r['source_frame']==w['start']+i-1 and len(r['image_sha256'])==64 and len(r['decoded_sha256'])==64,'Image alignment failure')
        require(set(r['boxes'])==set(PRECISIONS),'Missing precision stream');require(set(r['degenerate_dropped'])==set(PRECISIONS),'Missing box audit')
        for a in r['boxes'].values():validate_boxes(a)
    return o

def collect_external(d,torch,cv2,env):
    require(torch.cuda.is_available(),'Select T4 GPU for COLLECT; CPU is for REPLAY');weights=Path(CFG['root'])/MODEL_REL;require(weights.is_file() and digest(weights)==MODEL_SHA,'Frozen V9 model missing or fingerprint mismatch: '+str(weights))
    torch.manual_seed(42);np.random.seed(42);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),tf32=False)
    dataset=obtain_dataset();print('[HASH] Checking full dataset archive',flush=True);ds_sha=digest(dataset);sig=dict(design_sha256=DESIGN_SHA,dataset_sha256=ds_sha,environment=env)
    cache=d/'raw_shards';cache.mkdir(exist_ok=True);lock=cache/'signature.json'
    if lock.exists():require(read(lock)==sig,'GPU environment or dataset changed; restore matching runtime, do not mix checkpoints')
    dump(lock,sig)
    from ultralytics import YOLO
    models={v:YOLO(str(weights)) for v in PRECISIONS};require(all(m.names[0].lower()=='person' for m in models.values()),'Unexpected model class')
    new=0;members={'design.json':jb(DESIGN),'signature.json':jb(sig)}
    with zipfile.ZipFile(dataset) as z:
        require(len(z.namelist())==len(set(z.namelist())),'Duplicate dataset members')
        for w in WINDOWS:
            s=w['window'];meta=metadata(z,w);p=cache/(s+'.json');o=raw_validate(load_record(p),w,sig) if p.exists() else dict(signature=sig,window=w,metadata=meta,records=[]);require(o['metadata']==meta,'Sequence metadata changed')
            for i in range(len(o['records'])+1,101):
                if CFG['max_new_frames'] is not None and new>=CFG['max_new_frames']:
                    save_record(p,o);print('[PAUSED] Rerun COLLECT; saved pairs:',new,flush=True);return
                f=w['start']+i-1;image=z.read(meta['prefix']+f'/img1/{f:06d}.jpg');im=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR);require(im is not None and im.shape==(meta['height'],meta['width'],3),'Image decode/shape mismatch')
                pair={};drop={}
                for v in PRECISIONS:
                    m=models[v];half=v=='GPU_FP16';r=m.predict(im,device=0,half=half,classes=[0],conf=.10,imgsz=640,iou=.70,max_det=300,verbose=False)[0];require(bool(m.predictor.model.fp16)==half,'Precision mismatch');a=r.boxes.data.detach().cpu().float().numpy();require(a.ndim==2 and a.shape[1]==6,'Unexpected proposal format');boxes=[dict(zip(RAW,map(float,row))) for row in a if row[2]>row[0] and row[3]>row[1]];validate_boxes(boxes);pair[v]=boxes;drop[v]=len(a)-len(boxes)
                o['records'].append(dict(frame=i,source_frame=f,image_sha256=sha(image),decoded_sha256=sha(im.tobytes()),boxes=pair,degenerate_dropped=drop));new+=1
                if i%CFG['checkpoint_every_frames']==0 or i==100:save_record(p,o);print('[RAW]',s,i,'/100',flush=True)
            require(len(o['records'])==100,'Incomplete sequence');members['raw/'+p.name]=p
            # Read annotations only after this sequence's detections are frozen.
            gb=z.read(meta['prefix']+'/gt/gt.txt');members['gt/'+s+'.txt']=gt_slice(gb,w);members['gt/'+s+'_source_sha.json']=jb(dict(source_sha256=sha(gb),original_member=meta['prefix']+'/gt/gt.txt'))
    final=d/'PresenceIQ_V13_7A_RAW_COMPLETE.zip';zip_payload(final,members,VERSION+'-raw','COMPLETE',sig);verify_zip(final);print('[RAW COMPLETE]',final,'700 pairs, 1400 inferences. Switch to CPU; stage=REPLAY.',flush=True)

def init_trackeval():
    if version('trackeval')!='1.1.0':
        require(CFG['install_dependencies'] and 'trackeval' not in sys.modules,'Restart runtime for pinned TrackEval');subprocess.check_call([sys.executable,'-m','pip','install','-q','--no-deps','trackeval==1.1.0'])
    import trackeval
    require(version('trackeval')=='1.1.0','TrackEval mismatch');return trackeval

def mot_score(gt_bytes,pred,te,temp):
    # Native MOTChallenge adapter, retaining all GT classes until its preprocessing.
    s='MOT17-clip-FRCNN';temp=Path(temp);g=temp/'gt'/s/'gt'/'gt.txt';t=temp/'trackers'/'method'/'data'/(s+'.txt');atomic(g,gt_bytes)
    # MOT uses one-based image coordinates, Ultralytics uses zero-based xyxy.
    lines=[]
    for f,fr in enumerate(pred,1):
        for q in fr:lines.append(f"{f},{q['track_id']},{q['x1']+1:.10f},{q['y1']+1:.10f},{q['x2']-q['x1']:.10f},{q['y2']-q['y1']:.10f},{q['confidence']:.10f},-1,-1,-1\n")
    atomic(t,''.join(lines).encode())
    ds=te.datasets.MotChallenge2DBox(dict(GT_FOLDER=str(temp/'gt'),TRACKERS_FOLDER=str(temp/'trackers'),TRACKERS_TO_EVAL=['method'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,SEQ_INFO={s:len(pred)},PRINT_CONFIG=False,DO_PREPROC=True))
    raw=ds.get_raw_seq_data('method',s);data=ds.get_preprocessed_seq_data(raw,'pedestrian');h=te.metrics.HOTA({'PRINT_CONFIG':False}).eval_sequence(data);c=te.metrics.CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}).eval_sequence(data);i=te.metrics.Identity({'THRESHOLD':.5,'PRINT_CONFIG':False}).eval_sequence(data)
    # Preprocessed count vs deployment-like count, both relative to valid pedestrian GT.
    gc=np.array([len(x) for x in data['gt_ids']]);pc=np.array([len(x) for x in data['tracker_ids']]);rc=np.array(list(map(len,pred)));diff=pc-gc;dr=rc-gc
    out=dict(HOTA=float(np.mean(h['HOTA'])),DetA=float(np.mean(h['DetA'])),AssA=float(np.mean(h['AssA'])),IDF1=float(i['IDF1']),MOTA=float(c['MOTA']),IDSW=int(c['IDSW']),FP=int(c['CLR_FP']),FN=int(c['CLR_FN']),TP=int(c['CLR_TP']),count_MAE=float(np.mean(abs(diff))),count_RMSE=float(np.sqrt(np.mean(diff**2))),count_bias=float(np.mean(diff)),raw_count_MAE=float(np.mean(abs(dr))),raw_count_RMSE=float(np.sqrt(np.mean(dr**2))),raw_count_bias=float(np.mean(dr)),GT_observations=int(gc.sum()),pred_observations=int(pc.sum()),distractor_removed=int((rc-pc).sum()));require(all(math.isfinite(v) for v in out.values()),'Invalid TrackEval metrics');return out

def metric_gate(te,temp):
    gt=b'1,1,1,1,10,10,1,1,1\n2,1,1,1,10,10,1,1,1\n3,1,1,1,10,10,1,1,1\n4,1,1,1,10,10,1,1,1\n';p=[[dict(track_id=4,x1=0,y1=0,x2=10,y2=10,confidence=.9,class_id=0)] for _ in range(4)];a=mot_score(gt,p,te,temp);require(all(abs(a[k]-1)<1e-8 for k in ['HOTA','DetA','AssA','IDF1','MOTA']) and a['count_MAE']==0,'Perfect TrackEval gate failure');p[2:]=[[dict(q,track_id=5) for q in f] for f in p[2:]];b=mot_score(gt,p,te,temp);require(b['IDF1']<1 and b['AssA']<1 and b['count_MAE']==0,'ID switch gate failure')
    # Distractor removal test: one valid pedestrian and one marked distractor.
    g=b'1,1,1,1,10,10,1,1,1\n1,2,31,1,10,10,1,8,1\n';q=[[dict(track_id=1,x1=0,y1=0,x2=10,y2=10,confidence=.9),dict(track_id=2,x1=30,y1=0,x2=40,y2=10,confidence=.9)]];a=mot_score(g,q,te,temp);require(a['distractor_removed']==1 and a['count_MAE']==0 and a['raw_count_MAE']==1,'Distractor preprocessing gate failure');print('[PASS] Perfect, ID-switch and distractor TrackEval smoke gates',flush=True)

def replay_external(d,torch,cv2,env):
    p=d/'PresenceIQ_V13_7A_RAW_COMPLETE.zip';require(p.is_file(),'Complete COLLECT first; missing '+str(p));m=verify_zip(p);require(m['schema']==VERSION+'-raw' and m['status']=='COMPLETE','Wrong raw archive');fix=fixture_external(d);te=init_trackeval();env['trackeval']=version('trackeval')
    # Ensure dependencies still match after installing TrackEval without upgrades.
    sig=dict(design_sha256=DESIGN_SHA,raw_sha256=digest(p),fixture_sha256=FIXTURE_SHA,environment=env);work=d/'replay'/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);dump(work/'protocol.json',sig)
    gates=run_gates(fix,work,sig);require(len(gates)==20,'Missing reconstruction gates');rows=[];members={};new=0;refs={}
    with tempfile.TemporaryDirectory() as td,zipfile.ZipFile(p) as z:
        require(json.loads(z.read('design.json'))==DESIGN,'Frozen design differs');cs=json.loads(z.read('signature.json'));require(m['signature']==cs and cs['design_sha256']==DESIGN_SHA,'Wrong raw signature');metric_gate(te,td)
        raw={}
        for w in WINDOWS:
            s=w['window'];r=json.loads(z.read('raw/'+s+'.json'));require(sha(jb(r['payload']))==r['sha256'],'Shard checksum mismatch');o=raw_validate(r['payload'],w,cs);require(len(o['records'])==100,'Missing pairs');raw[s]=o
        for j in PLAN:
            s,b,k,method=j['window'],j['baseline'],j['budget'],j['method'];o=raw[s];a=[r['boxes']['GPU_FP16'] for r in o['records']];b32=[r['boxes']['GPU_FP32'] for r in o['records']];key=(s,b);dest=work/(jobkey(j)+'.zip');gt=z.read('gt/'+s+'.txt')
            # Same native callback and frozen tracker config; dummy image dimensions follow original image.
            def factory(tr,window):
                ss=NativeSession(tr,window);ss.dummy=np.zeros((o['metadata']['height'],o['metadata']['width'],3),np.uint8);return ss
            if key not in refs:
                refj=dict(window=s,baseline=b,method='FP32',budget=100,seed=0);ref,trace,n=run(a,b32,refj,factory);repeat,trace2,n2=run(a,b32,refj,factory);require(all(g['passed'] for g in gate(ref,repeat)) and n==n2,'FP32 repeat failed');refs[key]=(ref,trace,n)
            if dest.exists():
                mm=verify_zip(dest);require(mm['signature']==dict(job=j,run=sig) and mm['status']=='COMPLETE','Cached receipt mismatch')
                with zipfile.ZipFile(dest) as zz:r=json.loads(zz.read('result.json'))
                require(all(r[x]==v for x,v in j.items()) and r['verified_frames']==k,'Cached job identity/quota mismatch')
            else:
                if CFG['max_new_jobs'] is not None and new>=CFG['max_new_jobs']:print('[PAUSED]',len(rows),'jobs saved. Rerun REPLAY.');return
                if method=='FP32':t,tr,n=refs[key]
                else:t,tr,n=run(a,b32,j,factory)
                if method=='FP16':
                    t2,tr2,n2=run(a,b32,j,factory);require(all(g['passed'] for g in gate(t,t2)) and n==n2,'FP16 repeat failed')
                num,fr,ma=score(refs[key][0],t);acc=mot_score(gt,t,te,td);r=dict(**j,**num,**acc,verified_frames=sum(v['verified'] for v in tr),native_untracked_rows=n,gt_sha256=sha(gt));require(r['verified_frames']==k,'Budget violation');payload={'result.json':jb(r),'tracks.csv':csvbytes(flat_tracks(t),['frame']+TRACK),'frames.csv':csvbytes(fr),'matches.csv':csvbytes(ma,['frame','reference_id','other_id','iou']),'selection_trace.csv':csvbytes(tr)};zip_payload(dest,payload,VERSION+'-job','COMPLETE',dict(job=j,run=sig));verify_zip(dest);new+=1
            rows.append(r);members[jobkey(j)+'.zip']=dest;print('[JOB]',len(rows),'/',len(PLAN),s,b,method,k,j['seed'],'HOTA',round(r['HOTA'],4),'IDF1',round(r['IDF1'],4),'MAE',round(r['count_MAE'],4),flush=True)
            if len(rows)%8==0 or len(rows)==len(PLAN):atomic(work/'progress.csv',csvbytes(rows))
    require(len(rows)==len(PLAN),'Incomplete plan');df=pd.DataFrame(rows);metrics=METRICS+['HOTA','DetA','AssA','IDF1','MOTA','IDSW','FP','FN','TP','count_MAE','count_RMSE','count_bias','raw_count_MAE','raw_count_RMSE','raw_count_bias','distractor_removed'];per=df.groupby(['window','baseline','method','budget'],as_index=False)[metrics].mean();agg=per.groupby(['baseline','method','budget'],as_index=False)[metrics].mean();agg['n_sequences']=7
    members.update({'design.json':jb(DESIGN),'protocol.json':jb(sig),'development_gates.csv':csvbytes(gates),'summary.csv':df.to_csv(index=False).encode(),'sequence_means.csv':per.to_csv(index=False).encode(),'macro_means.csv':agg.to_csv(index=False).encode(),'raw/paired_raw_archive.zip':p,'completion.json':jb(dict(status='COMPLETE',jobs=len(rows),sequences=7,ground_truth_used=True,official_leaderboard=False))});final=d/'PresenceIQ_V13_7A_COMPLETE.zip';zip_payload(final,members,VERSION,'COMPLETE',sig);verify_zip(final);print('[OUTPUT]',final,flush=True);print(agg[['baseline','method','budget','HOTA','IDF1','MOTA','count_MAE','raw_count_MAE']].to_string(index=False))
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(final))

def main():
    require(CFG['stage'] in ('COLLECT','REPLAY'),'Set stage=COLLECT or REPLAY');from google.colab import drive
    drive.mount('/content/drive');d=Path(CFG['drive_dir']);d.mkdir(parents=True,exist_ok=True);print('PRESENCEIQ',VERSION,CFG['stage'],'|',len(PLAN),'jobs | 7 external sequences |',DESIGN_SHA,flush=True)
    if not CFG['accept_dataset_terms']:
        print('Review https://motchallenge.net/data/MOT17/ and dataset usage terms. If permitted, set accept_dataset_terms=True and rerun. No download or inference performed.');return
    if CFG['stage']=='COLLECT' and (d/'PresenceIQ_V13_7A_RAW_COMPLETE.zip').is_file():
        verify_zip(d/'PresenceIQ_V13_7A_RAW_COMPLETE.zip');print('Raw archive already exists. Change stage to REPLAY and use CPU; no duplicate inference.');return
    if CFG['stage']=='COLLECT':
        import torch
        if not torch.cuda.is_available():print('Select T4 GPU for COLLECT. No new inference started.');return
    torch,cv2,env=init_env();warnings.filterwarnings('ignore',message='.*half.*deprecated.*')
    if CFG['stage']=='COLLECT':collect_external(d,torch,cv2,env)
    else:replay_external(d,torch,cv2,env)
if __name__=='__main__':main()
