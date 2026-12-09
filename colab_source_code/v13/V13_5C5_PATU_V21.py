# PresenceIQ V13.5C5 — lifecycle-aware adaptive verification, development only.
# Single cell CPU replay; no new inference or ground truth scoring.
from pathlib import Path
import os, sys, io, json, hashlib, zipfile, time, math, inspect, subprocess, importlib.metadata as md
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
CFG=dict(input_dir='/content',work_dir='/content/presenceiq_v135c5',output_dir='/content',persist_checkpoint_to_drive=True,drive_checkpoint='/content/drive/MyDrive/PresenceIQ/checkpoints/V13_5C5_checkpoint.zip',resume_zip='',max_new_jobs=None,checkpoint_every=8,auto_download=True,install_dependencies=True)
VERSION='V13.5C5-lifecycle-flex-v1'
INPUTS={'C4':('PresenceIQ_V13_5C4_COMPLETE.zip','8a81aeeb5df7f307264e40998f9299472b04bc5d5b9e9bc344d2d9cab77e2db0'),'C1':('PresenceIQ_V13_5C1_COMPLETE.zip','cc7567dd7fa061025a8074996a6b42b1752c18809754ba3a41ac454e25b1e2f0'),'D2':('PresenceIQ_V13_3D2_R2_COMPLETE.zip','f2c630f8e4a2320139ff0ec7fec7407ead60557ceab5e3a69db4460d1f66eeb3')}
XY=['x1','y1','x2','y2'];RAW=XY+['confidence','class_id'];TRACK=RAW+['track_id']
WINDOWS=('001_W01','001_W02');BASELINES=('B0','B1');BUDGETS=(10,20,30);SEEDS=(42,43,44)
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
def find_input(name,h):
    p=Path(CFG['input_dir'])/name
    if p.is_file():require(digest(p)==h,'Wrong archive '+name);return p
    for q in p.parent.glob('*.zip'):
        if digest(q)==h:return q
    from google.colab import files
    print('Upload '+name,flush=True)
    for n in files.upload():
        q=Path(n)
        if q.is_file() and digest(q)==h:return q
    raise RuntimeError('Exact required input not found: '+name)
def load_inputs(paths):
    manifests={k:verify_zip(paths[k],v[1]) for k,v in INPUTS.items()};require(all(m['status']=='COMPLETE' for m in manifests.values()),'Incomplete input')
    raw={};expected={};old_schedules={}
    with zipfile.ZipFile(paths['C4']) as z:
        p=json.loads(z.read('protocol.json'));require(p==manifests['C4']['signature'] and p['tracker_configs']==TRACKERS and p['inputs']['C1']==INPUTS['C1'][1] and p['inputs']['D2']==INPUTS['D2'][1],'C4 protocol mismatch');require(json.loads(z.read('completion.json'))['completed_jobs']==136,'C4 incomplete');old=pd.read_csv(io.BytesIO(z.read('summary.csv')));require(len(old)==136 and not old.duplicated(['window','baseline','method','budget','seed']).any(),'C4 summary mismatch')
        for w in WINDOWS:
            for b in BASELINES:
                for method,k in [('FP16',0),('FP32',100)]+[('PATU_V2',k) for k in BUDGETS]:
                    d=f'jobs/{w}/{b}/{method}_{k:03d}_0/';t=pd.read_csv(io.BytesIO(z.read(d+'tracks.csv')),float_precision='round_trip');require(list(t.columns)==['frame']+TRACK and not t.duplicated(['frame','track_id']).any() and t.frame.between(1,100).all(),'Bad archived tracks');expected[w,b,method,k]=[t.loc[t.frame==i,TRACK].to_dict('records') for i in range(1,101)];trace=pd.read_csv(io.BytesIO(z.read(d+'selection_trace.csv')));old_schedules[w,b,method,k]=trace.loc[trace.verified,'frame'].tolist();require(len(old_schedules[w,b,method,k])==k,'Old quota mismatch')
    for w,key in [('001_W01','D2'),('001_W02','C1')]:
        raw[w]={};images={}
        with zipfile.ZipFile(paths[key]) as z:
            for v in ['GPU_FP16','GPU_FP32']:
                rows=[];hh=[]
                for i in range(1,101):
                    r=json.loads(z.read(f'raw/{v}/{i:03d}.json'));require(r['frame']==i and r['variant']==v,'Bad raw record');hh.append(r['image_hash']);a=r['boxes'];require(all(set(q)==set(RAW) and all(math.isfinite(q[k]) for k in RAW) and 0<=q['confidence']<=1 and q['class_id']==0 and q['x2']>q['x1'] and q['y2']>q['y1'] for q in a),'Invalid raw proposal');rows.append(a)
                raw[w][v]=rows;images[v]=hh
        require(images['GPU_FP16']==images['GPU_FP32'] and len(set(images['GPU_FP16']))==100,'Pair alignment failed')
    return raw,expected,old_schedules,old,{k:len(v['file_hashes']) for k,v in manifests.items()}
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
def run(primary,donor,j,session_factory=NativeSession):
    tr=TRACKERS[j['baseline']];ss=session_factory(tr,j['window']);sel=Selector(j['method'],j['budget'],j['seed']);prev=None;tracks=[];trace=[]
    for f,a in enumerate(primary,1):
        r=features(a,prev,ss.prev,ss.state(),tr);take,d=sel.decide(f,r);chosen=donor[f-1] if take else a;tracks.append(ss.step(chosen));trace.append(dict(frame=f,**r,**d,chosen_precision='FP32' if take else 'FP16'));prev=a
    require(sel.count<=j['budget'] and (j['method']=='ABSTAIN' or sel.count==j['budget']),'Wrong verification quota');return tracks,trace,ss.no_id_rows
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
def plan():
    jobs=[dict(window=w,baseline=b,method=m,budget=k,seed=0) for w in WINDOWS for b in BASELINES for m,k in [('FP16',0),('FP32',100)]+[('PATU_V2',k) for k in BUDGETS]]
    for w in WINDOWS:
        for b in BASELINES:
            for k in BUDGETS:
                jobs.extend(dict(window=w,baseline=b,method=m,budget=k,seed=s) for m,s in [(x,0) for x in ['INIT_BLOCK','FLEX_V2','FLEX_INIT_V2','V21','NO_C','NO_G','NO_M','G_ONLY','M_ONLY','INIT_PERIODIC','ABSTAIN']]+[('INIT_RANDOM',s) for s in SEEDS])
    return jobs
def jobkey(j):return f"jobs/{j['window']}/{j['baseline']}/{j['method']}_{j['budget']:03d}_{j['seed']}"
def pack(work,p,sig,status):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');fs=sorted(x for x in work.rglob('*') if x.is_file() and not x.name.endswith('.tmp'));h={str(f.relative_to(work)):digest(f) for f in fs}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in fs:z.write(f,str(f.relative_to(work)))
        z.writestr('manifest.json',jb(dict(schema=VERSION,status=status,signature=sig,file_hashes=h)))
    os.replace(tmp,p)
def restore(p,work,sig):
    m=verify_zip(p);require(m['schema']==VERSION and m['signature']==sig,'Checkpoint protocol/environment mismatch')
    with zipfile.ZipFile(p) as z:
        for n,h in m['file_hashes'].items():
            require(not Path(n).is_absolute() and '..' not in Path(n).parts,'Unsafe archive');q=work/n
            if q.is_file() and n.startswith('jobs/') and q.name=='result.json':require(digest(q)==h,'Conflicting cached job')
            if not q.exists():atomic(q,z.read(n))
def comparisons(results,old):
    d=pd.DataFrame(results);rows=[]
    for (w,b,k),g in d[d.budget.isin(BUDGETS)].groupby(['window','baseline','budget']):
        oldg=old[(old.window==w)&(old.baseline==b)&(old.budget==k)]
        for method,h in g.groupby('method'):
            r=dict(window=w,baseline=b,budget=int(k),method=method,repetitions=len(h),verified_frames_mean=float(h.verified_frames.mean()),budget_type='maximum' if method=='ABSTAIN' else 'exact')
            for m in METRICS:
                r[m+'_mean']=float(h[m].mean());r[m+'_min']=float(h[m].min());r[m+'_max']=float(h[m].max())
                if method!='ABSTAIN':
                    for ctrl in ['PATU_V2','CONFIDENCE','PERIODIC','RANDOM']:
                        r[m+'_minus_C4_'+ctrl]=float(h[m].mean()-oldg.loc[oldg.method==ctrl,m].mean())
            rows.append(r)
    return rows

def main():
    print('PRESENCEIQ V13.5C5 | PATU V2.1 | LIFECYCLE + FLEXIBLE QUOTA | CPU | DEVELOPMENT ONLY',flush=True)
    require(CFG['checkpoint_every']>0,'Invalid checkpoint interval')
    if CFG['persist_checkpoint_to_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    paths={k:find_input(*v) for k,v in INPUTS.items()};raw,expected,schedules,old,counts=load_inputs(paths);print('[PASS] prior input hashes',counts,flush=True)
    for k,v in [('ultralytics','8.4.212'),('lap','0.5.14')]:
        if version(k)!=v:
            require(CFG['install_dependencies'] and k not in sys.modules,'Restart runtime or install pinned '+k);subprocess.check_call([sys.executable,'-m','pip','install','-q',k+'=='+v])
        require(version(k)==v,'Dependency mismatch '+k)
    import torch,cv2
    torch.set_num_threads(1)
    jobs=plan();gate_methods={'FP16','FP32','PATU_V2'};ngates=sum(j['method'] in gate_methods for j in jobs)
    env={k:version(k) for k in ['ultralytics','lap','numpy','scipy','pandas','torch','opencv-python']};env.update(python=sys.version.split()[0],cv2=cv2.__version__,torch_threads=torch.get_num_threads())
    sig=dict(version=VERSION,inputs={k:v[1] for k,v in INPUTS.items()},environment=env,tracker_configs=TRACKERS,policy=POLICY,weights=WEIGHTS,plan=jobs,pair_iou=.5,coordinate_tolerance=.001,confidence_tolerance=.000001)
    # Canonical JSON roundtrip ensures tuples and lists compare consistently on restore.
    sig=json.loads(jb(sig));work=Path(CFG['work_dir'])/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);out=Path(CFG['output_dir']);out.mkdir(parents=True,exist_ok=True);ck=out/'PresenceIQ_V13_5C5_checkpoint.zip';driveck=Path(CFG['drive_checkpoint'])
    resume=CFG['resume_zip']
    if resume=='upload':
        from google.colab import files
        u=files.upload();require(len(u)==1,'Upload one checkpoint');resume=next(iter(u))
    if resume or (CFG['persist_checkpoint_to_drive'] and driveck.is_file()):
        p=Path(resume) if resume else driveck;restore(p,work,sig);print('[RESTORED]',p,flush=True)
    dump(work/'protocol.json',sig);dump(work/'experiment_plan.json',jobs)
    dump(work/'limitations.json',dict(scope='Two windows of one development video; same reused proposals; no independent validation or ground truth.',selection='Current FP16, previous primary proposals and prior committed tracker state only. Donor accessed after decision. Known 100-frame horizon.',policy='Heuristic lifecycle proxies and weights; not calibrated probabilities. No rollback, no actual association-cost look-ahead, no claim of state protection.',scheduler='Flexible quota permits burst allocation; exact K for primary comparisons; ABSTAIN is a maximum-budget diagnostic, not equal-budget superiority comparison.',controls='C4 archived controls retained with exact replay gates for FP16, FP32 and PATU V2. Initialization-aware random (three seeds) and periodic controls are new fixed schedules; they need not follow the flexible envelope.',metrics='FP32 is numerical comparator, not truth. Global ID agreement is a custom metric, not official IDF1. Report count and identity endpoints jointly.',compute='No new inference or GPU timing; no speedup claim.',next='Freeze development conclusions, then independent video-group validation; do not choose policy based on held-out results.'))
    csv(work/'c4_controls.csv',old[['window','baseline','method','budget','seed','verified_frames']+METRICS].to_dict('records'))
    results=[];gates=[];new=0
    def save(status,download=False):
        if results:
            csv(work/'summary.csv',[{k:v for k,v in r.items() if k!='artifact_hashes'} for r in results]);c=comparisons(results,old)
            if c:csv(work/'comparisons.csv',c)
        if gates:csv(work/'replay_gates.csv',gates)
        dump(work/'completion.json',dict(status=status,completed_jobs=len(results),planned_jobs=len(jobs),passed_gates=sum(g['passed'] for g in gates),planned_gates=ngates,ground_truth_used=False))
        pack(work,ck,sig,status)
        if CFG['persist_checkpoint_to_drive']:atomic(driveck,ck.read_bytes())
        print('[CHECKPOINT]',ck,flush=True)
        if download and CFG['auto_download']:
            from google.colab import files
            files.download(str(ck))
    try:
        for j in jobs:
            w,b,m,k=j['window'],j['baseline'],j['method'],j['budget'];isgate=m in gate_methods;dest=work/jobkey(j);rp=dest/'result.json';jh=sha(jb(dict(job=j,signature=sig)));cached=rp.is_file()
            if cached:
                r=read(rp);wanted={'tracks.csv','frames.csv','matches.csv','selection_trace.csv'}|({'gate.csv'} if isgate else set());require(r['job_hash']==jh and set(r['artifact_hashes'])==wanted and all((dest/n).is_file() and digest(dest/n)==h for n,h in r['artifact_hashes'].items()),'Invalid cached job '+str(dest))
            else:
                if CFG['max_new_jobs'] is not None and new>=CFG['max_new_jobs']:save('PARTIAL',True);return
                if not isgate:require(len(gates)==ngates and all(g['passed'] for g in gates),'Reconstruction gates must pass before new jobs')
                dest.mkdir(parents=True,exist_ok=True);t0=time.perf_counter();tracks,trace,no=run(raw[w]['GPU_FP16'],raw[w]['GPU_FP32'],j);elapsed=time.perf_counter()-t0;selected=[r['frame'] for r in trace if r['verified']]
                met,frames,matches=score(expected[w,b,'FP32',100],tracks);passed=None
                if isgate:
                    g=gate(expected[w,b,m,k],tracks);csv(dest/'gate.csv',g);passed=all(r['passed'] for r in g) and selected==schedules[w,b,m,k] and no==0
                    if not passed:
                        gates.append(dict(**j,passed=False,schedule_match=selected==schedules[w,b,m,k]));csv(dest/'selection_trace.csv',trace);csv(dest/'tracks.csv',[dict(frame=f,**q) for f,t in enumerate(tracks,1) for q in t],['frame']+TRACK);save('BLOCKED_REPLAY_GATE',True);raise RuntimeError('Replay gate failed: '+jobkey(j))
                csv(dest/'tracks.csv',[dict(frame=f,**q) for f,t in enumerate(tracks,1) for q in t],['frame']+TRACK);csv(dest/'frames.csv',frames);csv(dest/'matches.csv',matches,['frame','reference_id','other_id','iou']);csv(dest/'selection_trace.csv',trace)
                r=dict(**j,**met,job_hash=jh,verified_frames=len(selected),verification_frame_list=';'.join(map(str,selected)),native_untracked_rows=no,replay_seconds=elapsed,gate_passed=passed,artifact_hashes={n:digest(dest/n) for n in ['tracks.csv','frames.csv','matches.csv','selection_trace.csv']+(['gate.csv'] if isgate else [])});dump(rp,r);new+=1
            if isgate:require(r['gate_passed'] is True,'Cached gate failed');gates.append(dict(**j,passed=True,schedule_match=True))
            results.append(r);print(f"[{'CACHE' if cached else 'NEW'}] {len(results)}/{len(jobs)} {w} {b} {m} k={k} seed={j['seed']} count={r['mean_absolute_count_disagreement']:.4f} unmatched={r['total_unmatched']} IDdiff={r['id_partition_disagreements']} verified={r['verified_frames']}",flush=True)
            if not cached and (isgate or new%CFG['checkpoint_every']==0):save('PARTIAL')
        require(len(results)==len(jobs) and len(gates)==ngates,'Incomplete run');save('COMPLETE');final=out/'PresenceIQ_V13_5C5_COMPLETE.zip';pack(work,final,sig,'COMPLETE');print('[OUTPUT]',final,flush=True)
        if CFG['auto_download']:
            from google.colab import files
            files.download(str(final))
    except BaseException:
        save('BLOCKED_REPLAY_GATE' if any(not g['passed'] for g in gates) else 'PARTIAL_ERROR');raise
if __name__=='__main__':main()
