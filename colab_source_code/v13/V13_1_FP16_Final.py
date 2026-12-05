# PresenceIQ V13.1 | Final GPU FP16 only | Single cell | No new Drive outputs
# EDIT SETTINGS ONLY
ROOT = '/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS'
MAX_NEW_VARIANTS = 0  # complete remaining work; verified CPU and GPU FP32 are mandatory
RESUME_ZIP = ''       # optional /content/PresenceIQ_V13_1_checkpoint.zip from previous download
PROMPT_RESUME_UPLOAD = False  # True after runtime reset to upload previous checkpoint from PC
VIDEO_OVERRIDE = ''  # optional /content/001.avi uploaded using Colab Files panel
DRIVE_READ_ATTEMPTS = 3  # bounded retries after transient Drive disconnection
MODEL_OVERRIDE = ''
AUTO_DOWNLOAD = True
# --------------------------------------------------
import os, sys, json, hashlib, shutil, zipfile, tempfile, time, math, pickle, gzip, gc, subprocess, logging, platform, errno
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from IPython.display import display
from google.colab import drive, files

def say(*a): print(*a, flush=True)
def must(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def atom(p,writer):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.partial'); writer(t); os.replace(t,p)
def js(p,d): atom(p,lambda t:t.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8'))
def csvgz(p,d): atom(p,lambda t:d.to_csv(t,index=False,compression={'method':'gzip','mtime':0}))
def pkgz(p,d):
    def w(t):
        with gzip.open(t,'wb') as f: pickle.dump(d,f,protocol=pickle.HIGHEST_PROTOCOL)
    atom(p,w)
def table(title,d): say('\n'+'='*72+'\n'+title+'\n'+'='*72); display(d)

# Check GPU before accessing any large input.
import torch
must(torch.cuda.is_available(), 'GPU not detected. Select T4 GPU and reconnect before running this cell.')
say('GPU available:', torch.cuda.get_device_name(0))
root=Path(ROOT); original=root/'training_runs/v11_3_full_video_tracking/run_b0551157b9f1'
cpu=root/'training_runs/presenceiq_v13_validation/original_1aef041626d4837c/fresh/ea50ad3c19adab3a'
work=Path('/content/presenceiq_v13_1_lowstorage'); work.mkdir(exist_ok=True)
output=work/'results'; output.mkdir(exist_ok=True)
bundle=Path('/content/PresenceIQ_V13_1_FINAL_checkpoint.zip')
# All references below are from the previously uploaded actual archives.
reference_hashes={
'historical_frames':'2ec52bd5d7d1c56b4ba6f08656269d02d65131af62de99d22ca505c03d13789f',
'historical_detections':'e2260a247d6cf38f736e940df67762661eb6081758a057efcaec175dce968906',
'previous_cpu_frames':'0b540cd53c7255d1238a32a3b0f4b8d16a64f1555d66f1d3c2f827acb5a23b63',
'previous_cpu_detections':'37ac4d521fc62406b17a3cd66e34de6041dec05bb01f3d8642d87a02e9fd8fb0'}
model_hash='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
tracker_hash='7e3846df97fde8e818b98e1b8078592b6e029921d22135b61c1a423ef050b286'
video_hash='eee43e11a6edd6c37223bcbc56d518f7826599a760466df534062d07648599d5'
CS,CE,PS,PE,STRIDE,FPS=29250,31500,29127,31623,3,25.0
expected=np.arange(PS,PE,STRIDE); expected_core=np.arange(CS,CE,STRIDE)
FC=['chunk_index','source_frame','timestamp_sec','is_core','detections','tracked_detections','untracked_detections']
DC=['chunk_index','chunk_track_id','local_track_id','source_frame','timestamp_sec','is_core','class_id','class_name','confidence','x1','y1','x2','y2']
VARIANTS={'CPU_FP32':('cpu',False),'GPU_FP32':('0',False),'GPU_FP16':('0',True)}
config={'imgsz':640,'conf':0.1,'iou':0.7,'classes':[0],'max_det':300}
protocol={'version':'V13.1-lowstorage-1','chunk':13,'core':[CS,CE],'process':[PS,PE],'stride':STRIDE,'fps':FPS,'config':config,'references':reference_hashes,'model_sha256':model_hash,'tracker_sha256':tracker_hash,'video_sha256':video_hash,'ultralytics':'8.4.212'}
protocol_id=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()

def validate(f,d):
    f=f.sort_values('source_frame').reset_index(drop=True)
    must(np.array_equal(f.source_frame.to_numpy(),expected),'Missing/duplicate sampled frames')
    must(np.array_equal(f.loc[f.is_core==1,'source_frame'].to_numpy(),expected_core),'Incorrect core frame boundaries')
    must(np.array_equal(f.is_core.to_numpy(),((f.source_frame>=CS)&(f.source_frame<CE)).astype(int)),'Incorrect core flags')
    must(np.allclose(f.timestamp_sec,f.source_frame/FPS,atol=1e-6,rtol=0),'Incorrect timestamps')
    must(d.source_frame.isin(f.source_frame).all() and d.class_id.eq(0).all() and d.confidence.between(0,1).all(),'Invalid detection records')
    must(np.isfinite(d[['x1','y1','x2','y2']]).all().all() and (d.x2>d.x1).all() and (d.y2>d.y1).all(),'Invalid bounding boxes')
    must(d.is_core.eq(((d.source_frame>=CS)&(d.source_frame<CE)).astype(int)).all(),'Incorrect detection core flag')
    must((f.source_frame.map(d.groupby('source_frame').size()).fillna(0)==f.detections).all(),'Detection totals inconsistent')
    must((f.source_frame.map(d.groupby('source_frame').local_track_id.count()).fillna(0)==f.tracked_detections).all(),'Tracked totals inconsistent')
    return f[f.is_core==1].copy(),d[d.is_core==1].copy()
# Verified local inputs eliminate repeated reads from a flaky Drive mount.
inputs=work/'inputs'; inputs.mkdir(exist_ok=True)
drive_ready=False
must(isinstance(DRIVE_READ_ATTEMPTS,int) and 1<=DRIVE_READ_ATTEMPTS<=5,'DRIVE_READ_ATTEMPTS must be 1..5')
TRANSIENT_ERRNOS={errno.EIO,errno.ENOTCONN,errno.ETIMEDOUT,errno.ECONNRESET,errno.ECONNABORTED,errno.EHOSTUNREACH,errno.ENETUNREACH,errno.ESTALE}
def read_source(path, action):
    global drive_ready
    path=Path(path)
    on_drive=path.is_relative_to(Path('/content/drive'))
    for attempt in range(1,DRIVE_READ_ATTEMPTS+1):
        try:
            if on_drive and not drive_ready:
                drive.mount('/content/drive',force_remount=attempt>1)
                drive_ready=True
            return action(path)
        except OSError as e:
            if not on_drive or e.errno not in TRANSIENT_ERRNOS: raise
            drive_ready=False
            say(f'[Drive read interrupted {attempt}/{DRIVE_READ_ATTEMPTS}] {path.name}: {e}')
            if attempt==DRIVE_READ_ATTEMPTS:
                raise RuntimeError('Drive disconnected repeatedly. Keep completed checkpoints. For video extraction, upload original 001.avi directly to Colab /content/001.avi, then rerun. For small inputs, restore a working Drive connection.') from e
            say('Reconnecting Drive and retrying this input only…')
            time.sleep(2*attempt)

def verified_copy(src,dest,digest):
    dest=Path(dest)
    if dest.is_file() and sha(dest)==digest:
        say('[LOCAL CACHE VERIFIED]',dest.name); return dest
    def copy(p):
        def write(t):
            try:
                shutil.copyfile(p,t)
                must(sha(t)==digest,f'SHA-256 mismatch: {p.name}')
            except BaseException:
                t.unlink(missing_ok=True); raise
        atom(dest,write)
    read_source(src,copy)
    say('[LOCAL INPUT VERIFIED]',dest.name)
    return dest

refs={}
for label,base in [('historical',original),('previous_cpu',cpu)]:
    paths=[base/'chunks/chunk_0013_frames.csv',base/'chunks/chunk_0013_detections.csv']
    local=[verified_copy(p,inputs/(label+'_'+k+'.csv'),reference_hashes[label+'_'+k]) for p,k in zip(paths,['frames','detections'])]
    refs[label]=validate(pd.read_csv(local[0]),pd.read_csv(local[1]))
say('Verified historical and completed CPU Chunk 14 evidence.')
model_src=Path(MODEL_OVERRIDE) if MODEL_OVERRIDE else root/'training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt'
model=verified_copy(model_src,inputs/'best.pt',model_hash)
tracker=verified_copy(original/'tracker_config_used.yaml',inputs/'tracker_config_used.yaml',tracker_hash)
# Keep only one byte-identical original video on temporary Colab storage.
video=Path(VIDEO_OVERRIDE) if VIDEO_OVERRIDE else Path('/content/presenceiq_v13_video001.avi')
manual=Path('/content/001.avi')
if VIDEO_OVERRIDE:
    must(video.is_file(),f'Uploaded video not found: {video}')
    if video.is_relative_to(Path('/content/drive')):
        video=verified_copy(video,Path('/content/presenceiq_v13_video001.avi'),video_hash)
    else:
        must(sha(video)==video_hash,'Supplied video hash differs from completed V13 run')
elif video.is_file() and sha(video)==video_hash:
    say('[LOCAL VIDEO CACHE VERIFIED]',video)
elif manual.is_file():
    must(sha(manual)==video_hash,'Uploaded 001.avi differs from original SHA-256. Use the unchanged original video, not a converted clip.')
    video=manual
    say('[UPLOADED ORIGINAL VIDEO VERIFIED]',video)
else:
    raw=root/'downloads/part1/part1.zip'
    def extract_from_archive(p):
        with zipfile.ZipFile(p) as z:
            m=[i for i in z.infolist() if i.filename.replace(chr(92),'/').endswith('/Data/Videos/001.avi')]
            must(len(m)==1,'Original video not uniquely found')
            member=m[0]
            must(shutil.disk_usage('/content').free>member.file_size+256*1024**2,'Insufficient Colab temporary disk space')
            def extract(t):
                done=0; next_log=0; h=hashlib.sha256()
                try:
                    with z.open(member) as a,t.open('wb') as b:
                        while True:
                            block=a.read(8*1024**2)
                            if not block: break
                            b.write(block); h.update(block); done+=len(block)
                            if done>=next_log or done==member.file_size:
                                say(f'  Extracted {done/1024**2:.0f}/{member.file_size/1024**2:.0f} MiB ({100*done/member.file_size:.1f}%)')
                                next_log=done+64*1024**2
                    must(done==member.file_size and h.hexdigest()==video_hash,'Extracted video SHA-256 mismatch')
                except BaseException:
                    t.unlink(missing_ok=True); raise
            atom(video,extract)
    say('[VIDEO] Extracting only original 001.avi to Colab temporary disk…')
    read_source(raw,extract_from_archive)
    must(sha(video)==video_hash,'Video hash mismatch')
say('Model, tracker, video SHA-256 verified. New Drive research-output writes: 0.')
# Install same version as the prior experiments; avoid switching runtime mid-comparison.
import importlib.metadata as md
try: installed=md.version('ultralytics')
except md.PackageNotFoundError: installed=None
if installed!='8.4.212': subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.4.212'])
try: import lap
except ImportError: subprocess.check_call([sys.executable,'-m','pip','install','-q','lap>=0.5.12,<0.6'])
import torch, cv2, ultralytics, lap, scipy
from ultralytics import YOLO
from ultralytics.utils import LOGGER
must(ultralytics.__version__=='8.4.212','Restart runtime: wrong Ultralytics already imported')
class QuietHalf(logging.Filter):
    def filter(self,r): return not ("'half' is deprecated" in r.getMessage().lower() and 'quantize' in r.getMessage().lower())
for q in list(LOGGER.filters):
    if type(q).__name__=='QuietHalf': LOGGER.removeFilter(q)
LOGGER.addFilter(QuietHalf())
# Require a single GPU-enabled runtime for all controlled variants, including CPU.
must(torch.cuda.is_available(),'GPU not detected. In Colab select T4 GPU, reconnect, then rerun. No CPU fallback.')
env={'python':platform.python_version(),'torch':str(torch.__version__),'opencv':cv2.__version__,'ultralytics':ultralytics.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'lap':md.version('lap'),'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0),'cpu':platform.processor() or next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),'tf32_matmul':bool(torch.backends.cuda.matmul.allow_tf32),'tf32_cudnn':bool(torch.backends.cudnn.allow_tf32)}
run_id=hashlib.sha256(json.dumps({'protocol':protocol_id,'env':env},sort_keys=True).encode()).hexdigest()[:16]
run=output/run_id; run.mkdir(exist_ok=True); js(run/'protocol.json',{'protocol_id':protocol_id,'protocol':protocol,'environment':env})
say('GPU verified:',env['gpu'],'| matched environment:',run_id)
# Restore only expected CSV.GZ and JSON files, no pickle loading or arbitrary extraction.
# Never repeat CPU or GPU FP32 in this final-stage notebook.
required_variants = ('CPU_FP32', 'GPU_FP32')
need_restore = any(not (run/v/'done.json').is_file() for v in required_variants)
if PROMPT_RESUME_UPLOAD or (need_restore and not RESUME_ZIP):
    say('Upload PresenceIQ_V13_1_checkpoint (5).zip from your PC (contains CPU_FP32 and GPU_FP32).')
    uploaded=files.upload(); must(len(uploaded)==1,'Select exactly one downloaded checkpoint ZIP')
    # Use uploaded bytes, not an assumed filename or working directory.
    restore_path=work/'restore_checkpoint.zip'
    atom(restore_path,lambda t:t.write_bytes(next(iter(uploaded.values()))))
    RESUME_ZIP=str(restore_path)
    del uploaded
if RESUME_ZIP:
    with zipfile.ZipFile(RESUME_ZIP) as z:
        must(len(z.infolist())<100 and sum(i.file_size for i in z.infolist())<100*1024**2,'Checkpoint exceeds expected size')
        names_all=set(z.namelist())
        if not all(f'{run_id}/{v}/{n}' in names_all for v in required_variants for n in ('frames.csv.gz','detections.csv.gz','done.json')):
            saved_ids=sorted({n.split('/')[0] for n in names_all if n.endswith('/protocol.json')})
            raise RuntimeError(f'Checkpoint does not contain both FP32 variants for current environment {run_id}. Saved environments: {saved_ids}. Use the compatible checkpoint/runtime. No experiment restarted.')
        for variant in VARIANTS:
            prefix=f'{run_id}/{variant}/'; names=['frames.csv.gz','detections.csv.gz','done.json']
            if not all(prefix+n in z.namelist() for n in names): continue
            marker=json.loads(z.read(prefix+'done.json')); must(marker['protocol_id']==protocol_id and marker['run_id']==run_id and marker['variant']==variant,'Incompatible checkpoint')
            payloads={n:z.read(prefix+n) for n in names[:2]}; must(all(hashlib.sha256(b).hexdigest()==marker['sha256'][n] for n,b in payloads.items()),'Checkpoint hash mismatch')
            vdir=run/variant; vdir.mkdir(exist_ok=True)
            for n,b in payloads.items(): atom(vdir/n,lambda t,b=b:t.write_bytes(b))
            js(vdir/'done.json',marker)
    say('Checkpoint restore checked for exact current environment. Other environments are not mixed.')
    say('[RESTORE COMPLETE] Required FP32 checkpoint files loaded.')

def load_variant(variant):
    vdir=run/variant; marker=vdir/'done.json'; names=['frames.csv.gz','detections.csv.gz']
    if not marker.is_file(): return None
    m=json.loads(marker.read_text()); must(m['run_id']==run_id and m['protocol_id']==protocol_id and m['variant']==variant,'Invalid saved variant provenance')
    must(all((vdir/n).is_file() and sha(vdir/n)==m['sha256'][n] for n in names),'Invalid saved variant hashes')
    return validate(*(pd.read_csv(vdir/n) for n in names))

def export_bundle():
    def write(t):
        with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and not p.name.endswith('.partial'): z.write(p,str(p.relative_to(output)))
    atom(bundle,write); say(f'Checkpoint ZIP: {bundle} | {bundle.stat().st_size/1024**2:.2f} MiB')

# Spatial matching is prediction-to-prediction, NOT ground truth. Maximize valid pair count then IoU.
def iou_pairs(a,b,threshold=.5):
    a=np.asarray(a,dtype=float).reshape(-1,4); b=np.asarray(b,dtype=float).reshape(-1,4)
    if not len(a) or not len(b): return 0,0.
    lo=np.maximum(a[:,None,:2],b[None,:,:2]); hi=np.minimum(a[:,None,2:],b[None,:,2:]); inter=np.maximum(hi-lo,0).prod(axis=2)
    union=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)[None,:]-inter
    iou=inter/np.maximum(union,1e-12); valid=iou>=threshold
    r,c=linear_sum_assignment(-(valid*(min(len(a),len(b))+1+iou))); keep=valid[r,c]
    return int(keep.sum()),float(iou[r[keep],c[keep]].sum())
def compare(label,a,b):
    af,ad=a; bf,bd=b; cols=['x1','y1','x2','y2']; ag={k:v[cols].to_numpy() for k,v in ad.groupby('source_frame')}; bg={k:v[cols].to_numpy() for k,v in bd.groupby('source_frame')}
    rows=[]
    for sf,x,y in zip(af.source_frame,af.detections,bf.detections):
        m,s=iou_pairs(ag.get(sf,[]),bg.get(sf,[])); rows.append([sf,sf/FPS,x,y,y-x,m,x-m,y-m,s])
    p=pd.DataFrame(rows,columns=['source_frame','timestamp_sec','reference_count','candidate_count','difference','matched_boxes_iou50','reference_only_boxes','candidate_only_boxes','matched_iou_sum'])
    csvgz(run/f'paired_{label}.csv.gz',p)
    return {'comparison':label,'frames':len(p),'reference_detections':int(p.reference_count.sum()),'candidate_detections':int(p.candidate_count.sum()),'bias':float(p.difference.mean()),'mae':float(p.difference.abs().mean()),'exact_agreement':float(p.difference.eq(0).mean()),'within_one_agreement':float(p.difference.abs().le(1).mean()),'matched_boxes_iou50':int(p.matched_boxes_iou50.sum()),'reference_only_boxes':int(p.reference_only_boxes.sum()),'candidate_only_boxes':int(p.candidate_only_boxes.sum()),'mean_matched_iou':float(p.matched_iou_sum.sum()/max(1,p.matched_boxes_iou50.sum()))}

def report():
    results=dict(refs)
    for v in VARIANTS:
        val=load_variant(v)
        if val is not None: results[v]=val
    rows=[compare('historical_vs_previous_cpu',results['historical'],results['previous_cpu'])]
    for v in VARIANTS:
        if v in results:
            for base in ['historical','previous_cpu']: rows.append(compare(base+'_vs_'+v,results[base],results[v]))
    for a,b in [('CPU_FP32','GPU_FP32'),('GPU_FP32','GPU_FP16'),('CPU_FP32','GPU_FP16')]:
        if a in results and b in results: rows.append(compare(a+'_vs_'+b,results[a],results[b]))
    summary=pd.DataFrame(rows); atom(run/'comparison_summary.csv',lambda t:summary.to_csv(t,index=False)); pkgz(run/'comparison_summary.pkl.gz',{'summary':summary,'protocol':protocol,'environment':env})
    status={v:'COMPLETE' if v in results else 'PENDING' for v in VARIANTS}; js(run/'status.json',status)
    table('Chunk 14 paired prediction comparison (NOT accuracy)',summary); table('Checkpoint status',pd.DataFrame(list(status.items()),columns=['variant','status'])); export_bundle()

# Self-test matching and baseline count difference before any new inference.
must(iou_pairs([[0,0,10,10]],[[0,0,10,10]])==(1,1.),'IoU self-test failed')
must(iou_pairs([[0,0,10,10]],[[20,20,30,30]])==(0,0.),'IoU self-test failed')
must(int(refs['previous_cpu'][0].detections.sum()-refs['historical'][0].detections.sum())==-474,'Unexpected baseline count difference')
for v in required_variants:
    must(load_variant(v) is not None, f'Required {v} checkpoint missing. Restore the latest compatible ZIP. No FP32 experiment will be repeated.')
    say('[SKIP VERIFIED]',v)
say('[FINAL STAGE] Only GPU_FP16 can run; no new Drive output writes.')
report()
new=0
try:
    for variant,(device,half) in VARIANTS.items():
        if variant != 'GPU_FP16': continue
        if load_variant(variant) is not None: say('[SKIP VERIFIED]',variant); continue
        if MAX_NEW_VARIANTS and new>=MAX_NEW_VARIANTS: break
        say('\n[RUN]',variant,'| 832 sampled frames, 750 core | device:',device)
        # Reinitialize model and tracker, identical pre-roll, no previous chunk state.
        torch.manual_seed(42); np.random.seed(42); torch.cuda.manual_seed_all(42)
        yolo=YOLO(str(model)); must(str(yolo.names[0]).lower()=='person','Wrong model class')
        cap=cv2.VideoCapture(str(video)); must(cap.isOpened(),'Video open failed')
        fr=[]; dr=[]; start=time.monotonic(); actual_half=None
        try:
            must((int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),cap.get(cv2.CAP_PROP_FPS))==(32763,25.),'Video metadata mismatch')
            must(cap.set(cv2.CAP_PROP_POS_FRAMES,PS) and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-PS)<1,'Video seek failed')
            for sf in range(PS,PE):
                ok,frame=cap.read(); must(ok,f'Video decode failed at {sf}')
                if sf%STRIDE: continue
                r=yolo.track(frame,persist=True,tracker=str(tracker),device=device,half=half,verbose=False,save=False,**config)[0]
                if actual_half is None:
                    backend=yolo.predictor.model; actual_half=bool(backend.fp16); must(actual_half==half,f'Requested precision {half}, actual {actual_half}'); must(str(backend.device).startswith('cuda' if device!='cpu' else 'cpu'),'Unexpected inference device')
                b=r.boxes; n=len(b) if b is not None else 0; ids=b.id.detach().cpu().numpy().astype(int).tolist() if n and b.id is not None else [None]*n
                confs=b.conf.detach().cpu().numpy() if n else []; coords=b.xyxy.detach().cpu().numpy() if n else []; tracked=sum(i is not None for i in ids); core=int(CS<=sf<CE)
                fr.append([13,sf,sf/FPS,core,n,tracked,n-tracked])
                for tid,conf,xy in zip(ids,confs,coords): dr.append([13,f'c0013_t{tid}' if tid is not None else '',tid,sf,sf/FPS,core,0,'person',float(conf),*map(float,xy)])
                if len(fr)%100==0 or len(fr)==len(expected): say(f'  {len(fr)}/{len(expected)} | {100*len(fr)/len(expected):.1f}% | {time.monotonic()-start:.1f}s')
        finally:
            cap.release(); del yolo; gc.collect(); torch.cuda.empty_cache()
        f=pd.DataFrame(fr,columns=FC); d=pd.DataFrame(dr,columns=DC); validate(f,d)
        vdir=run/variant; vdir.mkdir(exist_ok=True); csvgz(vdir/'frames.csv.gz',f); csvgz(vdir/'detections.csv.gz',d)
        js(vdir/'done.json',{'protocol_id':protocol_id,'run_id':run_id,'variant':variant,'device':device,'half':actual_half,'elapsed_seconds':time.monotonic()-start,'core_frames':len(expected_core),'sha256':{n:sha(vdir/n) for n in ['frames.csv.gz','detections.csv.gz']}})
        new+=1; say('[SAVED LOCAL CHECKPOINT]',variant); report()
except KeyboardInterrupt: say('Interrupted. Completed variants preserved; unfinished variant restarts from its pre-roll.')
finally:
    report()
    say('IMPORTANT: save the ZIP on your PC before resetting Colab. No ground-truth accuracy or causal diagnosis is established.')
    if AUTO_DOWNLOAD: files.download(str(bundle))
