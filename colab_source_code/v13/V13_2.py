# PresenceIQ V13.2 | Detector versus tracker precision isolation | Single cell | No Drive output writes
# EDIT SETTINGS ONLY
ROOT = '/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS'
MAX_NEW_VARIANTS = 0  # 0: run both new GPU variants; 1: one per execution
BASELINE_ZIP = ''  # V13.1 FINAL checkpoint; upload prompted if not cached
RESUME_V132_ZIP = ''  # optional path to V13.2 checkpoint on Colab local disk
PROMPT_V132_RESUME = False  # set True after runtime reset IF you have a V13.2 backup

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
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.partial')
    try: writer(t); os.replace(t,p)
    finally: t.unlink(missing_ok=True)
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
output=Path('/content/presenceiq_v13_2_results'); output.mkdir(exist_ok=True)
bundle=Path('/content/PresenceIQ_V13_2_checkpoint.zip')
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
say('GPU verified:',env['gpu'],'| V13.1-compatible environment signature:',run_id)

# ---------------- V13.2: immutable completed baseline ----------------
import io, inspect, itertools
BASELINE_SHA='e86ea7bfb4fe9e5d2a9582a1ef2468cad3a5b824a9bc27c9555e8ed4c706761a'
BASELINE_ID='8ba8201032124714'
baseline_cache=work/'v13_1_final_verified.zip'
def request_zip(prompt,dest):
    say(prompt)
    uploaded=files.upload(); must(len(uploaded)==1,'Upload exactly one ZIP file')
    payload=next(iter(uploaded.values())); must(len(payload)<100*1024**2,'Unexpected checkpoint size')
    atom(dest,lambda t:t.write_bytes(payload)); del uploaded,payload
    return Path(dest)
if BASELINE_ZIP:
    baseline_path=Path(BASELINE_ZIP)
elif baseline_cache.is_file() and sha(baseline_cache)==BASELINE_SHA:
    baseline_path=baseline_cache
elif Path('/content/PresenceIQ_V13_1_FINAL_checkpoint.zip').is_file() and sha('/content/PresenceIQ_V13_1_FINAL_checkpoint.zip')==BASELINE_SHA:
    baseline_path=Path('/content/PresenceIQ_V13_1_FINAL_checkpoint.zip')
else:
    baseline_path=request_zip('Upload your completed PresenceIQ_V13_1_FINAL_checkpoint.zip (2.43 MiB), not a partial checkpoint.',baseline_cache)
must(baseline_path.is_file() and sha(baseline_path)==BASELINE_SHA,'This is not the exact completed V13.1 ZIP supplied for analysis. Select the original final backup, not a newly generated ZIP.')
if baseline_path!=baseline_cache: atom(baseline_cache,lambda t:shutil.copyfile(baseline_path,t))
with zipfile.ZipFile(baseline_cache) as z:
    must(z.testzip() is None,'Corrupted baseline ZIP')
    saved=json.loads(z.read(BASELINE_ID+'/protocol.json'))
    must(saved['protocol_id']==protocol_id and saved['protocol']==protocol,'V13.1 protocol mismatch')
    baseline={}
    for v in VARIANTS:
        p=f'{BASELINE_ID}/{v}/'; marker=json.loads(z.read(p+'done.json'))
        must(marker['protocol_id']==protocol_id and marker['run_id']==BASELINE_ID and marker['variant']==v,'Baseline marker mismatch')
        must(marker['half']==VARIANTS[v][1],'Baseline precision mismatch')
        payload=[z.read(p+n) for n in ('frames.csv.gz','detections.csv.gz')]
        must(all(hashlib.sha256(b).hexdigest()==marker['sha256'][n] for b,n in zip(payload,('frames.csv.gz','detections.csv.gz'))),'Baseline file hash mismatch')
        baseline[v]=validate(*(pd.read_csv(io.BytesIO(b),compression='gzip') for b in payload))
    must(int(baseline['GPU_FP32'][0].detections.sum())==19353 and int(baseline['GPU_FP16'][0].detections.sum())==19827,'Unexpected baseline totals')
same_environment=env==saved['environment']
say('[V13.1 BASELINE VERIFIED] All 3 variants, no need to repeat CPU. Same recorded environment:',same_environment)
if not same_environment: say('[NOTICE] Runtime differs from V13.1. New FP32/FP16 are paired only within this new environment. Baseline replay agreement will be reported separately.')
NEW_VARIANTS={'GPU_FP32':False,'GPU_FP16':True}
new_protocol={'version':'V13.2-prepost-v1','baseline_sha256':BASELINE_SHA,'original_protocol_id':protocol_id,'method':'pre-tracker callback at postprocess end; same-call returned tracking results','precision_variants':NEW_VARIANTS,'environment':env,'config':config,'core':[CS,CE],'process':[PS,PE],'stride':STRIDE,'fps':FPS}
new_id=hashlib.sha256(json.dumps(new_protocol,sort_keys=True).encode()).hexdigest()
run=output/new_id[:16]; run.mkdir(exist_ok=True); js(run/'manifest.json',{'run_id':new_id,'protocol':new_protocol,'baseline_environment_match':same_environment})
PRE_COLS=['source_frame','timestamp_sec','is_core','class_id','confidence','x1','y1','x2','y2']
NEW_FC=['source_frame','timestamp_sec','is_core','pre_count','post_count','tracked_count','untracked_count']
NEW_DC=PRE_COLS+['local_track_id']
DATA_NAMES=('frames.csv.gz','pre_boxes.csv.gz','post_boxes.csv.gz')

def validate_new(f,pre,post):
    f=f.sort_values('source_frame').reset_index(drop=True)
    must(np.array_equal(f.source_frame.to_numpy(),expected),'New sampled frame coverage mismatch')
    must(np.array_equal(f.is_core.to_numpy(),((f.source_frame>=CS)&(f.source_frame<CE)).astype(int)),'New core flags mismatch')
    must(np.allclose(f.timestamp_sec,f.source_frame/FPS,atol=1e-6,rtol=0),'New timestamp mismatch')
    for d,count in [(pre,'pre_count'),(post,'post_count')]:
        must(d.source_frame.isin(f.source_frame).all() and d.class_id.eq(0).all() and d.confidence.between(0,1).all(),'Invalid prediction records')
        must(np.isfinite(d[['x1','y1','x2','y2']]).all().all() and (d.x2>d.x1).all() and (d.y2>d.y1).all(),'Invalid box geometry')
        must(np.allclose(d.timestamp_sec,d.source_frame/FPS,atol=1e-6,rtol=0),'Invalid box timestamps')
        must(d.is_core.eq(((d.source_frame>=CS)&(d.source_frame<CE)).astype(int)).all(),'Invalid box core flags')
        must((f.source_frame.map(d.groupby('source_frame').size()).fillna(0)==f[count]).all(),'Frame/box count mismatch')
    must((f.source_frame.map(post.groupby('source_frame').local_track_id.count()).fillna(0)==f.tracked_count).all(),'Tracking count mismatch')
    must((f.tracked_count+f.untracked_count==f.post_count).all(),'Untracked count mismatch')
    must(not post.dropna(subset=['local_track_id']).duplicated(['source_frame','local_track_id']).any(),'Duplicate tracked ID within frame')
    return tuple(x[x.is_core==1].copy() for x in (f,pre,post))

def load_new(v):
    vdir=run/v; marker=vdir/'done.json'
    if not marker.is_file(): return None
    m=json.loads(marker.read_text()); must(m['run_id']==new_id and m['variant']==v and m['half']==NEW_VARIANTS[v],'Invalid V13.2 marker')
    must(all((vdir/n).is_file() and sha(vdir/n)==m['sha256'][n] for n in DATA_NAMES),'V13.2 checkpoint hashes differ')
    return validate_new(*(pd.read_csv(vdir/n) for n in DATA_NAMES))

def export_bundle():
    def write(t):
        with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and not p.name.endswith('.partial'): z.write(p,str(p.relative_to(output)))
    atom(bundle,write); say(f'[BACKUP READY] {bundle} | {bundle.stat().st_size/1024**2:.2f} MiB')

if PROMPT_V132_RESUME and not RESUME_V132_ZIP:
    RESUME_V132_ZIP=str(request_zip('Upload your previous V13.2 checkpoint ZIP.',work/'v13_2_restore.zip'))
if RESUME_V132_ZIP:
    with zipfile.ZipFile(RESUME_V132_ZIP) as z:
        must(len(z.infolist())<100 and sum(i.file_size for i in z.infolist())<100*1024**2,'Unexpected V13.2 checkpoint size')
        p=run.name+'/'
        must(p+'manifest.json' in z.namelist(),'V13.2 checkpoint belongs to a different recorded environment. Preserve it; do not mix runs.')
        must(json.loads(z.read(p+'manifest.json'))['run_id']==new_id,'V13.2 manifest mismatch')
        for v in NEW_VARIANTS:
            vp=p+v+'/'
            if vp+'done.json' not in z.namelist(): continue
            m=json.loads(z.read(vp+'done.json')); must(m['run_id']==new_id and m['variant']==v and m['half']==NEW_VARIANTS[v],'V13.2 restore marker mismatch')
            payload={n:z.read(vp+n) for n in DATA_NAMES}
            must(all(hashlib.sha256(b).hexdigest()==m['sha256'][n] for n,b in payload.items()),'V13.2 restore hash mismatch')
            validate_new(*(pd.read_csv(io.BytesIO(payload[n]),compression='gzip') for n in DATA_NAMES))
            for n,b in payload.items(): atom(run/v/n,lambda t,b=b:t.write_bytes(b))
            js(run/v/'done.json',m)
    say('[RESTORE COMPLETE] Verified V13.2 stages restored.')

# ---------------- Prediction-to-prediction matching ----------------
# Maximize cardinality of IoU >= threshold pairs, then IoU. Not accuracy.
def match_pairs(a,b,threshold=.5):
    a=np.asarray(a,dtype=float).reshape(-1,4); b=np.asarray(b,dtype=float).reshape(-1,4)
    if not len(a) or not len(b): return np.array([],int),np.array([],int),np.array([],float)
    lo=np.maximum(a[:,None,:2],b[None,:,:2]); hi=np.minimum(a[:,None,2:],b[None,:,2:]); inter=np.maximum(hi-lo,0).prod(axis=2)
    union=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)[None,:]-inter
    iou=inter/np.maximum(union,1e-12); valid=iou>=threshold
    r,c=linear_sum_assignment(-(valid*(min(len(a),len(b))+1+iou))); keep=valid[r,c]
    return r[keep],c[keep],iou[r[keep],c[keep]]

BOX=['x1','y1','x2','y2']
PAIR_COLS=['source_frame','reference_count','candidate_count','difference','matched_boxes','reference_only','candidate_only','iou_sum','mean_matched_conf_abs_diff']

def paired(label,a,b,write=True):
    ag={k:v.reset_index(drop=True) for k,v in a.groupby('source_frame')}; bg={k:v.reset_index(drop=True) for k,v in b.groupby('source_frame')}
    empty=pd.DataFrame(columns=BOX+['confidence']); rows=[]; unmatched=[]
    for sf in expected_core:
        aa=ag.get(sf,empty); bb=bg.get(sf,empty)
        r,c,iou=match_pairs(aa[BOX],bb[BOX]); n,m=len(aa),len(bb)
        confdiff=np.abs(aa.confidence.to_numpy(dtype=float)[r]-bb.confidence.to_numpy(dtype=float)[c])
        rows.append([sf,n,m,m-n,len(r),n-len(r),m-len(c),float(iou.sum()),float(confdiff.mean()) if len(r) else np.nan])
        if write:
            for side,df,matched in [('reference_only',aa,r),('candidate_only',bb,c)]:
                mask=np.ones(len(df),bool); mask[matched]=False
                for row in df.loc[mask,BOX+['confidence']].itertuples(index=False,name=None): unmatched.append([sf,side,*row])
    p=pd.DataFrame(rows,columns=PAIR_COLS)
    if write:
        csvgz(run/f'paired_{label}.csv.gz',p)
        csvgz(run/f'unmatched_{label}.csv.gz',pd.DataFrame(unmatched,columns=['source_frame','side']+BOX+['confidence']))
    summary={'comparison':label,'frames':len(p),'reference_detections':int(p.reference_count.sum()),'candidate_detections':int(p.candidate_count.sum()),'bias':float(p.difference.mean()),'mae':float(p.difference.abs().mean()),'exact_agreement':float(p.difference.eq(0).mean()),'within_one_agreement':float(p.difference.abs().le(1).mean()),'matched_boxes_iou50':int(p.matched_boxes.sum()),'reference_only':int(p.reference_only.sum()),'candidate_only':int(p.candidate_only.sum()),'mean_matched_iou':float(p.iou_sum.sum()/p.matched_boxes.sum()) if p.matched_boxes.sum() else None}
    return summary,p

def summarize_stages(results):
    summaries=[]; stage_rows=[]; stage_pairs={}; replay_ok={}
    for v,(f,pre,post) in results.items():
        for label,a,b in [(v+'_pre_vs_post',pre,post),(v+'_saved_vs_replay',baseline[v][1],post)]:
            stat,p=paired(label,a,b); summaries.append(stat); stage_pairs[label]=p
        check=summaries[-1]; replay_ok[v]=bool(check['exact_agreement']==1 and check['reference_only']==0 and check['candidate_only']==0 and check['mean_matched_iou'] is not None and check['mean_matched_iou']>=.999)
        stage_rows.append({'variant':v,'core_frames':len(f),'pre_detections':int(f.pre_count.sum()),'post_detections':int(f.post_count.sum()),'tracked_detections':int(f.tracked_count.sum()),'untracked_detections':int(f.untracked_count.sum()),'net_post_minus_pre':int((f.post_count-f.pre_count).sum()),'frames_post_count_changed':int(f.pre_count.ne(f.post_count).sum()),'saved_replay_count_and_spatial_gate':replay_ok[v]})
    detail=pd.DataFrame(stage_rows)
    if len(detail): table('V13.2 detector input and returned tracking output',detail); atom(run/'stage_summary.csv',lambda t:detail.to_csv(t,index=False))
    categories=pd.DataFrame(); diagnosis=pd.DataFrame(); qa=pd.DataFrame()
    if len(results)==2:
        f32,pre32,post32=results['GPU_FP32']; f16,pre16,post16=results['GPU_FP16']
        for label,a,b in [('FP32_vs_FP16_pre',pre32,pre16),('FP32_vs_FP16_post',post32,post16)]:
            stat,p=paired(label,a,b); summaries.append(stat); stage_pairs[label]=p
        a,b=stage_pairs['FP32_vs_FP16_pre'],stage_pairs['FP32_vs_FP16_post']
        q=pd.DataFrame({'source_frame':expected_core,'timestamp_sec':expected_core/FPS,'pre_fp32':a.reference_count,'pre_fp16':a.candidate_count,'post_fp32':b.reference_count,'post_fp16':b.candidate_count,'pre_delta':a.difference,'post_delta':b.difference,'pre_unmatched':a.reference_only+a.candidate_only,'post_unmatched':b.reference_only+b.candidate_only})
        q['tracker_stage_net_change_in_delta']=q.post_delta-q.pre_delta
        q['count_category']=np.select([q.pre_delta.eq(0)&q.post_delta.eq(0),q.pre_delta.eq(0)&q.post_delta.ne(0),q.pre_delta.ne(0)&q.post_delta.eq(0)],['equal_at_both','new_count_difference_after_tracking','pre_difference_not_present_after_tracking'],default='count_difference_at_both')
        q['spatial_category']=np.select([q.pre_unmatched.eq(0)&q.post_unmatched.eq(0),q.pre_unmatched.eq(0)&q.post_unmatched.ne(0),q.pre_unmatched.ne(0)&q.post_unmatched.eq(0)],['matched_at_both','new_unmatched_after_tracking','pre_unmatched_not_present_after_tracking'],default='unmatched_at_both')
        csvgz(run/'frame_stage_discrepancies.csv.gz',q)
        categories=pd.concat([q.count_category.value_counts().rename_axis('category').reset_index(name='frames').assign(metric='count'),q.spatial_category.value_counts().rename_axis('category').reset_index(name='frames').assign(metric='spatial')],ignore_index=True)
        atom(run/'stage_categories.csv',lambda t:categories.to_csv(t,index=False)); table('Disagreement location (descriptive, not causal attribution)',categories)
        diagnosis=pd.DataFrame([{'pre_precision_count_delta':int(q.pre_delta.sum()),'post_precision_count_delta':int(q.post_delta.sum()),'net_delta_change_across_tracking':int(q.tracker_stage_net_change_in_delta.sum()),'pre_disagreement_frames':int(q.pre_delta.ne(0).sum()),'post_disagreement_frames':int(q.post_delta.ne(0).sum()),'saved_replay_gate_both':all(replay_ok.values()),'v13_1_environment_match':same_environment}])
        table('Precision discrepancy decomposition',diagnosis); atom(run/'discrepancy_summary.csv',lambda t:diagnosis.to_csv(t,index=False))
        # Fixed seed, stratified candidate sample for later independent human annotation.
        # A purposive audit set, NOT a representative accuracy sample.
        chosen=[]; rng=np.random.default_rng(42)
        for label,g in q.groupby('count_category',sort=True):
            indices=rng.choice(g.index.to_numpy(),size=min(12,len(g)),replace=False)
            chosen.append(q.loc[indices].assign(selection_stratum=label))
        qa=pd.concat(chosen,ignore_index=True).sort_values('source_frame'); qa['human_review_status']='NOT_ANNOTATED'; qa['ground_truth_count']=''; qa['review_notes']=''
        atom(run/'manual_annotation_candidates.csv',lambda t:qa.to_csv(t,index=False))
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(10,3)); ax.plot(q.timestamp_sec,q.pre_delta,label='Before ByteTrack',alpha=.8); ax.plot(q.timestamp_sec,q.post_delta,label='Returned tracking output',alpha=.7); ax.axhline(0,color='gray',linewidth=.8); ax.set(xlabel='Original video time (s)',ylabel='FP16 minus FP32 count',title='Chunk 14: stage-wise precision differences'); ax.legend(); fig.tight_layout(); plt.show(); plt.close(fig)
    summary=pd.DataFrame(summaries)
    if len(summary): table('Paired predictions (NOT accuracy)',summary); atom(run/'comparison_summary.csv',lambda t:summary.to_csv(t,index=False))
    status={v:'COMPLETE' if v in results else 'PENDING' for v in NEW_VARIANTS}
    table('V13.2 checkpoint status',pd.DataFrame(list(status.items()),columns=['variant','status'])); js(run/'status.json',status)
    pkgz(run/'research_results.pkl.gz',{'stage_summary':detail,'comparisons':summary,'categories':categories,'discrepancy_summary':diagnosis,'annotation_candidates':qa,'protocol':new_protocol,'status':status})
    export_bundle()

# ---------------- Capture pre-tracker boxes in the SAME model.track call ----------------
def read_boxes(result,sf,pre=False):
    b=result.boxes; n=len(b) if b is not None else 0
    if not n: return []
    if pre: must(b.id is None,'Pre-tracker capture already contains track IDs. Callback order is incompatible; stopping.')
    xy=b.xyxy.detach().cpu().numpy().copy(); scores=b.conf.detach().cpu().numpy().copy(); cls=b.cls.detach().cpu().numpy().copy()
    ids=b.id.detach().cpu().numpy().astype(int).tolist() if not pre and b.id is not None else [None]*n
    rows=[]
    for coords,conf,c,tid in zip(xy,scores,cls,ids):
        row=[sf,sf/FPS,int(CS<=sf<CE),int(c),float(conf),*map(float,coords)]
        rows.append(row if pre else row+[tid])
    return rows

def run_variant(v,half):
    torch.manual_seed(42); np.random.seed(42); torch.cuda.manual_seed_all(42)
    yolo=YOLO(str(model)); must(str(yolo.names[0]).lower()=='person','Wrong trained model')
    event='on_predict_postprocess_end'; capture={'sf':None,'calls':0,'rows':None}
    # This hook is inserted first, before model.track registers its tracker callback.
    # Deep-copy numeric arrays immediately; the tracker mutates returned Results.
    def capture_pre(predictor):
        must(capture['sf'] is not None and len(predictor.results)==1,'Unexpected callback batch')
        capture['calls']+=1; must(capture['calls']==1,'Pre-tracker hook invoked multiple times')
        capture['rows']=read_boxes(predictor.results[0],capture['sf'],pre=True)
    must(event in yolo.callbacks,'Required postprocess callback unavailable in installed version')
    yolo.callbacks[event].insert(0,capture_pre)
    cap=cv2.VideoCapture(str(video)); must(cap.isOpened(),'Video open failed')
    frames=[]; pre_rows=[]; post_rows=[]; start=time.monotonic(); actual_half=None
    say(f'[RUN] {v} | same-pass pre/post capture | {len(expected)} frames')
    try:
        must((int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),cap.get(cv2.CAP_PROP_FPS))==(32763,25.),'Video metadata mismatch')
        must(cap.set(cv2.CAP_PROP_POS_FRAMES,PS) and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-PS)<1,'Video seek failed')
        for sf in range(PS,PE):
            ok,frame=cap.read(); must(ok,f'Video decode failed at {sf}')
            if sf%STRIDE: continue
            capture.update(sf=sf,calls=0,rows=None)
            r=yolo.track(frame,persist=True,tracker=str(tracker),device='0',half=half,verbose=False,save=False,**config)[0]
            must(capture['calls']==1 and capture['rows'] is not None,'Pre-tracker hook did not capture exactly once')
            if actual_half is None:
                backend=yolo.predictor.model; actual_half=bool(backend.fp16)
                must(actual_half==half and str(backend.device).startswith('cuda'),'Actual precision/device differs from requested')
                must(hasattr(yolo.predictor,'trackers') and type(yolo.predictor.trackers[0]).__name__=='BYTETracker','Expected ByteTrack is not active')
                cb=yolo.predictor.callbacks[event]; must(cb[0] is capture_pre,'Pre-tracker callback no longer first; aborting')
                # Require a real registered tracking callback, not just an object with a tracker name.
                must(any('on_predict_postprocess_end' in getattr(getattr(x,'func',x),'__name__','') and getattr(getattr(x,'func',x),'__module__','').startswith('ultralytics.trackers') for x in cb[1:]),'Tracking callback order cannot be established')
                say('[HOOK VERIFIED] Actual half:',actual_half,'| tracker:',type(yolo.predictor.trackers[0]).__name__)
            before=capture['rows']; after=read_boxes(r,sf); ntracked=sum(x[-1] is not None for x in after)
            frames.append([sf,sf/FPS,int(CS<=sf<CE),len(before),len(after),ntracked,len(after)-ntracked]); pre_rows.extend(before); post_rows.extend(after)
            if len(frames)%100==0 or len(frames)==len(expected): say(f'  {len(frames)}/{len(expected)} | {100*len(frames)/len(expected):.1f}% | {time.monotonic()-start:.1f}s')
    finally:
        cap.release(); del yolo; gc.collect(); torch.cuda.empty_cache()
    f=pd.DataFrame(frames,columns=NEW_FC); pre=pd.DataFrame(pre_rows,columns=PRE_COLS); post=pd.DataFrame(post_rows,columns=NEW_DC); validate_new(f,pre,post)
    vdir=run/v; vdir.mkdir(exist_ok=True)
    for n,d in zip(DATA_NAMES,[f,pre,post]): csvgz(vdir/n,d)
    js(vdir/'done.json',{'run_id':new_id,'variant':v,'half':actual_half,'elapsed_seconds':time.monotonic()-start,'core_frames':len(expected_core),'sha256':{n:sha(vdir/n) for n in DATA_NAMES}})
    say('[SAVED LOCAL CHECKPOINT]',v)

# Self-tests: threshold, one-to-one cardinality and baseline counts.
must(len(match_pairs([[0,0,10,10]],[[0,0,10,10]])[0])==1,'IoU identity self-test')
must(len(match_pairs([[0,0,10,10]],[[20,20,30,30]])[0])==0,'IoU disjoint self-test')
must(len(match_pairs([[0,0,10,10]],[[0,0,10,10],[0,0,10,10]])[0])==1,'IoU one-to-one self-test')
must(isinstance(MAX_NEW_VARIANTS,int) and 0<=MAX_NEW_VARIANTS<=2,'MAX_NEW_VARIANTS must be 0,1,2')
completed={v:r for v in NEW_VARIANTS if (r:=load_new(v)) is not None}
summarize_stages(completed)
new=0
try:
    for v,half in NEW_VARIANTS.items():
        if v in completed: say('[SKIP VERIFIED]',v); continue
        if MAX_NEW_VARIANTS and new>=MAX_NEW_VARIANTS: break
        run_variant(v,half); completed[v]=load_new(v); new+=1
        # Persist after each variant, before more work.
        summarize_stages(completed)
except KeyboardInterrupt:
    say('Interrupted. Completed variants saved; interrupted variant must restart from original pre-roll.')
finally:
    completed={v:r for v in NEW_VARIANTS if (r:=load_new(v)) is not None}
    summarize_stages(completed)
    say('Save the V13.2 ZIP on your PC before resetting the runtime. Drive output writes: 0.')
    say('No ground-truth accuracy or causal diagnosis of internal detector/NMS mechanisms is established. Pre is post-NMS, not raw logits. Returned post results can include untracked boxes; tracked_count is explicit.')
    if AUTO_DOWNLOAD: files.download(str(bundle))
