# PRESENCEIQ V12.3–V13 | ONE CELL | ORIGINAL DATA ONLY | RESUMABLE
# ---------------- EDIT SETTINGS ONLY ----------------
RUN_FRESH = True                 # False: exact replay audit only
MAX_NEW_CHUNKS = 0              # 0 = all; 1 = smoke test, resume later
DEVICE_REQUEST = 'auto'          # auto / cpu / 0
ROOT_OVERRIDE = ''               # optional local project root
ORIGINAL_ZIP_OVERRIDE = ''       # optional original tracking-results ZIP
VIDEO_OVERRIDE = ''              # optional authorized 001.avi
MODEL_OVERRIDE = ''              # optional original best.pt
LIVE_JSON_OVERRIDE = ''          # optional real API observations JSON
APP_CSV_OVERRIDE = ''            # optional real application CSV
# ---------------------------------------------------
import os, sys, json, csv, time, hashlib, shutil, zipfile, pickle, subprocess, math, platform, gc
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    from IPython.display import display
except ImportError:
    display = print
COLAB = 'google.colab' in sys.modules or Path('/content').exists()
if COLAB:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=True)
ROOT = Path(os.getenv('PIQ_ROOT') or ROOT_OVERRIDE or '/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS')
ORIGINAL = ROOT/'training_runs/v11_3_full_video_tracking/run_b0551157b9f1'
ZIP = Path(os.getenv('PIQ_ORIGINAL_ZIP') or ORIGINAL_ZIP_OVERRIDE) if (os.getenv('PIQ_ORIGINAL_ZIP') or ORIGINAL_ZIP_OVERRIDE) else None
MODEL = Path(MODEL_OVERRIDE) if MODEL_OVERRIDE else ROOT/'training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt'
OUTROOT = ROOT/'training_runs/presenceiq_v13_validation'
OUTROOT.mkdir(parents=True, exist_ok=True)
RUN_FRESH = RUN_FRESH and os.getenv('PIQ_AUDIT_ONLY','0')!='1'
APP_CSV_OVERRIDE = os.getenv('PIQ_APP_CSV') or APP_CSV_OVERRIDE
LIVE_JSON_OVERRIDE = os.getenv('PIQ_LIVE_JSON') or LIVE_JSON_OVERRIDE

def say(*a): print(*a,flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def atomic(p, writer):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.partial'); writer(t); os.replace(t,p)
def js(p,obj): atomic(p,lambda t:t.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str),encoding='utf-8'))
def save(p,df): atomic(p,lambda t:df.to_csv(t,index=False))
def pk(p,obj):
    def write(t):
        with t.open('wb') as f: pickle.dump(obj,f,protocol=pickle.HIGHEST_PROTOCOL)
    atomic(p,write)
def must(ok,msg):
    if not ok: raise RuntimeError(msg)
def show(title,df):
    say('\n'+'='*72+'\n'+title+'\n'+'='*72); display(df)
# Source files from the existing completed run. Never extract arbitrary ZIP paths.
NAMES=['run_manifest.json','v11_3_full_video_tracking_summary.json','v11_3_all_frame_summary.csv','v11_3_all_detections.csv','tracker_config_used.yaml','v11_3_within_chunk_fragmentation_candidates.csv','v11_3_cross_chunk_continuity_candidates.csv']
if ZIP is None and not all((ORIGINAL/n).is_file() for n in NAMES):
    candidates=[ORIGINAL/'PresenceIQ_V11_3_Full_Video_Tracking_Results.zip',ROOT/'PresenceIQ_V11_3_Original_Results.zip']
    ZIP=next((p for p in candidates if p.is_file()),None)
if ZIP is not None:
    source_dir=OUTROOT/'source_cache'/sha(ZIP)[:16]; source_dir.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        for n in NAMES:
            found=[x for x in z.infolist() if Path(x.filename).name==n]
            must(len(found)==1,f'Expected exactly one {n} in archive')
            def copy_member(t,info=found[0]):
                with z.open(info) as a,t.open('wb') as b: shutil.copyfileobj(a,b)
            atomic(source_dir/n,copy_member)
else: source_dir=ORIGINAL
for n in NAMES: must((source_dir/n).is_file(),f'Missing original source: {source_dir/n}')
meta=json.loads((source_dir/NAMES[1]).read_text()); manifest=json.loads((source_dir/NAMES[0]).read_text()); cfg=manifest['config']
D=float(meta['video']['duration_seconds']); FPS=float(meta['video']['fps']); N=int(meta['video']['frames']); STRIDE=int(cfg['frame_stride'])
EXPECTED=np.arange(0,N,STRIDE,dtype=np.int64); must(meta['coverage']['all_chunks_complete'],'Incomplete original run')
must(abs(N/FPS-D)<1e-8,'Duration inconsistent with source metadata')
source_hashes={n:sha(source_dir/n) for n in NAMES}; must(source_hashes[NAMES[4]]==meta['tracker']['sha256'],'Original tracker hash mismatch')
SIGN=hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()[:16]
OUT=OUTROOT/('original_'+SIGN); OUT.mkdir(exist_ok=True)
js(OUT/'source_manifest.json',{'files_sha256':source_hashes,'original_config':cfg,'duration_seconds':D,'fps':FPS,'frames':N,'python':sys.version})
say('Original source verified:',source_dir,'\nOutput:',OUT)

def read_evidence(frame_path,det_path,expected):
    f=pd.read_csv(frame_path); d=pd.read_csv(det_path,low_memory=False)
    f=f[f.is_core==1].copy().sort_values('source_frame').reset_index(drop=True); d=d[d.is_core==1].copy()
    must(np.array_equal(f.source_frame.to_numpy(),expected),'Missing, duplicate or unexpected core frames')
    must(np.isfinite(f.timestamp_sec).all() and np.allclose(f.timestamp_sec,f.source_frame/FPS,atol=1e-5,rtol=0),'Timestamp mismatch')
    must(d.confidence.between(0,1).all() and (d.class_id==0).all(),'Invalid person detection confidence/class')
    must(d.source_frame.isin(f.source_frame).all(),'Orphan detection')
    must((f.detections>=0).all() and (f.tracked_detections>=0).all() and (f.tracked_detections<=f.detections).all(),'Invalid counts')
    g=d.groupby('source_frame').agg(actual_count=('confidence','size'),mean_confidence=('confidence','mean'),low_conf_fraction=('confidence',lambda v:(v<0.5).mean()),actual_tracked=('chunk_track_id','count'))
    f=f.merge(g,left_on='source_frame',right_index=True,how='left').fillna({'actual_count':0,'mean_confidence':0.,'low_conf_fraction':0.,'actual_tracked':0})
    must((f.detections==f.actual_count).all() and (f.tracked_detections==f.actual_tracked).all(),'Frame/detection/track count mismatch')
    f['timestamp_sec']=f.source_frame/FPS; f['window']=np.minimum(5,np.floor(f.timestamp_sec*5/D).astype(int)+1)
    f['untracked_fraction']=np.where(f.detections>0,(f.detections-f.tracked_detections)/f.detections.clip(lower=1),0)
    f['gap_seconds']=f.timestamp_sec.diff().fillna(0); f['count_change']=f.detections.diff().abs().fillna(0)
    return f,d

def windows(f,d):
    rows=[]
    for w in range(1,6):
        a=f[f.window==w]; b=d[d.source_frame.isin(a.source_frame)]
        rows.append({'window':w,'start_seconds':D*(w-1)/5,'end_seconds':D*w/5,'samples':len(a),'total_detections':int(a.detections.sum()),'tracked_detections':int(a.tracked_detections.sum()),'mean_observed_people':a.detections.mean() if len(a) else None,'mean_frame_confidence':a.mean_confidence.mean() if len(a) else None,'detection_weighted_confidence':b.confidence.mean() if len(b) else None,'chunk_local_tracklets':int(b.chunk_track_id.nunique())})
    return pd.DataFrame(rows)

say('\n[V12.3] Reconstructing exact temporal evidence')
old,old_det=read_evidence(source_dir/NAMES[2],source_dir/NAMES[3],EXPECTED)
oldw=windows(old,old_det)
for actual, reference in zip(oldw.to_dict('records'),meta['five_windows']):
    must(actual['samples']==reference['processed_frames'] and actual['total_detections']==reference['detections'] and actual['tracked_detections']==reference['tracked_detections'],'Original window reproduction failed')
must(int(old.detections.sum())==meta['core_metrics']['person_detections'],'Original detection total mismatch')
save(OUT/'V12_3_exact_frames.csv',old); save(OUT/'V12_3_exact_windows.csv',oldw)
pk(OUT/'V12_3_evidence.pkl',{'frames':old,'windows':oldw,'source_hashes':source_hashes})
show('V12.3 exact original windows — PASS',oldw)

# V12.6 descriptive uncertainty / review candidates. No calibrated risk claims.
def uncertainty(f,label,out):
    a=f.copy(); stride_sec=STRIDE/FPS
    a['zero_count']=a.detections.eq(0); a['legacy_flag']=a.zero_count | ((a.detections>0)&(a.mean_confidence<0.5)) | (a.gap_seconds>20)
    a['sampling_gap']=a.gap_seconds>1.5*stride_sec
    a['low_confidence_fraction_flag']=a.low_conf_fraction>=0.20
    a['untracked_flag']=a.untracked_fraction>0
    a['count_jump_flag']=a.count_change>=5
    a['expanded_review_flag']=a[['legacy_flag','sampling_gap','low_confidence_fraction_flag','untracked_flag','count_jump_flag']].any(axis=1)
    flags=['legacy_flag','sampling_gap','low_confidence_fraction_flag','untracked_flag','count_jump_flag','expanded_review_flag']
    agg=a.groupby('window')[flags].sum().reset_index(); agg['samples']=a.groupby('window').size().values
    save(out/f'{label}_uncertainty_frames.csv',a); save(out/f'{label}_uncertainty_windows.csv',agg)
    q=a[a.expanded_review_flag][['source_frame','timestamp_sec','window','detections','mean_confidence',*flags]].copy(); q['review_decision']='PENDING'; q['review_note']=''
    review=out/f'{label}_review_queue.csv'
    if review.exists():
        prior=pd.read_csv(review,keep_default_na=False)[['source_frame','review_decision','review_note']]; q=q.drop(columns=['review_decision','review_note']).merge(prior,on='source_frame',how='left').fillna({'review_decision':'PENDING','review_note':''})
    save(review,q)
    sensitivity=[]
    for threshold in [.3,.4,.5,.6,.7,.8]:
        flagged=a.zero_count | ((a.detections>0)&(a.mean_confidence<threshold)) | a.sampling_gap
        sensitivity.append({'confidence_threshold':threshold,'flagged_frames':int(flagged.sum()),'review_fraction':float(flagged.mean()),'retained_fraction':float((~flagged).mean())})
    save(out/f'{label}_threshold_sensitivity.csv',pd.DataFrame(sensitivity))
    show(label+' heuristic uncertainty — not error rates',agg)
    return agg
old_u=uncertainty(old,'historical',OUT)
for n in NAMES[5:]:
    dest=OUT/n
    if not dest.exists(): atomic(dest,lambda t,n=n:shutil.copyfile(source_dir/n,t))
    say('Original tracklet review candidates:',n,len(pd.read_csv(source_dir/n)))
fig,ax=plt.subplots(figsize=(11,3)); ax.plot(old.timestamp_sec,old.detections,alpha=.35,label='Frame count'); ax.plot(old.timestamp_sec,old.detections.rolling(83,min_periods=1).mean(),label='~10 s rolling mean'); ax.set(xlabel='Original video time (s)',ylabel='Observed people',title='Original presence evidence'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'historical_temporal_counts.png',dpi=160); plt.show(); plt.close(fig)

# V12.4 fresh inference, independent run (same model, tracker, sampling and chunks).
# Only complete chunk files + hash markers are reused. Chunk-local IDs are never merged.
fresh=None; freshw=None; fresh_u=None; fresh_status='NOT_REQUESTED'; fresh_out=None
if RUN_FRESH:
    try:
        say('\n[V12.4] Fresh original-video inference')
        must(MODEL.is_file(),f'Original best.pt missing: {MODEL}')
        must(sha(MODEL)==meta['model']['sha256'],'Model hash differs from original; refusing unfair comparison')
        import importlib.metadata as md
        required=cfg['ultralytics']
        try: installed=md.version('ultralytics')
        except md.PackageNotFoundError: installed=None
        if installed!=required: subprocess.check_call([sys.executable,'-m','pip','install','-q',f'ultralytics=={required}'])
        try: import lap
        except ImportError: subprocess.check_call([sys.executable,'-m','pip','install','-q','lap>=0.5.12,<0.6'])
        import torch, cv2, ultralytics
        from ultralytics import YOLO
        # Silence ONLY the repetitive half-deprecation notice; retain all other warnings.
        # Keep the original inference precision and run signature unchanged.
        import logging
        from ultralytics.utils import LOGGER
        class _PresenceIQHalfNoticeFilter(logging.Filter):
            def filter(self, record):
                message = record.getMessage().lower()
                return not ("'half' is deprecated" in message and "quantize" in message)
        for _old_filter in list(LOGGER.filters):
            if type(_old_filter).__name__ == '_PresenceIQHalfNoticeFilter':
                LOGGER.removeFilter(_old_filter)
        LOGGER.addFilter(_PresenceIQHalfNoticeFilter())
        must(ultralytics.__version__==required,'Restart runtime if a different Ultralytics version was already imported')
        device=('0' if torch.cuda.is_available() else 'cpu') if DEVICE_REQUEST=='auto' else DEVICE_REQUEST
        must(device=='cpu' or torch.cuda.is_available(),'Requested CUDA device unavailable')
        video=Path(VIDEO_OVERRIDE) if VIDEO_OVERRIDE else Path('/content/presenceiq_v13_video001.avi')
        if not VIDEO_OVERRIDE:
            raw=ROOT/'downloads/part1/part1.zip'; must(raw.is_file(),f'Original dataset ZIP missing: {raw}')
            with zipfile.ZipFile(raw) as z:
                members=[x for x in z.infolist() if x.filename.replace('\\','/').endswith('/Data/Videos/001.avi')]; must(len(members)==1,'Cannot uniquely locate original 001.avi')
                m=members[0]; stamp=video.with_suffix('.source.json'); key={'archive':str(raw),'archive_bytes':raw.stat().st_size,'member':m.filename,'crc':m.CRC,'bytes':m.file_size}
                if not(video.is_file() and stamp.is_file() and json.loads(stamp.read_text())==key and video.stat().st_size==m.file_size):
                    must(shutil.disk_usage(video.parent).free>m.file_size*1.1,'Insufficient local storage for original video')
                    def extract(t):
                        with z.open(m) as a,t.open('wb') as b: shutil.copyfileobj(a,b,8*1024*1024)
                    atomic(video,extract); js(stamp,key)
        must(video.is_file(),'Original video not found'); vhash=sha(video)
        cap=cv2.VideoCapture(str(video)); must(cap.isOpened(),'Video open failed'); actual=(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),float(cap.get(cv2.CAP_PROP_FPS)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))); cap.release()
        must(actual==(N,FPS,meta['video']['width'],meta['video']['height']),'Original video metadata mismatch')
        if VIDEO_OVERRIDE: say('WARNING: supplied video matches metadata, but original V11.3 recorded no video hash; exact identity must be verified by user.')
        execution={'source_signature':SIGN,'video_sha256':vhash,'model_sha256':sha(MODEL),'tracker_sha256':source_hashes[NAMES[4]],'config':cfg,'device':device,'torch':torch.__version__,'opencv':cv2.__version__,'ultralytics':ultralytics.__version__,'gpu':torch.cuda.get_device_name(0) if device!='cpu' else 'CPU','half':device!='cpu','runner_version':'13.0.1'}
        runid=hashlib.sha256(json.dumps(execution,sort_keys=True).encode()).hexdigest()[:16]; fresh_out=OUT/'fresh'/runid; chunks=fresh_out/'chunks'; chunks.mkdir(parents=True,exist_ok=True); js(fresh_out/'run_manifest.json',execution)
        tracker=fresh_out/'tracker_config_used.yaml'; atomic(tracker,lambda t:shutil.copyfile(source_dir/NAMES[4],t))
        weights=fresh_out/'models/best.pt';
        if not weights.exists() or sha(weights)!=execution['model_sha256']: atomic(weights,lambda t:shutil.copyfile(MODEL,t))
        core=max(STRIDE,int(cfg['chunk_seconds']*FPS)); core-=core%STRIDE
        overlap=max(STRIDE,int(cfg['overlap_seconds']*FPS)); overlap-=overlap%STRIDE
        nch=math.ceil(N/core); completed=[]; new=0
        ff=['chunk_index','source_frame','timestamp_sec','is_core','detections','tracked_detections','untracked_detections']
        df=['chunk_index','chunk_track_id','local_track_id','source_frame','timestamp_sec','is_core','class_id','class_name','confidence','x1','y1','x2','y2']
        for i in range(nch):
            cs=i*core; ce=min(N,cs+core); ps=max(0,cs-overlap); pe=min(N,ce+overlap)
            fpath=chunks/f'chunk_{i:04d}_frames.csv'; dpath=chunks/f'chunk_{i:04d}_detections.csv'; marker=chunks/f'chunk_{i:04d}.done.json'
            if marker.exists() and fpath.exists() and dpath.exists():
                m=json.loads(marker.read_text())
                if m.get('frame_sha256')==sha(fpath) and m.get('detection_sha256')==sha(dpath):
                    completed.append((fpath,dpath)); say(f'[CHUNK {i+1}/{nch}] VERIFIED RESUME SKIP'); continue
            if MAX_NEW_CHUNKS and new>=MAX_NEW_CHUNKS: break
            expected_chunk_samples=len(range(ps,pe,STRIDE))
            say(f'[CHUNK {i+1}/{nch}] core {cs}:{ce}, process {ps}:{pe}; {expected_chunk_samples} sampled frames')
            model=YOLO(str(weights)); must(str(model.names[0]).lower()=='person','Class 0 is not person')
            cap=cv2.VideoCapture(str(video)); must(cap.isOpened(),'Cannot reopen video'); cap.set(cv2.CAP_PROP_POS_FRAMES,ps); must(abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-ps)<1,'Video seek failed')
            fr=[]; dr=[]; begun=time.monotonic()
            try:
                for sf in range(ps,pe):
                    ok,frame=cap.read(); must(ok,f'Decode failed at {sf}')
                    if sf%STRIDE: continue
                    result=model.track(frame,persist=True,tracker=str(tracker),imgsz=cfg['imgsz'],conf=cfg['conf'],iou=cfg['iou'],classes=cfg['classes'],max_det=cfg['max_det'],device=device,half=device!='cpu',verbose=False,save=False)[0]
                    b=result.boxes; n=len(b) if b is not None else 0; ids=b.id.detach().cpu().numpy().astype(int).tolist() if n and b.id is not None else [None]*n; confs=b.conf.detach().cpu().numpy() if n else []; coords=b.xyxy.detach().cpu().numpy() if n else []; tracked=sum(x is not None for x in ids); iscore=int(cs<=sf<ce)
                    fr.append([i,sf,sf/FPS,iscore,n,tracked,n-tracked])
                    for tid,conf,xy in zip(ids,confs,coords): dr.append([i,f'c{i:04d}_t{tid}' if tid is not None else '',tid,sf,sf/FPS,iscore,0,'person',float(conf),*map(float,xy)])
                    if len(fr)%100==0 or len(fr)==expected_chunk_samples:
                        say(f'  [{len(fr)}/{expected_chunk_samples}] {100*len(fr)/expected_chunk_samples:.1f}% | source frame {sf} | {time.monotonic()-begun:.1f}s')
            finally: cap.release(); del model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
            save(fpath,pd.DataFrame(fr,columns=ff)); save(dpath,pd.DataFrame(dr,columns=df))
            read_evidence(fpath,dpath,np.arange(cs,ce,STRIDE))
            js(marker,{'frame_sha256':sha(fpath),'detection_sha256':sha(dpath),'core_frames':len(range(cs,ce,STRIDE)),'elapsed_seconds':time.monotonic()-begun}); completed.append((fpath,dpath)); new+=1
            say(f'[CHUNK {i+1}/{nch}] SAVED TO DRIVE')
        js(fresh_out/'checkpoint.json',{'verified_chunks':len(completed),'total_chunks':nch,'complete':len(completed)==nch})
        if len(completed)==nch:
            allf=fresh_out/'fresh_frame_summary.csv'; alld=fresh_out/'fresh_detections.csv'
            save(allf,pd.concat([pd.read_csv(f) for f,d in completed],ignore_index=True)); save(alld,pd.concat([pd.read_csv(d,low_memory=False) for f,d in completed],ignore_index=True))
            fresh,fd=read_evidence(allf,alld,EXPECTED); freshw=windows(fresh,fd); fresh_u=uncertainty(fresh,'fresh',fresh_out)
            save(fresh_out/'V12_4_exact_windows.csv',freshw); pk(fresh_out/'fresh_evidence.pkl',{'frames':fresh,'windows':freshw,'manifest':execution}); show('Fresh inference windows',freshw)
            fresh_status='COMPLETE'; del fd
        else: fresh_status=f'PARTIAL_{len(completed)}_OF_{nch}'; say('Re-run this same cell to continue from verified chunks.')
    except KeyboardInterrupt:
        fresh_status='INTERRUPTED'
        say('Stopped by user. Completed chunk markers remain saved in Drive. The unfinished chunk will restart on rerun.')
    except Exception as e:
        fresh_status='BLOCKED: '+str(e); say(fresh_status); say('Original audit remains saved. Correct the error and rerun the same cell.')

# V13 comparison: same source frames for historical/fresh; live remains descriptive.
comparison={'original_frames':len(old),'original_detections':int(old.detections.sum()),'exact_window_reproduction':'PASS','historical_legacy_flags':int(old_u.legacy_flag.sum()),'historical_expanded_review_candidates':int(old_u.expanded_review_flag.sum()),'fresh_status':fresh_status,'live_status':'NOT_PROVIDED','application_csv_status':'NOT_PROVIDED','ground_truth_status':'NOT_EVALUATED','attendance_accuracy':'NOT_ESTIMATED'}
if fresh is not None:
    paired=old[['source_frame','window','detections','mean_confidence']].merge(fresh[['source_frame','detections','mean_confidence']],on='source_frame',suffixes=('_historical','_fresh'),validate='one_to_one'); paired['count_difference']=paired.detections_fresh-paired.detections_historical
    save(fresh_out/'V13_paired_frames.csv',paired); delta=oldw.merge(freshw,on='window',suffixes=('_historical','_fresh')); save(fresh_out/'V13_paired_windows.csv',delta)
    comparison.update(fresh_frames=len(fresh),fresh_detections=int(fresh.detections.sum()),paired_count_mae=float(paired.count_difference.abs().mean()),paired_count_bias=float(paired.count_difference.mean()),exact_count_agreement=float(paired.count_difference.eq(0).mean()))
    show('V13 historical versus fresh windows (not ground-truth accuracy)',delta[['window','samples_historical','samples_fresh','total_detections_historical','total_detections_fresh','mean_observed_people_historical','mean_observed_people_fresh']])
if APP_CSV_OVERRIDE:
    a=pd.read_csv(APP_CSV_OVERRIDE); must(set(a.window)==set(range(1,6)) and len(a)==5,'Expected five application windows'); a=a.sort_values('window'); comp=a.merge(oldw,on='window',suffixes=('_app','_original')); save(OUT/'V13_app_csv_comparison.csv',comp)
    exact=np.allclose(a.window_start_seconds,oldw.start_seconds,atol=1e-8,rtol=0) and np.allclose(a.window_end_seconds,oldw.end_seconds,atol=1e-8,rtol=0) and np.array_equal(a.samples,oldw.samples) and np.allclose(a.average_people,oldw.mean_observed_people,atol=1e-10,rtol=0) and np.allclose(a.average_confidence,oldw.mean_frame_confidence,atol=1e-10,rtol=0)
    if 'total_detections' in a: exact=exact and np.array_equal(a.total_detections,oldw.total_detections)
    comparison['application_csv_status']='PASS_EXACT' if exact else 'MISMATCH_OR_LEGACY_ROUNDING'
if LIVE_JSON_OVERRIDE:
    a=pd.DataFrame(json.loads(Path(LIVE_JSON_OVERRIDE).read_text(encoding='utf-8-sig'))); required={'sessionId','source','count','trackedCount','meanConfidence','elapsedSeconds'}; must(required<=set(a.columns) and len(a)>0,'Missing live observation columns'); must(a.sessionId.nunique()==1 and a.source.eq('BROWSER_WEBCAM').all(),'Use one real browser webcam session only'); must(a.meanConfidence.between(0,1).all() and a['count'].ge(0).all() and a.trackedCount.between(0,a['count']).all(),'Invalid live evidence')
    a=a.sort_values('elapsedSeconds'); save(OUT/'V12_5_live_observations.csv',a); comparison.update(live_status='REAL_OBSERVATIONS_PRESENT',live_samples=len(a),live_mean_count=float(a['count'].mean()),live_mean_confidence=float(a.meanConfidence.mean()),live_max_gap=float(a.elapsedSeconds.diff().max()) if len(a)>1 else None)
    show('Live webcam descriptive evidence (different scene; no paired comparison)',a[['elapsedSeconds','count','trackedCount','meanConfidence']].head(20))
js(OUT/'V13_validation_summary.json',comparison); save(OUT/'V13_validation_summary.csv',pd.DataFrame([comparison])); pk(OUT/'V13_validation_results.pkl',{'summary':comparison,'original_windows':oldw,'fresh_windows':freshw,'original_uncertainty':old_u,'fresh_uncertainty':fresh_u})
show('FINAL VALIDATION STATUS',pd.DataFrame(list(comparison.items()),columns=['check','result']))
say('Saved CSV / PKL / JSON / PNG and checkpoints:',OUT)
if fresh_out: say('Fresh run and original model copy:',fresh_out)
say('Ground truth, false-absence/presence accuracy, calibrated uncertainty, and production validation are not established by these experiments.')
