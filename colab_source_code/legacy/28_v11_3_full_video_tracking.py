# =============================================================================
# PRESENCEIQ V11.3 | FULL-VIDEO TRACKING RELIABILITY
# ONE COLAB CELL | DRIVE | CHUNKED | RESUMABLE | LOW-RAM
# Samples every FRAME_STRIDE-th frame across the full 001.avi duration.
# IDs are chunk-local; overlap links are review candidates, never auto-merges.
# =============================================================================

# ------------------------------ EDIT SETTINGS ---------------------------------
FRAME_STRIDE = 3
CHUNK_SECONDS = 90
OVERLAP_SECONDS = 5
IMGSZ = 640
CONF = 0.10
IOU = 0.70
MAX_DET = 300
CLASS_IDS = [0]                 # V9 class 0 = person
DEVICE_REQUEST = "auto"         # auto / cpu / 0
MAX_CHUNKS_PER_RUN = 0          # 0 = all remaining chunks
VISUAL_SAMPLE_SECONDS = 30
LINK_IOU_THRESHOLD = 0.50
MIN_LINK_MATCH_FRAMES = 3
FRAGMENT_MAX_GAP_SECONDS = 2.0
FRAGMENT_MAX_CENTER_DISTANCE_NORM = 0.08
AUTO_DOWNLOAD_RESULTS_ZIP = True
# ------------------------------------------------------------------------------

import os, sys, gc, csv, json, math, time, shutil, zipfile, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

from google.colab import drive, files
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
V10_ROOT = ROOT / "training_runs/v10_yolo11n_bytetrack_demo"
V10_SAMPLE = V10_ROOT / "sample_video_00"
MODEL_PATH = ROOT / "training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt"
ARCHIVE_PATH = ROOT / "downloads/part1/part1.zip"
VIDEO_LOCAL = Path("/content/presenceiq_v11_2_source_video.avi")
VIDEO_SUFFIX = "/Data/Videos/001.avi"
BASE_OUT = ROOT / "training_runs/v11_3_full_video_tracking"
WORK = Path("/content/presenceiq_v11_3_work")
EXPECTED_FRAMES, EXPECTED_FPS = 32763, 25.0
ULTRALYTICS_VERSION = "8.4.212"

def log(*a): print(*a, flush=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""): h.update(b)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path)+".partial")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write_rows(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def atomic_copy(src, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(dst)+".partial")
    shutil.copy2(src, tmp); tmp.replace(dst)

def get_video():
    if VIDEO_LOCAL.is_file() and VIDEO_LOCAL.stat().st_size > 100_000_000:
        return VIDEO_LOCAL, "reused_local_video"
    if not ARCHIVE_PATH.is_file():
        raise FileNotFoundError(f"Neither extracted video nor Part 1 ZIP found: {ARCHIVE_PATH}")
    with zipfile.ZipFile(ARCHIVE_PATH) as z:
        matches = [n for n in z.namelist()
                   if n.replace("\\","/").endswith(VIDEO_SUFFIX)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one ZIP member ending {VIDEO_SUFFIX}; found {len(matches)}")
        member = matches[0]; info = z.getinfo(member)
        free = shutil.disk_usage("/content").free
        if info.file_size > free*0.90:
            raise OSError(f"Need {info.file_size/1024**3:.2f} GB free Colab disk space.")
        log("Extracting only:", member, f"({info.file_size/1024**3:.3f} GB)")
        tmp = Path(str(VIDEO_LOCAL)+".partial")
        with z.open(member) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8*1024*1024)
        tmp.replace(VIDEO_LOCAL)
    return VIDEO_LOCAL, "extracted_from_part1_zip"

# ------------------------------- PREFLIGHT ------------------------------------
started = time.time()
if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Existing V9 YOLO11n checkpoint not found: {MODEL_PATH}")

try:
    import importlib.metadata as md
    installed = md.version("ultralytics")
except Exception:
    installed = None
if installed != ULTRALYTICS_VERSION:
    log(f"Installing ultralytics=={ULTRALYTICS_VERSION}; current={installed}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           f"ultralytics=={ULTRALYTICS_VERSION}"])

import cv2, torch, ultralytics
from ultralytics import YOLO
from PIL import Image, ImageDraw

VIDEO, VIDEO_SOURCE = get_video()
cap0 = cv2.VideoCapture(str(VIDEO))
if not cap0.isOpened(): raise RuntimeError(f"Cannot open video: {VIDEO}")
VW = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
VH = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = float(cap0.get(cv2.CAP_PROP_FPS) or EXPECTED_FPS)
NFR = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT))
cap0.release()
if min(VW, VH, NFR) <= 0: raise RuntimeError("Invalid video metadata.")
if DEVICE_REQUEST == "auto": DEVICE = "0" if torch.cuda.is_available() else "cpu"
elif DEVICE_REQUEST == "cpu": DEVICE = "cpu"
else: DEVICE = DEVICE_REQUEST
USE_CUDA = DEVICE != "cpu" and torch.cuda.is_available()
if DEVICE != "cpu" and not USE_CUDA:
    log("CUDA unavailable; falling back to CPU."); DEVICE = "cpu"

tracker_candidates = [
    V10_SAMPLE/"bytetrack_presenceiq.yaml",
    V10_ROOT/"bytetrack_presenceiq.yaml"
]
if V10_ROOT.exists(): tracker_candidates.extend(V10_ROOT.rglob("bytetrack_presenceiq.yaml"))
TRACKER_SOURCE = next((Path(x) for x in tracker_candidates if Path(x).is_file()), None)
TRACKER_MODE = "existing_v10_custom_config"
if TRACKER_SOURCE is None:
    pkg = Path(ultralytics.__file__).resolve().parent
    TRACKER_SOURCE = pkg/"cfg"/"trackers"/"bytetrack.yaml"
    TRACKER_MODE = "ultralytics_default_fallback"
if not TRACKER_SOURCE.is_file(): raise FileNotFoundError(f"ByteTrack YAML missing: {TRACKER_SOURCE}")

MODEL_SHA, TRACKER_SHA = sha256(MODEL_PATH), sha256(TRACKER_SOURCE)
CONFIG = {
    "version":"V11.3", "model_sha256":MODEL_SHA, "tracker_sha256":TRACKER_SHA,
    "tracker_mode":TRACKER_MODE, "ultralytics":ultralytics.__version__,
    "frame_stride":FRAME_STRIDE, "chunk_seconds":CHUNK_SECONDS,
    "overlap_seconds":OVERLAP_SECONDS, "imgsz":IMGSZ, "conf":CONF,
    "iou":IOU, "max_det":MAX_DET, "classes":CLASS_IDS, "device":DEVICE
}
SIG = hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()[:12]
OUT = BASE_OUT/f"run_{SIG}"
CHUNKS, VIS, WORK = OUT/"chunks", OUT/"visual_samples", WORK
for d in (CHUNKS,VIS,WORK): d.mkdir(parents=True,exist_ok=True)
TRACKER_USED = OUT/"tracker_config_used.yaml"
if not TRACKER_USED.exists(): shutil.copy2(TRACKER_SOURCE,TRACKER_USED)
write_json(OUT/"run_manifest.json", {
    "config":CONFIG, "run_signature":SIG, "video":str(VIDEO),
    "video_source":VIDEO_SOURCE, "video_bytes":VIDEO.stat().st_size,
    "video_metadata":{"width":VW,"height":VH,"fps":FPS,"frames":NFR,
                      "duration_seconds":NFR/FPS},
    "sampling":"Every FRAME_STRIDE-th source frame; full duration sampled, not all frames.",
    "created_utc":datetime.now(timezone.utc).isoformat()
})

CORE_FRAMES = max(FRAME_STRIDE,int(CHUNK_SECONDS*FPS))
CORE_FRAMES -= CORE_FRAMES % FRAME_STRIDE
OVERLAP_FRAMES = max(FRAME_STRIDE,int(OVERLAP_SECONDS*FPS))
OVERLAP_FRAMES -= OVERLAP_FRAMES % FRAME_STRIDE
NCHUNKS = math.ceil(NFR/CORE_FRAMES)
EXPECTED_SAMPLES = len(range(0,NFR,FRAME_STRIDE))

log("="*78)
log("PRESENCEIQ V11.3 | FULL-VIDEO TRACKING RELIABILITY")
log("Video:",VIDEO,"|",VW,"x",VH,"|",FPS,"FPS |",NFR,"frames |",round(NFR/FPS/60,2),"min")
log("Model:",MODEL_PATH)
log("Tracker:",TRACKER_SOURCE,"|",TRACKER_MODE)
log("Device:",DEVICE,"| sampling:",f"{FPS/FRAME_STRIDE:.2f} FPS")
log("Chunks:",NCHUNKS,"| core:",CHUNK_SECONDS,"s | overlap:",OVERLAP_SECONDS,"s")
log("Expected core samples:",EXPECTED_SAMPLES)
log("Output:",OUT)
if TRACKER_MODE != "existing_v10_custom_config":
    log("WARNING: V10 custom tracker YAML not found; using Ultralytics default ByteTrack.")
if not USE_CUDA: log("CPU mode: low memory, potentially slower.")
log("="*78)

DET_FIELDS = ["chunk_index","chunk_track_id","local_track_id","source_frame",
 "timestamp_sec","is_core","class_id","class_name","confidence",
 "x1","y1","x2","y2","center_x","center_y","width","height"]
FRAME_FIELDS = ["chunk_index","source_frame","timestamp_sec","is_core",
 "detections","tracked_detections","untracked_detections"]
TRACK_FIELDS = ["chunk_index","chunk_track_id","local_track_id","class_id","class_name",
 "first_frame","last_frame","first_time_sec","last_time_sec","duration_sec",
 "all_detections","core_detections","mean_confidence",
 "first_center_x","first_center_y","last_center_x","last_center_y"]

def paths_for(i):
    s=f"chunk_{i:04d}"
    return {"det":CHUNKS/f"{s}_detections.csv","frames":CHUNKS/f"{s}_frames.csv",
            "tracks":CHUNKS/f"{s}_tracklets.csv","done":CHUNKS/f"{s}.done.json"}

def is_done(p):
    return p["done"].is_file() and all(p[k].is_file() and p[k].stat().st_size>10
                                      for k in ("det","frames","tracks"))

# ------------------------------- CHUNK RUNNER ---------------------------------
def run_chunk(i, cs, ce, ps, pe):
    p=paths_for(i)
    if is_done(p):
        log(f"[CHUNK {i+1}/{NCHUNKS}] RESUME SKIP")
        return "skipped"

    local=WORK/f"chunk_{i:04d}"
    if local.exists(): shutil.rmtree(local)
    local.mkdir(parents=True,exist_ok=True)
    ld,lf,lt=local/"detections.csv",local/"frames.csv",local/"tracklets.csv"
    cap=cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened(): raise RuntimeError("Cannot reopen source video.")
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(ps))
    model=YOLO(str(MODEL_PATH))
    stats={}
    nframes=ndet=ntracked=nuntracked=0
    sample_every=max(FRAME_STRIDE,int(VISUAL_SAMPLE_SECONDS*FPS))
    sf=ps

    try:
        with ld.open("w",newline="",encoding="utf-8") as fd, lf.open("w",newline="",encoding="utf-8") as ff:
            dw=csv.DictWriter(fd,fieldnames=DET_FIELDS); dw.writeheader()
            fw=csv.DictWriter(ff,fieldnames=FRAME_FIELDS); fw.writeheader()
            while sf<pe:
                ok,frame=cap.read()
                if not ok: break
                if sf%FRAME_STRIDE==0:
                    result=model.track(frame,persist=True,tracker=str(TRACKER_USED),
                        imgsz=IMGSZ,conf=CONF,iou=IOU,classes=CLASS_IDS,
                        max_det=MAX_DET,device=DEVICE,half=USE_CUDA,
                        verbose=False,save=False)[0]
                    boxes=result.boxes
                    n=0 if boxes is None else len(boxes)
                    if n:
                        xy=boxes.xyxy.detach().cpu().numpy()
                        cf=boxes.conf.detach().cpu().numpy()
                        cl=boxes.cls.detach().cpu().numpy().astype(int)
                        ids=(boxes.id.detach().cpu().numpy().astype(int).tolist()
                             if boxes.id is not None else [None]*n)
                    else:
                        xy=[]; cf=[]; cl=[]; ids=[]
                    core=int(cs<=sf<ce)
                    tracked=0
                    annotated=frame.copy() if core and sf%sample_every<FRAME_STRIDE else None
                    for j in range(n):
                        x1,y1,x2,y2=map(float,xy[j])
                        conf=float(cf[j]); cid=int(cl[j]); tid=ids[j]
                        names=model.names
                        cname=str(names.get(cid,cid) if isinstance(names,dict) else names[cid])
                        cx,cy=(x1+x2)/2,(y1+y2)/2
                        bw,bh=max(0,x2-x1),max(0,y2-y1)
                        tid_s="" if tid is None else str(int(tid))
                        key="" if tid is None else f"c{i:04d}_t{int(tid)}"
                        dw.writerow({"chunk_index":i,"chunk_track_id":key,"local_track_id":tid_s,
                            "source_frame":sf,"timestamp_sec":round(sf/FPS,5),"is_core":core,
                            "class_id":cid,"class_name":cname,"confidence":round(conf,6),
                            "x1":round(x1,2),"y1":round(y1,2),"x2":round(x2,2),"y2":round(y2,2),
                            "center_x":round(cx,2),"center_y":round(cy,2),
                            "width":round(bw,2),"height":round(bh,2)})
                        ndet+=1
                        if tid is not None:
                            tracked+=1; ntracked+=1
                            k=str(int(tid))
                            if k not in stats:
                                stats[k]={"first":sf,"last":sf,"all":0,"core":0,
                                    "sum_conf":0.0,"cid":cid,"cname":cname,
                                    "fcx":cx,"fcy":cy,"lcx":cx,"lcy":cy}
                            s=stats[k]; s["last"]=sf; s["all"]+=1
                            s["core"]+=core; s["sum_conf"]+=conf
                            s["lcx"],s["lcy"]=cx,cy
                        if annotated is not None:
                            seed=0 if tid is None else int(tid)
                            color=(60+(seed*47)%190,60+(seed*83)%190,60+(seed*29)%190)
                            a=(max(0,int(x1)),max(0,int(y1)))
                            b=(min(VW-1,int(x2)),min(VH-1,int(y2)))
                            cv2.rectangle(annotated,a,b,color,2)
                            label=f"ID {tid_s}" if tid is not None else f"person {conf:.2f}"
                            cv2.putText(annotated,label,(a[0],max(18,a[1]-5)),
                                cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
                    untracked=n-tracked; nuntracked+=untracked
                    fw.writerow({"chunk_index":i,"source_frame":sf,
                        "timestamp_sec":round(sf/FPS,5),"is_core":core,
                        "detections":n,"tracked_detections":tracked,
                        "untracked_detections":untracked})
                    nframes+=1
                    if annotated is not None:
                        scale=min(960/VW,540/VH,1.0)
                        if scale<1:
                            annotated=cv2.resize(annotated,(int(VW*scale),int(VH*scale)),
                                                 interpolation=cv2.INTER_AREA)
                        cv2.putText(annotated,f"V11.3 | chunk {i+1} | frame {sf} | {sf/FPS:.1f}s",
                            (10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
                        cv2.imwrite(str(local/f"sample_frame_{sf:08d}.jpg"),annotated,
                                    [int(cv2.IMWRITE_JPEG_QUALITY),82])
                    if nframes%100==0:
                        fd.flush(); ff.flush()
                        log(f"  sampled={nframes:,} detections={ndet:,} tracked={ntracked:,} frame={sf:,}")
                sf+=1
            fd.flush(); ff.flush()

        trows=[]
        for tid,s in stats.items():
            dur=max(0,(s["last"]-s["first"])/FPS)
            trows.append({"chunk_index":i,"chunk_track_id":f"c{i:04d}_t{tid}",
                "local_track_id":tid,"class_id":s["cid"],"class_name":s["cname"],
                "first_frame":s["first"],"last_frame":s["last"],
                "first_time_sec":round(s["first"]/FPS,5),"last_time_sec":round(s["last"]/FPS,5),
                "duration_sec":round(dur,5),"all_detections":s["all"],
                "core_detections":s["core"],
                "mean_confidence":round(s["sum_conf"]/max(1,s["all"]),6),
                "first_center_x":round(s["fcx"],2),"first_center_y":round(s["fcy"],2),
                "last_center_x":round(s["lcx"],2),"last_center_y":round(s["lcy"],2)})
        write_rows(lt,trows,TRACK_FIELDS)
    finally:
        cap.release()
        try: del model
        except Exception: pass
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    if sf<pe:
        raise RuntimeError(f"Chunk {i} decoder stopped at {sf}; expected {pe}.")
    for key,src in (("det",ld),("frames",lf),("tracks",lt)):
        atomic_copy(src,p[key])
    for img in local.glob("sample_frame_*.jpg"):
        atomic_copy(img,VIS/img.name)
    write_json(p["done"],{"chunk":i,"core_start":cs,"core_end_exclusive":ce,
        "process_start":ps,"process_end_exclusive":pe,"sampled_frames":nframes,
        "detections":ndet,"tracked":ntracked,"untracked":nuntracked,
        "tracklets":len(trows),"completed_utc":datetime.now(timezone.utc).isoformat()})
    log(f"[CHUNK {i+1}/{NCHUNKS}] SAVED | frames={nframes} detections={ndet} tracklets={len(trows)}")
    return "completed"

# Completed chunks are skipped. An interrupted chunk is restarted from its own start.
done_this_run=0
for i in range(NCHUNKS):
    cs=i*CORE_FRAMES; ce=min(NFR,(i+1)*CORE_FRAMES)
    ps=max(0,cs-OVERLAP_FRAMES); ps=(ps//FRAME_STRIDE)*FRAME_STRIDE
    pe=min(NFR,ce+OVERLAP_FRAMES)
    status=run_chunk(i,cs,ce,ps,pe)
    if status=="completed": done_this_run+=1
    if MAX_CHUNKS_PER_RUN and done_this_run>=MAX_CHUNKS_PER_RUN:
        log("MAX_CHUNKS_PER_RUN reached; rerun this cell to continue.")
        break

available=[i for i in range(NCHUNKS) if is_done(paths_for(i))]
all_complete=len(available)==NCHUNKS

def combine_csv(srcs,dst,fields):
    tmp=Path(str(dst)+".partial")
    with tmp.open("w",newline="",encoding="utf-8-sig") as out:
        w=csv.DictWriter(out,fieldnames=fields,extrasaction="ignore"); w.writeheader()
        for src in srcs:
            if not Path(src).is_file(): continue
            with open(src,newline="",encoding="utf-8-sig") as f:
                for row in csv.DictReader(f): w.writerow(row)
    tmp.replace(dst)

det_paths=[paths_for(i)["det"] for i in available]
frame_paths=[paths_for(i)["frames"] for i in available]
track_paths=[paths_for(i)["tracks"] for i in available]
combine_csv(det_paths,OUT/"v11_3_all_detections.csv",DET_FIELDS)
combine_csv(frame_paths,OUT/"v11_3_all_frame_summary.csv",FRAME_FIELDS)
combine_csv(track_paths,OUT/"v11_3_all_tracklets.csv",TRACK_FIELDS)

# --------------------------- TRACKLET REVIEW QUEUES ----------------------------
diag=math.hypot(VW,VH)
fragment=[]
for i in available:
    rows=read_rows(paths_for(i)["tracks"])
    for a in rows:
        for b in rows:
            if int(b["first_frame"])<=int(a["last_frame"]): continue
            gap=(int(b["first_frame"])-int(a["last_frame"]))/FPS
            if gap>FRAGMENT_MAX_GAP_SECONDS: continue
            dist=math.hypot(float(b["first_center_x"])-float(a["last_center_x"]),
                            float(b["first_center_y"])-float(a["last_center_y"]))/max(1,diag)
            if dist<=FRAGMENT_MAX_CENTER_DISTANCE_NORM:
                fragment.append({"chunk_index":i,"earlier_tracklet":a["chunk_track_id"],
                    "later_tracklet":b["chunk_track_id"],"gap_seconds":round(gap,5),
                    "normalized_center_distance":round(dist,6),
                    "manual_review":"PENDING",
                    "warning":"Short-gap spatial heuristic only; not an identity match."})
fragment_fields=["chunk_index","earlier_tracklet","later_tracklet","gap_seconds",
                 "normalized_center_distance","manual_review","warning"]
write_rows(OUT/"v11_3_within_chunk_fragmentation_candidates.csv",fragment,fragment_fields)

def box_iou(a,b):
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix1,iy1=max(ax1,bx1),max(ay1,by1)
    ix2,iy2=min(ax2,bx2),min(ay2,by2)
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    aa=max(0,ax2-ax1)*max(0,ay2-ay1)
    ab=max(0,bx2-bx1)*max(0,by2-by1)
    return inter/max(1e-9,aa+ab-inter)

# Match chunk-local tracklets only where both chunks processed the exact same frame.
link_acc={}
for i in range(NCHUNKS-1):
    pa,pb=paths_for(i),paths_for(i+1)
    if not (is_done(pa) and is_done(pb)): continue
    aa,bb=defaultdict(list),defaultdict(list)
    for r in read_rows(pa["det"]):
        if r["local_track_id"]: aa[int(r["source_frame"])].append(r)
    for r in read_rows(pb["det"]):
        if r["local_track_id"]: bb[int(r["source_frame"])].append(r)
    for sf in sorted(set(aa)&set(bb)):
        cand=[]
        for ra in aa[sf]:
            ba=[float(ra[k]) for k in ("x1","y1","x2","y2")]
            for rb in bb[sf]:
                if ra["class_id"]!=rb["class_id"]: continue
                bbx=[float(rb[k]) for k in ("x1","y1","x2","y2")]
                score=box_iou(ba,bbx)
                if score>=LINK_IOU_THRESHOLD:
                    cand.append((score,ra["chunk_track_id"],rb["chunk_track_id"]))
        useda,usedb=set(),set()
        for score,ka,kb in sorted(cand,reverse=True):
            if ka in useda or kb in usedb: continue
            useda.add(ka); usedb.add(kb)
            st=link_acc.setdefault((i,ka,kb),{"frames":set(),"iou":0.0})
            st["frames"].add(sf); st["iou"]+=score

links=[]
for (i,ka,kb),st in link_acc.items():
    n=len(st["frames"]); mean=st["iou"]/max(1,n)
    if n>=MIN_LINK_MATCH_FRAMES and mean>=LINK_IOU_THRESHOLD:
        links.append({"left_chunk":i,"right_chunk":i+1,
            "left_tracklet":ka,"right_tracklet":kb,"matched_overlap_frames":n,
            "mean_same_frame_iou":round(mean,6),
            "first_matched_frame":min(st["frames"]),"last_matched_frame":max(st["frames"]),
            "manual_review":"PENDING","automatic_merge":"NO"})
link_fields=["left_chunk","right_chunk","left_tracklet","right_tracklet",
    "matched_overlap_frames","mean_same_frame_iou","first_matched_frame",
    "last_matched_frame","manual_review","automatic_merge"]
write_rows(OUT/"v11_3_cross_chunk_continuity_candidates.csv",links,link_fields)

# Five equal time windows. Count only core frames to avoid overlap double-counting.
duration=NFR/FPS
windows=[{"window":i+1,"processed_frames":0,"detections":0,"tracked":0,
          "untracked":0,"tracklets":set()} for i in range(5)]
for p in frame_paths:
    for r in read_rows(p):
        if int(r["is_core"])!=1: continue
        wi=min(4,int((float(r["timestamp_sec"])/max(duration,1e-9))*5))
        w=windows[wi]; w["processed_frames"]+=1
        w["detections"]+=int(r["detections"])
        w["tracked"]+=int(r["tracked_detections"])
        w["untracked"]+=int(r["untracked_detections"])
for p in det_paths:
    for r in read_rows(p):
        if int(r["is_core"])!=1 or not r["chunk_track_id"]: continue
        wi=min(4,int((float(r["timestamp_sec"])/max(duration,1e-9))*5))
        windows[wi]["tracklets"].add(r["chunk_track_id"])
window_rows=[]
for i,w in enumerate(windows):
    window_rows.append({"window":i+1,"start_sec":round(duration*i/5,3),
        "end_sec":round(duration*(i+1)/5,3),"processed_frames":w["processed_frames"],
        "detections":w["detections"],"tracked_detections":w["tracked"],
        "untracked_detections":w["untracked"],"tracklets_observed":len(w["tracklets"]),
        "mean_detections_per_frame":round(w["detections"]/max(1,w["processed_frames"]),4)})
write_rows(OUT/"v11_3_five_window_summary.csv",window_rows,list(window_rows[0]))

# Core-only totals and tracklet duration distribution.
core_frames=sum(w["processed_frames"] for w in window_rows)
detections=sum(w["detections"] for w in window_rows)
tracked=sum(w["tracked_detections"] for w in window_rows)
untracked=sum(w["untracked_detections"] for w in window_rows)
tracklets=[]
for p in track_paths: tracklets.extend(read_rows(p))
durations=[float(r["duration_sec"]) for r in tracklets]
short=sum(1 for r in tracklets if int(r["all_detections"])<3 or float(r["duration_sec"])<1.0)

# Annotated sample contact sheet (no full video is copied into the ZIP).
samples=sorted(VIS.glob("sample_frame_*.jpg"))
contact=OUT/"v11_3_annotated_video_contact_sheet.jpg"
if samples:
    tw,th,lh,cols=320,180,24,3
    sheet=Image.new("RGB",(cols*tw,math.ceil(len(samples)/cols)*(th+lh)),"white")
    draw=ImageDraw.Draw(sheet)
    for j,p in enumerate(samples):
        im=Image.open(p).convert("RGB"); im.thumbnail((tw,th))
        x=(j%cols)*tw; y=(j//cols)*(th+lh)
        sheet.paste(im,(x,y+lh))
        draw.text((x+4,y+4),p.stem.replace("sample_frame_","source frame "),fill="black")
    sheet.save(contact,quality=85)

summary={
 "version":"V11.3","status":"complete" if all_complete else "partial_resumable",
 "created_utc":datetime.now(timezone.utc).isoformat(),
 "video":{"path":str(VIDEO),"source":VIDEO_SOURCE,"width":VW,"height":VH,
          "fps":FPS,"frames":NFR,"duration_seconds":duration},
 "model":{"path":str(MODEL_PATH),"sha256":MODEL_SHA},
 "tracker":{"path":str(TRACKER_USED),"source":str(TRACKER_SOURCE),
            "mode":TRACKER_MODE,"sha256":TRACKER_SHA},
 "inference":{"device":DEVICE,"imgsz":IMGSZ,"conf":CONF,"iou":IOU,
              "classes":CLASS_IDS,"frame_stride":FRAME_STRIDE,
              "effective_sample_fps":FPS/FRAME_STRIDE,
              "chunk_seconds":CHUNK_SECONDS,"overlap_seconds":OVERLAP_SECONDS},
 "coverage":{"total_chunks":NCHUNKS,"completed_chunks":len(available),
             "all_chunks_complete":all_complete,
             "expected_core_sampled_frames":EXPECTED_SAMPLES,
             "processed_core_sampled_frames":core_frames,
             "fraction":round(core_frames/max(1,EXPECTED_SAMPLES),6)},
 "core_metrics":{"person_detections":detections,"tracked_detections":tracked,
    "untracked_detections":untracked,
    "tracked_detection_fraction":round(tracked/max(1,detections),6),
    "chunk_local_tracklets":len(tracklets),
    "mean_tracklet_duration_seconds":round(sum(durations)/max(1,len(durations)),4),
    "short_tracklets_under_1s_or_3_detections":short,
    "within_chunk_review_candidates":len(fragment),
    "cross_chunk_continuity_candidates":len(links)},
 "five_windows":window_rows,
 "chunk_status":[{"chunk":i,"complete":is_done(paths_for(i))} for i in range(NCHUNKS)],
 "limitations":[
    "Every third source frame is processed by default; not an all-frame 25-FPS evaluation.",
    "ByteTrack restarts at each chunk; track IDs are chunk-local.",
    "Overlap links are continuity candidates only; no automatic ID merging.",
    "No identity ground truth is available, so IDF1, HOTA, MOTA or ID-switch rate are not claimed.",
    "Spatial-temporal fragmentation candidates require manual review.",
    "No face recognition, identity verification or attendance decision."
 ],
 "elapsed_seconds_this_run":round(time.time()-started,2)
}
write_json(OUT/"v11_3_full_video_tracking_summary.json",summary)

# ------------------------------- RESULTS ZIP ----------------------------------
zip_path=OUT/"PresenceIQ_V11_3_Full_Video_Tracking_Results.zip"
tmpzip=Path(str(zip_path)+".partial"); tmpzip.unlink(missing_ok=True)
with zipfile.ZipFile(tmpzip,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and p not in (zip_path,tmpzip) and not p.name.endswith(".partial"):
            z.write(p,p.relative_to(OUT))
tmpzip.replace(zip_path)

log("\n"+"="*78)
log("PRESENCEIQ V11.3 | SUMMARY")
log("Status:",summary["status"])
log("Completed chunks:",len(available),"/",NCHUNKS)
log("Core sampled frames:",core_frames,"/",EXPECTED_SAMPLES)
log("Person detections:",detections,"| tracked:",tracked,"| untracked:",untracked)
log("Chunk-local tracklets:",len(tracklets))
log("Within-chunk review candidates:",len(fragment))
log("Cross-chunk continuity candidates:",len(links))
log("Five-window report:",OUT/"v11_3_five_window_summary.csv")
log("Summary JSON:",OUT/"v11_3_full_video_tracking_summary.json")
log("Results ZIP:",zip_path)
log("No ID merging, identity verification, face recognition or attendance decision.")
log("="*78)
if AUTO_DOWNLOAD_RESULTS_ZIP: files.download(str(zip_path))
