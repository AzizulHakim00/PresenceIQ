# =============================================================================
# PRESENCEIQ V11.2.4 | CONTEXT-AWARE TRACK VERIFICATION
# ONE CELL | GOOGLE DRIVE | CPU ONLY | NO YOLO | NO TRAINING
# Creates annotated full frames, expanded context crops, contact sheets,
# manual review CSVs, JSON summary and a downloadable ZIP.
# No identity verification, ID merging or attendance decisions.
# =============================================================================

from google.colab import drive, files
drive.mount("/content/drive", force_remount=False)

from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
import csv, json, math, shutil, zipfile
import cv2
from PIL import Image, ImageDraw
from IPython.display import display, Image as DisplayImage

# ------------------------------- SETTINGS -------------------------------------
ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
V10 = ROOT / "training_runs/v10_yolo11n_bytetrack_demo/sample_video_00"
V11 = ROOT / "training_runs/v11_1_tracking_reliability_audit/sample_video_00"
TARGET_IDS = {"21", "46", "29", "31"}
MAX_SAMPLES_PER_TRACK = 10
CONTEXT_PADDING = 1.35
MIN_CROP_W, MIN_CROP_H = 320, 320
MAX_CROP_W, MAX_CROP_H = 1000, 850
FORCE_REBUILD = False

# Optional overrides if automatic lookup fails.
MANUAL_VIDEO_PATH = ""       # e.g. /content/presenceiq_v11_2_source_video.avi
MANUAL_ARCHIVE_PATH = ""     # exact path to part1.zip
MANUAL_VIDEO_MEMBER = ""     # exact ZIP member path to 001.avi

DET_CSV = V10 / "v10_track_detections.csv"
FRAME_CSV = V10 / "v10_frame_summary.csv"
CAND_CSV = V11 / "v11_1_possible_id_fragmentation_candidates.csv"
OUT = ROOT / "training_runs/v11_2_4_context_aware_verification/sample_video_00"
FULL_DIR, CROP_DIR = OUT / "annotated_full_frames", OUT / "expanded_context_crops"
FULL_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

def log(*x): print(*x, flush=True)
def iv(x, d=-1):
    try: return int(float(x))
    except (TypeError, ValueError): return d
def fv(x, d=None):
    try:
        y = float(x)
        return y if math.isfinite(y) else d
    except (TypeError, ValueError): return d
def sort_id(x):
    s = str(x)
    return (0, int(s)) if s.isdigit() else (1, s)
def read_csv(p):
    with Path(p).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def write_csv(p, rows):
    if not rows: return
    with Path(p).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
def write_json(p, obj):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)

# ------------------------------- CHECK INPUTS ---------------------------------
for p in (DET_CSV, CAND_CSV):
    if not p.is_file(): raise FileNotFoundError(f"Required input missing: {p}")

frame_map = {}
if FRAME_CSV.is_file():
    for r in read_csv(FRAME_CSV):
        pf, sf = iv(r.get("processed_frame")), iv(r.get("source_frame"))
        if pf >= 0 and sf >= 0:
            frame_map[pf] = {"source_frame": sf, "timestamp": fv(r.get("timestamp_sec"))}

# ------------------------------- FIND VIDEO -----------------------------------
def find_video():
    if MANUAL_VIDEO_PATH and Path(MANUAL_VIDEO_PATH).is_file():
        return Path(MANUAL_VIDEO_PATH), None, None
    cached = Path("/content/presenceiq_v11_2_source_video.avi")
    if cached.is_file() and cached.stat().st_size:
        return cached, None, None

    archive = Path(MANUAL_ARCHIVE_PATH) if MANUAL_ARCHIVE_PATH else None
    if archive and not archive.is_file():
        raise FileNotFoundError(f"MANUAL_ARCHIVE_PATH not found: {archive}")
    if archive is None:
        for p in (ROOT/"downloads/part1/part1.zip", ROOT/"downloads/part1.zip"):
            if p.is_file(): archive = p; break
    if archive is None:
        zips = list((ROOT/"downloads").rglob("part1.zip"))
        if zips: archive = zips[0]
    if archive is None:
        raise FileNotFoundError("Source video and part1.zip were not found in Drive.")

    output = Path("/content/presenceiq_v11_2_source_video.avi")
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if MANUAL_VIDEO_MEMBER:
            member = MANUAL_VIDEO_MEMBER
            if member not in names: raise FileNotFoundError("ZIP member not found: "+member)
        else:
            matches = [n for n in names if n.replace("\\","/").endswith("/Data/Videos/001.avi")]
            if len(matches) != 1:
                matches = [n for n in names if Path(n).name.lower()=="001.avi"]
            if len(matches) != 1:
                raise RuntimeError("Cannot uniquely identify 001.avi. Set MANUAL_VIDEO_MEMBER.")
            member = matches[0]
        info = z.getinfo(member)
        free = shutil.disk_usage("/content").free
        if info.file_size > free * .9:
            raise OSError(f"Video needs {info.file_size/1e9:.2f} GB but /content disk space is insufficient.")
        log("Extracting only:", member, "|", round(info.file_size/1e9,3), "GB")
        with z.open(member) as src, output.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8*1024*1024)
    return output, archive, member

# ------------------------------- LOAD DETECTIONS -------------------------------
all_by_pf = defaultdict(list)
tracks = defaultdict(list)
source_to_pfs = defaultdict(set)

with DET_CSV.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    cols = set(reader.fieldnames or [])
    box_keys = next((keys for keys in [
        ("x1","y1","x2","y2"), ("xmin","ymin","xmax","ymax"),
        ("bbox_x1","bbox_y1","bbox_x2","bbox_y2")
    ] if set(keys).issubset(cols)), None)
    if box_keys is None:
        raise ValueError("No xyxy bounding-box columns found. CSV columns: "+str(sorted(cols)))

    for raw in reader:
        tid = str(raw.get("track_id") or "").strip()
        pf = iv(raw.get("processed_frame"))
        if not tid or pf < 0: continue
        sf = iv(raw.get("source_frame"))
        ts = fv(raw.get("timestamp_sec"))
        if sf < 0 and pf in frame_map: sf = frame_map[pf]["source_frame"]
        if ts is None and pf in frame_map: ts = frame_map[pf]["timestamp"]
        box = [fv(raw.get(k)) for k in box_keys]
        box = box if all(v is not None for v in box) else None
        rec = {
            "track_id":tid, "processed_frame":pf, "source_frame":sf,
            "timestamp_sec":ts, "class_id":str(raw.get("class_id") or ""),
            "class_name":str(raw.get("class_name") or "").lower(),
            "confidence":fv(raw.get("confidence"),0.0), "box":box
        }
        all_by_pf[pf].append(rec)
        if sf >= 0: source_to_pfs[sf].add(pf)
        if tid in TARGET_IDS and sf >= 0 and box:
            tracks[tid].append(rec)

for tid in TARGET_IDS:
    tracks[tid].sort(key=lambda r:(r["processed_frame"],r["source_frame"]))
missing = [t for t in TARGET_IDS if not tracks.get(t)]
if missing: raise RuntimeError("No usable V10 detections for IDs: "+str(missing))

candidates = read_csv(CAND_CSV)
if not candidates: raise RuntimeError("V11.1 candidate CSV is empty.")

# Select evenly spaced detections per ID; force-include pair transition endpoints.
selected = {}
reasons = defaultdict(set)
target_ids_by_frame = defaultdict(set)
pair_tags = defaultdict(set)

def add_rec(r, reason, pair=""):
    key = (r["track_id"], r["processed_frame"])
    selected[key] = r
    reasons[r["source_frame"]].add(reason)
    target_ids_by_frame[r["source_frame"]].add(r["track_id"])
    if pair:
        pair_tags[key].add(pair)
        reasons[r["source_frame"]].add(pair)

for tid in sorted(TARGET_IDS,key=sort_id):
    rows = tracks[tid]
    n = min(MAX_SAMPLES_PER_TRACK,len(rows))
    idxs = sorted(set(round(i*(len(rows)-1)/max(1,n-1)) for i in range(n)))
    for i in idxs: add_rec(rows[i], "track_sample_"+tid)

pair_info = []
for i,c in enumerate(candidates,1):
    a,b = str(c.get("earlier_track_id","")),str(c.get("later_track_id",""))
    if a not in tracks or b not in tracks: continue
    pair = f"candidate_{i}"
    ar,br = tracks[a],tracks[b]
    for r in ar[-2:]: add_rec(r,pair+"_earlier_endpoint",pair)
    for r in br[:2]: add_rec(r,pair+"_later_endpoint",pair)
    pair_info.append({
        "candidate_id":pair,"earlier_track_id":a,"later_track_id":b,
        "earlier_last_processed_frame":ar[-1]["processed_frame"],
        "later_first_processed_frame":br[0]["processed_frame"],
        "earlier_last_source_frame":ar[-1]["source_frame"],
        "later_first_source_frame":br[0]["source_frame"],
        "reported_processed_frame_gap":c.get("processed_frame_gap",""),
        "reported_time_gap_sec":c.get("time_gap_sec",""),
        "reported_bbox_iou":c.get("endpoint_bbox_iou",""),
        "reported_center_distance":c.get("normalized_center_distance","")
    })

# Group target crops by source frame.
by_source = defaultdict(list)
for r in selected.values(): by_source[r["source_frame"]].append(r)

# ------------------------------- OPEN VIDEO -----------------------------------
video, archive, member = find_video()
cap = cv2.VideoCapture(str(video))
if not cap.isOpened(): raise RuntimeError("OpenCV cannot open "+str(video))
W,H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = fv(cap.get(cv2.CAP_PROP_FPS),0.0)
NFR = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if W<=0 or H<=0: raise RuntimeError("Invalid video dimensions.")

colors = {"21":(0,220,0),"46":(0,180,255),"29":(255,120,0),"31":(220,0,220)}

def pxbox(box):
    x1,y1,x2,y2 = box
    if max(abs(v) for v in box)<=1.5:
        x1,x2=x1*W,x2*W; y1,y2=y1*H,y2*H
    x1=max(0,min(W-1,int(x1))); x2=max(0,min(W-1,int(x2)))
    y1=max(0,min(H-1,int(y1))); y2=max(0,min(H-1,int(y2)))
    return (x1,y1,x2,y2) if x2>x1 and y2>y1 else None

def draw_label(im,text,x,y,color):
    font=cv2.FONT_HERSHEY_SIMPLEX; scale=.62; thick=2
    (tw,th),base=cv2.getTextSize(text,font,scale,thick)
    y=max(th+8,y)
    cv2.rectangle(im,(x,y-th-7),(x+tw+8,y+base),color,-1)
    cv2.putText(im,text,(x+4,y-3),font,scale,(0,0,0),thick,cv2.LINE_AA)

def make_expanded_crop(frame,box):
    b=pxbox(box)
    if not b:return None
    x1,y1,x2,y2=b; bw=x2-x1; bh=y2-y1
    padx=max((MIN_CROP_W-bw)/2,bw*CONTEXT_PADDING)
    pady=max((MIN_CROP_H-bh)/2,bh*CONTEXT_PADDING)
    padx=min(padx,max(0,(MAX_CROP_W-bw)/2))
    pady=min(pady,max(0,(MAX_CROP_H-bh)/2))
    ax=max(0,int(x1-padx)); ay=max(0,int(y1-pady))
    bx=min(W,int(x2+padx)); by=min(H,int(y2+pady))
    crop=frame[ay:by,ax:bx].copy()
    cv2.rectangle(crop,(x1-ax,y1-ay),(x2-ax,y2-ay),(0,255,0),2)
    return crop

full_index=[]; crop_index=[]; failed=[]
log("="*72)
log("PRESENCEIQ V11.2.4 | CONTEXT-AWARE VERIFICATION")
log("Video:",video,"|",W,"x",H,"| FPS:",FPS,"| frames:",NFR)
log("Selected detections:",len(selected),"| unique frames:",len(by_source))
log("Candidate pairs:",len(pair_info))
log("="*72)

for sf in sorted(by_source):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(sf))
    ok,frame=cap.read()
    if not ok or frame is None:
        failed.append(sf); continue

    pfs=sorted({r["processed_frame"] for r in by_source[sf]})
    # Draw all track boxes from the selected V10 processed frame(s).
    seen=set()
    for pf in pfs:
        for d in all_by_pf.get(pf,[]):
            k=(d["track_id"],pf)
            if k in seen or not d["box"]: continue
            seen.add(k); b=pxbox(d["box"])
            if not b: continue
            tid=d["track_id"]; col=colors.get(tid,(145,165,180))
            cv2.rectangle(frame,(b[0],b[1]),(b[2],b[3]),col,3 if tid in TARGET_IDS else 1)
            draw_label(frame,f"ID {tid} {d['confidence']:.2f}",b[0],max(24,b[1]),col)

    tslist=[r["timestamp_sec"] for r in by_source[sf] if r["timestamp_sec"] is not None]
    ts=min(tslist) if tslist else (sf/FPS if FPS else 0)
    ids=",".join(sorted(target_ids_by_frame[sf],key=sort_id))
    cv2.rectangle(frame,(0,0),(W,42),(25,25,25),-1)
    cv2.putText(frame,f"V11.2.4 | frame {sf} | {ts:.2f}s | target IDs {ids}",
                (10,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)

    full_path=FULL_DIR/f"frame_{sf:09d}.jpg"
    if FORCE_REBUILD or not full_path.exists():
        cv2.imwrite(str(full_path),frame,[int(cv2.IMWRITE_JPEG_QUALITY),88])
    full_index.append({
        "source_frame":sf,"timestamp_sec":round(ts,4),
        "target_track_ids":ids,"reason_codes":"|".join(sorted(reasons[sf])),
        "image_path":str(full_path)
    })

    for r in by_source[sf]:
        tid=r["track_id"]
        crop_path=CROP_DIR/f"track_{tid}"/f"ID{tid}_pf{r['processed_frame']:06d}_sf{sf:09d}.jpg"
        crop_path.parent.mkdir(parents=True,exist_ok=True)
        status="REUSED"
        if FORCE_REBUILD or not crop_path.exists():
            crop=make_expanded_crop(frame,r["box"])
            if crop is None or crop.size==0: continue
            cv2.rectangle(crop,(0,0),(crop.shape[1],29),(30,30,30),-1)
            cv2.putText(crop,f"ID {tid} | conf {r['confidence']:.2f} | frame {sf}",
                        (5,20),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            cv2.imwrite(str(crop_path),crop,[int(cv2.IMWRITE_JPEG_QUALITY),90])
            status="RENDERED"
        crop_index.append({
            "track_id":tid,"processed_frame":r["processed_frame"],
            "source_frame":sf,"timestamp_sec":r["timestamp_sec"],
            "class_id":r["class_id"],"class_name":r["class_name"],
            "confidence":round(r["confidence"],5),
            "candidate_pairs":"|".join(sorted(pair_tags[(tid,r["processed_frame"])])),
            "image_path":str(crop_path),"render_status":status,
            "manual_visual_class":"","person_visible":"",
            "occlusion_level":"","same_person_judgment":"","reviewer_notes":""
        })

cap.release()

# ------------------------------- CONTACT SHEETS --------------------------------
def contact_sheet(items,path,columns=4,thumb_w=420):
    valid=[]
    for r in items:
        p=Path(r["image_path"])
        if not p.is_file():continue
        try:
            im=Image.open(p).convert("RGB")
            h=max(1,int(im.height*thumb_w/im.width))
            im=im.resize((thumb_w,h),Image.Resampling.LANCZOS)
            valid.append((im,r))
        except Exception: pass
    if not valid:return False
    label_h=48; cell_h=max(im.height for im,_ in valid)+label_h
    rows=math.ceil(len(valid)/columns)
    sheet=Image.new("RGB",(columns*thumb_w,rows*cell_h),(245,245,245))
    draw=ImageDraw.Draw(sheet)
    for i,(im,r) in enumerate(valid):
        x=(i%columns)*thumb_w; y=(i//columns)*cell_h
        sheet.paste(im,(x,y+label_h))
        draw.text((x+4,y+3),
            f"ID {r.get('track_id',r.get('target_track_ids',''))} | frame {r.get('source_frame','')}",
            fill="black")
        draw.text((x+4,y+23),
            f"t={r.get('timestamp_sec','')} | conf={r.get('confidence','')} | {r.get('candidate_pairs',r.get('reason_codes',''))[:42]}",
            fill="black")
    path.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(path,quality=88)
    return True

full_sheet=OUT/"v11_2_4_full_frame_contact_sheet.jpg"
crop_sheet=OUT/"v11_2_4_expanded_context_contact_sheet.jpg"
full_ok=contact_sheet(full_index,full_sheet,4,480)
crop_ok=contact_sheet(crop_index,crop_sheet,4,360)

track_sheets={}
for tid in sorted(TARGET_IDS,key=sort_id):
    rows=[r for r in crop_index if r["track_id"]==tid]
    p=OUT/f"v11_2_4_track_{tid}_contact_sheet.jpg"
    track_sheets[tid]=contact_sheet(rows,p,3,360)

candidate_sheets={}
for pair in pair_info:
    pid=pair["candidate_id"]
    a,b=pair["earlier_track_id"],pair["later_track_id"]
    pair_crops=[r for r in crop_index if pid in r["candidate_pairs"].split("|")]
    sources={r["source_frame"] for r in pair_crops}
    pair_full=[r for r in full_index if r["source_frame"] in sources]
    combined=[]
    for r in pair_full:
        combined.append({
            "track_id":"FULL FRAME "+a+"/"+b,"source_frame":r["source_frame"],
            "timestamp_sec":r["timestamp_sec"],"confidence":"context",
            "candidate_pairs":pid,"image_path":r["image_path"]
        })
    for r in pair_crops:
        combined.append({
            "track_id":"CROP "+r["track_id"],"source_frame":r["source_frame"],
            "timestamp_sec":r["timestamp_sec"],"confidence":r["confidence"],
            "candidate_pairs":pid,"image_path":r["image_path"]
        })
    p=OUT/f"v11_2_4_{pid}_transition_contact_sheet.jpg"
    candidate_sheets[pid]=contact_sheet(combined,p,3,420)

# ------------------------------- REVIEW CSVs -----------------------------------
manual_crop=[]
for r in crop_index:
    manual_crop.append({
        "track_id":r["track_id"],"processed_frame":r["processed_frame"],
        "source_frame":r["source_frame"],"timestamp_sec":r["timestamp_sec"],
        "class_id":r["class_id"],"class_name":r["class_name"],
        "confidence":r["confidence"],"candidate_pairs":r["candidate_pairs"],
        "image_path":r["image_path"],"manual_visual_class":"",
        "person_visible":"","occlusion_level":"",
        "same_person_judgment":"","reviewer_notes":""
    })
manual_pair=[]
for p in pair_info:
    manual_pair.append({
        **p,"visual_continuity":"","same_person_judgment":"",
        "occlusion_or_exit_reentry":"","manual_confidence_0_100":"",
        "reviewer_notes":"",
        "warning":"Do not merge IDs based only on proximity or appearance."
    })

write_csv(OUT/"v11_2_4_manual_crop_review.csv",manual_crop)
write_csv(OUT/"v11_2_4_manual_pair_review.csv",manual_pair)
write_csv(OUT/"v11_2_4_full_frame_index.csv",full_index)
write_csv(OUT/"v11_2_4_crop_index.csv",crop_index)

track_summary=[]
for tid in sorted(TARGET_IDS,key=sort_id):
    rs=tracks[tid]; cs=[r["confidence"] for r in rs]
    dist=Counter((r["class_id"],r["class_name"]) for r in rs)
    track_summary.append({
        "track_id":tid,"detections":len(rs),
        "expanded_crops":sum(r["track_id"]==tid for r in crop_index),
        "class_distribution":{f"{a}:{b}":n for (a,b),n in dist.items()},
        "mean_confidence":round(sum(cs)/len(cs),5) if cs else None
    })

summary={
    "version":"V11.2.4","status":"completed" if full_index and crop_index else "incomplete",
    "generated_utc":datetime.now(timezone.utc).isoformat(),
    "source_video":str(video),"video_properties":{"width":W,"height":H,"fps":FPS,"frames":NFR},
    "target_track_ids":sorted(TARGET_IDS,key=sort_id),
    "track_summary":track_summary,"candidate_pairs":pair_info,
    "selected_target_detections":len(selected),"unique_source_frames":len(by_source),
    "full_frames_created":len(full_index),"expanded_crops_created":len(crop_index),
    "failed_source_frames":failed,
    "contact_sheets":{"full_frames":full_ok,"expanded_crops":crop_ok,
                      "per_track":track_sheets,"candidate_transitions":candidate_sheets},
    "identity_verification":False,"automatic_id_merging":False,"attendance_decision":False,
    "limitations":[
        "Expanded context supports manual review but does not establish identity.",
        "No face recognition or biometric matching is performed.",
        "The V10 sampled observations cover only part of the source video, not the full 21-minute recording.",
        "Source frame indices are assumed to be zero-based OpenCV frame indices."
    ]
}
write_json(OUT/"v11_2_4_context_verification_summary.json",summary)

# ------------------------------- ZIP / DISPLAY --------------------------------
zip_path=OUT/"PresenceIQ_V11_2_4_Context_Verification.zip"
if zip_path.exists():zip_path.unlink()
with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and p!=zip_path:
            z.write(p,p.relative_to(OUT))

log("\n"+"="*72)
log("PRESENCEIQ V11.2.4 | COMPLETE")
log("Tracks:",sorted(TARGET_IDS,key=sort_id))
log("Candidate pairs:",len(pair_info))
log("Full frames:",len(full_index),"| Expanded crops:",len(crop_index))
log("Failed frames:",len(failed))
log("Full-frame sheet:",full_sheet if full_ok else "not created")
log("Expanded-crop sheet:",crop_sheet if crop_ok else "not created")
for pid,ok in candidate_sheets.items():log(pid,"transition sheet:",ok)
log("Manual pair review:",OUT/"v11_2_4_manual_pair_review.csv")
log("Summary:",OUT/"v11_2_4_context_verification_summary.json")
log("ZIP:",zip_path)
log("No identity verification, ID merging or attendance decision.")
log("="*72)

for pid in candidate_sheets:
    p=OUT/f"v11_2_4_{pid}_transition_contact_sheet.jpg"
    if p.exists():
        print("\nVISUAL REVIEW:",pid)
        display(DisplayImage(filename=str(p)))

files.download(str(zip_path))
