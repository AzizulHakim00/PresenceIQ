# =============================================================================
# PRESENCEIQ V11.4.1 | TARGETED ANNOTATION ERROR AUDIT
# One Google Colab cell | CPU only | No inference | No training | Low-RAM
# Compare W1 CVAT ground truth vs existing V11.3 person detections, with visual
# evidence for GT 13/14/15/16/18/22 and the ID 16/17 overlap case.
# =============================================================================

# ----------------------------- EDITABLE SETTINGS ------------------------------
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS')
TARGET_GT_IDS = [13, 14, 15, 16, 17, 18, 22]
REVIEW_FRAMES = [0, 10, 11, 12, 13, 14, 20, 30, 40, 49]
IOU_EVAL_THRESHOLD = 0.50
TOP_CANDIDATES = 3
CONTEXT_SCALE = 4.0     # Larger crop than ground-truth box for scene context
CONTEXT_MIN_WIDTH = 440
CONTEXT_MIN_HEIGHT = 330
CONTEXT_MAX_WIDTH = 1040
CONTEXT_MAX_HEIGHT = 760
MAX_CONTACT_SHEET_WIDTH = 460
DOWNLOAD_RESULTS = True
# Optional: use exact CVAT ZIP after re-exporting revised annotations.
CVAT_ZIP_OVERRIDE = ''
# ------------------------------------------------------------------------------

from google.colab import drive, files
drive.mount('/content/drive', force_remount=False)

import csv, json, math, hashlib, zipfile, time, shutil
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter
from datetime import datetime, timezone
import cv2
from PIL import Image, ImageDraw

BENCH = ROOT / 'reports/v11_3_1_manual_tracking_benchmark'
QA_PREV = ROOT / 'reports/v11_3_2_ground_truth_visual_qa'
EVAL_PREV = ROOT / 'reports/v11_4_w1_tracking_evaluation'
OUT = ROOT / 'reports/v11_4_1_targeted_annotation_error_audit'

XML_PATH = QA_PREV / 'annotations.xml'
VIDEO_PATH = BENCH / 'annotation_videos/W1_annotation_clip.mp4'
MANIFEST_PATH = BENCH / 'frame_manifest.csv'
PRED_PATH = BENCH / 'v11_3_predictions_for_benchmark.csv'
EVAL_SUMMARY_PATH = EVAL_PREV / 'v11_4_w1_evaluation_summary.json'
GT_IMAGE_DIR = OUT / 'gt_vs_prediction_panels'
OVERVIEW_DIR = OUT / 'frame_overviews'
SHEET_DIR = OUT / 'contact_sheets'
for d in (OUT, GT_IMAGE_DIR, OVERVIEW_DIR, SHEET_DIR):
    d.mkdir(parents=True, exist_ok=True)

if CVAT_ZIP_OVERRIDE:
    override = Path(CVAT_ZIP_OVERRIDE)
    if not override.is_file():
        raise FileNotFoundError('CVAT_ZIP_OVERRIDE not found: '+str(override))
    if not zipfile.is_zipfile(override):
        raise ValueError('CVAT_ZIP_OVERRIDE is not a valid ZIP.')
    with zipfile.ZipFile(override) as z:
        entries = [x for x in z.namelist() if x.lower().endswith('annotations.xml')]
        if len(entries) != 1:
            raise ValueError('Expected exactly one annotations.xml in the CVAT ZIP.')
        xml_bytes = z.read(entries[0])
    xml_origin = str(override)
else:
    if not XML_PATH.is_file():
        raise FileNotFoundError('Missing saved CVAT annotations: '+str(XML_PATH))
    xml_bytes = XML_PATH.read_bytes()
    xml_origin = str(XML_PATH)

for path in (VIDEO_PATH, MANIFEST_PATH, PRED_PATH):
    if not path.is_file():
        raise FileNotFoundError('Missing V11.3 benchmark input: '+str(path))


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

def file_sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def read_rows(p):
    with open(p, 'r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save_rows(p, rows, fields):
    tmp = Path(str(p)+'.partial')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)

def save_json(p, obj):
    tmp = Path(str(p)+'.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(p)

def iou(a, b):
    x1 = max(a[0],b[0]); y1 = max(a[1],b[1])
    x2 = min(a[2],b[2]); y2 = min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    area_a = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(1e-9, area_a+area_b-inter)

def box_center(b):
    return (b[0]+b[2])/2, (b[1]+b[3])/2

def bbox_int(b, w, h):
    return (max(0,min(w-1,round(b[0]))),max(0,min(h-1,round(b[1]))),
            max(0,min(w-1,round(b[2]))),max(0,min(h-1,round(b[3]))))

def marker(img, text, x, y, color):
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56 if w>800 else 0.46
    tw, th = cv2.getTextSize(text,font,scale,1)[0]
    left = max(0,min(w-tw-8,x))
    top = max(0,min(h-th-11,y-th-9))
    cv2.rectangle(img,(left,top),(left+tw+7,top+th+9),color,-1)
    cv2.putText(img,text,(left+3,top+th+3),font,scale,(255,255,255),1,cv2.LINE_AA)

GT_COLOR = (75,195,70)       # Green BGR
PRED_COLOR = (60,65,245)     # Red BGR
OTHER_COLOR = (255,165,80)   # Orange BGR

start_time = time.time()
xml_root = ET.fromstring(xml_bytes)
manifest = [r for r in read_rows(MANIFEST_PATH) if r.get('window_id','W1')=='W1']
if len(manifest) != 50:
    raise RuntimeError(f'Expected 50 W1 frames in manifest, found {len(manifest)}')

frame_map = {}
for r in manifest:
    lf = int(float(r['clip_frame_index'])) - 1
    if lf in frame_map:
        raise RuntimeError('Duplicate W1 clip index: '+str(lf))
    frame_map[lf] = int(float(r['source_frame']))
if set(frame_map) != set(range(50)):
    raise RuntimeError('W1 manifest indexes are not exactly 0 through 49.')

# Parse the actual CVAT for-video XML, preserving outside and keyframe flags.
gt_by_frame = defaultdict(dict)
track_meta = defaultdict(list)
for track in xml_root.findall('.//track'):
    if track.get('label') != 'person':
        continue
    tid = int(track.get('id'))
    for b in track.findall('box'):
        lf = int(b.get('frame'))
        if not 0 <= lf < 50:
            continue
        item = {
            'gt_id': tid,'frame':lf,'box':[
                float(b.get('xtl')), float(b.get('ytl')),
                float(b.get('xbr')),float(b.get('ybr'))],
            'outside':int(b.get('outside','0')),
            'occluded':int(b.get('occluded','0')),
            'keyframe':int(b.get('keyframe','0'))
        }
        track_meta[tid].append(item)
        if not item['outside']:
            gt_by_frame[lf][tid] = item

missing_ids = [i for i in TARGET_GT_IDS if i not in track_meta]
if missing_ids:
    raise ValueError('Required GT track IDs absent in this XML: '+str(missing_ids))

pred_by_frame = defaultdict(list)
all_pred_rows = read_rows(PRED_PATH)
for r in all_pred_rows:
    if r.get('window_id') != 'W1':
        continue
    local = int(float(r['clip_frame_index']))-1
    source = int(float(r['source_frame']))
    if local not in frame_map or source != frame_map[local]:
        raise RuntimeError(f'Frame mapping mismatch at prediction row: {local} / {source}')
    box = [float(r[k]) for k in ('x1','y1','x2','y2')]
    pred_by_frame[local].append({
        'track_id':str(r['v11_3_chunk_track_id']),
        'confidence':float(r['confidence']),
        'box':box,
        'class_name':str(r.get('class_name','person')),
    })

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise RuntimeError('Could not read W1 annotation video: '+str(VIDEO_PATH))
fps = float(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if nframes < 50 or min(w,h) <= 0:
    cap.release(); raise RuntimeError('W1 video frame count/dimensions invalid')
for tid in TARGET_GT_IDS:
    for b in track_meta[tid]:
        bb = b['box']
        if bb[0]<0 or bb[1]<0 or bb[2]>w or bb[3]>h or bb[2]<=bb[0] or bb[3]<=bb[1]:
            cap.release(); raise RuntimeError(f'Invalid GT box ID {tid} frame {b["frame"]}')

baseline = {}
if EVAL_SUMMARY_PATH.is_file():
    baseline = json.loads(EVAL_SUMMARY_PATH.read_text(encoding='utf-8'))
sha_checks = {}
for desc, actual, expected in (
    ('annotations.xml',sha256_bytes(xml_bytes),baseline.get('inputs',{}).get('cvat_xml_sha256')),
    ('frame_manifest.csv',file_sha256(MANIFEST_PATH),baseline.get('inputs',{}).get('manifest_sha256')),
    ('predictions.csv',file_sha256(PRED_PATH),baseline.get('inputs',{}).get('predictions_sha256')),
):
    sha_checks[desc] = {'actual':actual,'baseline':expected,
                        'matches_baseline':None if expected is None else actual==expected}

print('='*82)
print('PRESENCEIQ V11.4.1 | TARGETED ANNOTATION ERROR AUDIT')
print('Video:',VIDEO_PATH, '|',w,'x',h,'|',fps,'FPS')
print('CVAT XML:',xml_origin)
print('GT IDs:',TARGET_GT_IDS)
print('Review frames:',REVIEW_FRAMES)
print('W1 prediction rows:',sum(len(x) for x in pred_by_frame.values()))
print('Source hash match:', {k:v['matches_baseline'] for k,v in sha_checks.items()})
print('Output:',OUT)
print('='*82)

# Independent nearest-box review: this is NOT the TrackEval one-to-one assignment.
detail_rows = []
track_details = defaultdict(dict)
for lf in range(50):
    predictions = pred_by_frame[lf]
    for tid in TARGET_GT_IDS:
        gt = gt_by_frame[lf].get(tid)
        if gt is None:
            continue
        g = gt['box']
        scored = []
        for p in predictions:
            score = iou(g,p['box'])
            gcx,gcy = box_center(g)
            pcx,pcy = box_center(p['box'])
            dist = math.hypot(pcx-gcx,pcy-gcy)
            scored.append((score, -dist, p))
        scored.sort(key=lambda x:(x[0],x[1]),reverse=True)
        best = scored[0][2] if scored else None
        biou = scored[0][0] if scored else 0
        gcx,gcy = box_center(g)
        if best:
            pcx,pcy = box_center(best['box'])
            dx,dy = pcx-gcx,pcy-gcy
        else:
            dx=dy=float('nan')
        row = {
            'gt_id':tid, 'local_frame':lf, 'source_frame':frame_map[lf],
            'gt_keyframe':gt['keyframe'],'gt_occluded':gt['occluded'],
            'gt_x1':round(g[0],2),'gt_y1':round(g[1],2),
            'gt_x2':round(g[2],2),'gt_y2':round(g[3],2),
            'gt_width':round(g[2]-g[0],2),'gt_height':round(g[3]-g[1],2),
            'best_pred_id':best['track_id'] if best else '',
            'best_pred_confidence':round(best['confidence'],5) if best else '',
            'best_iou':round(biou,6),
            'nearest_iou_passes_0_50':int(biou >= IOU_EVAL_THRESHOLD),
            'center_offset_x_px':round(dx,2) if best else '',
            'center_offset_y_px':round(dy,2) if best else '',
            'best_pred_box':json.dumps([round(v,2) for v in best['box']]) if best else '',
            'top_pred_candidates':json.dumps([{
                'id':p['track_id'],'iou':round(sc,5),
                'confidence':round(p['confidence'],4)}
                for sc,_,p in scored[:TOP_CANDIDATES]]),
            'assignment_note':'Nearest IoU candidate; not an identity match or TrackEval assignment'
        }
        detail_rows.append(row)
        track_details[tid][lf] = (row,scored)

# Review focus frames for IDs 16 and 17: evaluate GT-to-GT overlap.
overlap_rows = []
for lf in range(50):
    a,b = gt_by_frame[lf].get(16), gt_by_frame[lf].get(17)
    if a and b:
        val = iou(a['box'],b['box'])
        if val >= 0.30 or lf in (11,12,13,14):
            overlap_rows.append({
                'local_frame':lf, 'source_frame':frame_map[lf],
                'gt_16_17_iou':round(val,6),
                'is_high_overlap_0_50':int(val>=0.50),
                'manual_resolution':'PENDING',
                'review_question':'Are these two separate people with independently correct boxes?'
            })

# ------------------------------- RENDER VISUALS -------------------------------
# One clean original source frame at a time; create overlays on copies only.
def context_bounds(box):
    cx,cy = box_center(box)
    bw = max(CONTEXT_MIN_WIDTH,min(CONTEXT_MAX_WIDTH,(box[2]-box[0])*CONTEXT_SCALE))
    bh = max(CONTEXT_MIN_HEIGHT,min(CONTEXT_MAX_HEIGHT,(box[3]-box[1])*CONTEXT_SCALE))
    left = int(round(cx-bw/2)); top = int(round(cy-bh/2))
    left = max(0,min(w-int(bw),left)); top = max(0,min(h-int(bh),top))
    return left,top,min(w,left+int(bw)),min(h,top+int(bh))

def annotate_crop(original, left, top, boxes, gt_record=None):
    # Boxes is [(label, bbox, color), ...].
    overlay = original.copy()
    ch,cw = overlay.shape[:2]
    for label,bb,color in boxes:
        x1,y1,x2,y2 = [int(round(v)) for v in bb]
        x1 -= left; y1 -= top; x2 -= left; y2 -= top
        x1 = max(0,min(cw-1,x1)); y1 = max(0,min(ch-1,y1))
        x2 = max(0,min(cw-1,x2)); y2 = max(0,min(ch-1,y2))
        if x2<=x1 or y2<=y1:
            continue
        cv2.rectangle(overlay,(x1,y1),(x2,y2),color,2)
        marker(overlay,label,x1,y1,color)
    return overlay

def two_panel(original, annotated, title1, title2):
    # Resize each panel to an equal fixed size, save as one JPEG for comparison.
    cw,ch = 560,385
    a = cv2.resize(original,(cw,ch),interpolation=cv2.INTER_AREA)
    b = cv2.resize(annotated,(cw,ch),interpolation=cv2.INTER_AREA)
    canvas = cv2.copyMakeBorder(cv2.hconcat([a,b]),40,0,0,0,cv2.BORDER_CONSTANT,
                                 value=(248,248,248))
    cv2.putText(canvas,title1[:78],(8,25),cv2.FONT_HERSHEY_SIMPLEX,
                0.58,(25,25,25),1,cv2.LINE_AA)
    cv2.putText(canvas,title2[:78],(cw+8,25),cv2.FONT_HERSHEY_SIMPLEX,
                0.58,(25,25,25),1,cv2.LINE_AA)
    return canvas

rendered = defaultdict(list)
overview_frames = []
for lf in range(50):
    ok,frame = cap.read()
    if not ok:
        cap.release(); raise RuntimeError('W1 source-video decoding failed at frame '+str(lf))
    if lf not in REVIEW_FRAMES:
        continue

    # Combined full-frame overlay: all seven reviewed GT boxes, predictions
    # selected by their best IoU for those IDs, and explanatory text.
    full = frame.copy()
    for tid in TARGET_GT_IDS:
        gt = gt_by_frame[lf].get(tid)
        if not gt:
            continue
        best_row, scored = track_details[tid][lf]
        g = bbox_int(gt['box'],w,h)
        cv2.rectangle(full,g[:2],g[2:],GT_COLOR,2)
        marker(full,f'GT {tid}',g[0],g[1],GT_COLOR)
        if scored and scored[0][0] > 0.0:
            p = scored[0][2];pb = bbox_int(p['box'],w,h)
            cv2.rectangle(full,pb[:2],pb[2:],PRED_COLOR,1)
    cv2.rectangle(full,(0,0),(w,40),(30,30,30),-1)
    cv2.putText(full,
        f'W1 frame {lf:02d} / source {frame_map[lf]} | GREEN=GT RED=nearest prediction',
        (10,27),cv2.FONT_HERSHEY_SIMPLEX,0.75,(255,255,255),2,cv2.LINE_AA)
    path_full = OVERVIEW_DIR / f'frame_{lf:02d}_all_priority_boxes.jpg'
    cv2.imwrite(str(path_full),full,[int(cv2.IMWRITE_JPEG_QUALITY),90])
    overview_frames.append({'frame':lf,'path':str(path_full)})

    for tid in TARGET_GT_IDS:
        gt = gt_by_frame[lf].get(tid)
        if not gt:
            continue
        current_row, candidates = track_details[tid][lf]
        bb = gt['box']; left,top,right,bottom = context_bounds(bb)
        clean_crop = frame[top:bottom,left:right].copy()
        if clean_crop.size == 0:
            continue
        to_draw = [(f'GT {tid}',bb,GT_COLOR)]
        # Draw up to 3 nearest-IoU predictions, excluding zero IoU candidates.
        for rank, (score, _, p) in enumerate(candidates[:TOP_CANDIDATES]):
            if score <= 0:
                continue
            to_draw.append((f'Pred {p["track_id"]} IoU={score:.2f}',p['box'],
                           PRED_COLOR if rank==0 else OTHER_COLOR))
        # For the 16/17 overlap, show both GT rectangles together for context.
        if tid in (16,17) and lf in (11,12,13,14):
            other = 17 if tid==16 else 16
            if other in gt_by_frame[lf]:
                to_draw.append((f'Other GT {other}',gt_by_frame[lf][other]['box'],OTHER_COLOR))
        annotated = annotate_crop(clean_crop,left,top,to_draw)
        panel = two_panel(clean_crop,annotated,
                          f'GT {tid} frame {lf:02d} | ORIGINAL (no overlays)',
                          f'GT=green; pred=red | best IoU={current_row["best_iou"]:.3f}')
        target_dir = GT_IMAGE_DIR / f'gt_{tid:02d}'
        target_dir.mkdir(parents=True, exist_ok=True)
        clean_path = target_dir / f'frame_{lf:02d}_clean.jpg'
        panel_path = target_dir / f'frame_{lf:02d}_comparison.jpg'
        cv2.imwrite(str(clean_path),clean_crop,[int(cv2.IMWRITE_JPEG_QUALITY),90])
        cv2.imwrite(str(panel_path),panel,[int(cv2.IMWRITE_JPEG_QUALITY),89])
        rendered[tid].append({
            'frame':lf, 'path':str(panel_path),'iou':current_row['best_iou'],
            'best_pred_id':current_row['best_pred_id']
        })

cap.release()

# Compact contact sheets per GT track.
def contact_sheet(entries, path, max_width=510, cols=2):
    if not entries:
        return None
    thumbs = []
    for r in entries:
        ip = Path(r['path'])
        if not ip.is_file():
            continue
        with Image.open(ip) as im0:
            im = im0.convert('RGB')
            th = max(1,round(im.height*max_width/im.width))
            im = im.resize((max_width,th),Image.Resampling.LANCZOS)
            thumbs.append((im,r))
    if not thumbs:
        return None
    label_h = 26
    cell_h = max(im.height for im,_ in thumbs)+label_h
    rows_n = math.ceil(len(thumbs)/cols)
    canvas = Image.new('RGB',(cols*max_width,rows_n*cell_h),(246,246,246))
    draw = ImageDraw.Draw(canvas)
    for i,(im,r) in enumerate(thumbs):
        x = (i%cols)*max_width
        y = (i//cols)*cell_h
        txt = f'frame {r["frame"]:02d}'
        if 'iou' in r:
            txt += f' | best IoU={r["iou"]:.3f} | {r["best_pred_id"]}'
        draw.text((x+6,y+4),txt,fill=(0,0,0))
        canvas.paste(im,(x,y+label_h))
    canvas.save(path,quality=88)
    return path

sheet_paths = []
for tid in TARGET_GT_IDS:
    path = SHEET_DIR / f'gt_{tid:02d}_comparison_sheet.jpg'
    if contact_sheet(rendered[tid],path,max_width=560,cols=2):
        sheet_paths.append(path)
overview_sheet = SHEET_DIR/'all_priority_frame_overviews.jpg'
if contact_sheet(overview_frames,overview_sheet,max_width=560,cols=2):
    sheet_paths.append(overview_sheet)

# ------------------------------- SUMMARY CSVs ---------------------------------
track_rows = []
for tid in TARGET_GT_IDS:
    all_r = [r for r,_ in track_details[tid].values()]
    scores = [float(r['best_iou']) for r in all_r]
    matches = sum(float(v) >= IOU_EVAL_THRESHOLD for v in scores)
    dominant_pred = Counter(r['best_pred_id'] for r in all_r if r['best_pred_id'])
    gt_records = track_meta[tid]
    geometries = {tuple(round(x,2) for x in r['box']) for r in gt_records if not r['outside']}
    track_rows.append({
        'gt_id':tid, 'visible_frames':len(all_r),
        'nearest_iou_above_0_5_frames':matches,
        'nearest_iou_coverage_percent':round(matches/max(1,len(all_r))*100,2),
        'mean_best_iou':round(sum(scores)/max(1,len(scores)),5),
        'min_best_iou':round(min(scores),5) if scores else '',
        'max_best_iou':round(max(scores),5) if scores else '',
        'keyframe_count':sum(r['keyframe'] for r in gt_records),
        'unique_gt_box_geometries':len(geometries),
        'most_frequent_nearest_prediction':dominant_pred.most_common(1)[0][0] if dominant_pred else '',
        'most_frequent_nearest_prediction_frames':dominant_pred.most_common(1)[0][1] if dominant_pred else 0,
        'manual_validation':'PENDING',
        'important':'Nearest-IoU association is not a person identity or TrackEval match'
    })

review_rows = []
for tid in TARGET_GT_IDS:
    for r in rendered[tid]:
        review_rows.append({
            'gt_id':tid,'local_frame':r['frame'],'source_frame':frame_map[r['frame']],
            'best_pred_id':r['best_pred_id'],'best_iou':r['iou'],
            'comparison_image':str(Path(r['path']).relative_to(OUT)),
            'gt_person_correct':'',
            'gt_bbox_correct':'',
            'prediction_valid_or_false_positive':'',
            'gt_correction_needed':'',
            'occlusion_or_overlap_notes':'',
            'reviewer_notes':'',
        })

track_fields = list(track_rows[0].keys())
detail_fields = list(detail_rows[0].keys())
review_fields = list(review_rows[0].keys())
overlap_fields = [
    'local_frame','source_frame','gt_16_17_iou','is_high_overlap_0_50',
    'manual_resolution','review_question'
]
save_rows(OUT/'v11_4_1_target_track_summary.csv',track_rows,track_fields)
save_rows(OUT/'v11_4_1_all_50_frame_best_iou_diagnostics.csv',detail_rows,detail_fields)
save_rows(OUT/'v11_4_1_manual_review_template.csv',review_rows,review_fields)
save_rows(OUT/'v11_4_1_gt_16_17_overlap_review.csv',overlap_rows,overlap_fields)

# Deliver reviewer guidance. Never silently edit original annotations.
guidance = '''PRESENCEIQ V11.4.1 — REVIEW INSTRUCTIONS

Scope: W1 only. These are targeted diagnostic images, NOT revised ground truth.
Priority tracks: GT 13, 14, 15, 16, 18, 22; GT 17 for overlap with GT 16.

1. Open contact_sheets/gt_XX_comparison_sheet.jpg.
2. Left panel shows the ORIGINAL video pixels, free from annotation overlays.
3. Right panel overlays the CVAT ground-truth box in GREEN and the nearest
   V11.3 ByteTrack prediction in RED; additional candidates are orange.
4. IoU is a spatial similarity score, NOT proof of human identity.
5. Decide whether the CVAT box is correct based only on the visible person.
   Do not move the ground-truth box simply to improve agreement with a model.
6. For the overlap: inspect GT 16 and 17 at frames 11-14; do they represent
   two people, accidental duplication, or an ambiguous/occluded appearance?
7. If corrections are justified, edit them in CVAT, save, and export a NEW
   CVAT for video 1.1 ZIP. Retain the old ZIP as the unaltered baseline.
8. Fill v11_4_1_manual_review_template.csv to record decisions.
9. Re-run V11.3.2 and V11.4 with the revised CVAT XML, using the SAME
   predictions, source-frame mapping, and evaluation settings.
10. Do not claim HOTA/IDF1/MOTA improved from this audit. The audit does not
    re-run TrackEval; it only creates evidence for manual correction.

Known limitations:
- Nearest-IoU matches are not TrackEval's globally consistent associations.
- GT boxes can represent visible body portions under occlusion.
- A fixed box for a stationary person is not necessarily an error.
- TrackEval's 3 ID switches and 8 fragmentations remain provisional until QA.
- W1 is a small validation sample, not independent held-out test evidence.
'''
(OUT/'REVIEW_INSTRUCTIONS.txt').write_text(guidance,encoding='utf-8')

summary = {
    'project':'PresenceIQ','version':'V11.4.1','status':'EVIDENCE_GENERATED_MANUAL_QA_PENDING',
    'generated_utc':datetime.now(timezone.utc).isoformat(),
    'inputs':{'cvat_xml':xml_origin,'annotation_video':str(VIDEO_PATH),
              'frame_manifest':str(MANIFEST_PATH),'predictions':str(PRED_PATH)},
    'sha256_checks_against_v11_4_baseline':sha_checks,
    'video':{'width':w,'height':h,'fps':fps,'frames':nframes},
    'target_gt_ids':TARGET_GT_IDS,
    'review_frames':REVIEW_FRAMES,
    'reported_v11_4_metrics':{
        'status':baseline.get('status'),'results_are_not_recomputed':True,
    },
    'diagnostics':{
        'total_target_frame_rows':len(detail_rows),
        'manual_review_images':len(review_rows),
        'gt_16_17_overlap_rows':len(overlap_rows),
        'track_summary':track_rows
    },
    'limitations':[
        'Nearest IoU candidate is not a verified identity match or TrackEval assignment.',
        'No original CVAT ground truth or V11.3 prediction is modified.',
        'No HOTA, IDF1, MOTA, ID-switch, or fragmentation metric is recomputed.',
        'Manual visual review and corrected CVAT export are necessary before re-evaluation.',
    ],
    'elapsed_seconds':round(time.time()-start_time,2)
}
save_json(OUT/'v11_4_1_targeted_qa_summary.json',summary)

# Produce a reproducible ZIP, excluding the original videos and CSV dataset.
zip_out = OUT/'PresenceIQ_V11_4_1_Targeted_Annotation_QA.zip'
tmp_zip = Path(str(zip_out)+'.partial')
tmp_zip.unlink(missing_ok=True)
with zipfile.ZipFile(tmp_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for path in OUT.rglob('*'):
        if path.is_file() and path not in (zip_out,tmp_zip) and not path.name.endswith('.partial'):
            z.write(path,arcname=str(path.relative_to(OUT)))
tmp_zip.replace(zip_out)

print('\n'+'='*82)
print('PRESENCEIQ V11.4.1 | TARGETED AUDIT COMPLETED')
print('Target GT IDs:',TARGET_GT_IDS)
print('W1 frames analyzed:',50,'| comparison images:',len(review_rows))
print('Overlap review rows:',len(overlap_rows))
for tr in track_rows:
    print('GT',tr['gt_id'],'| nearest-IoU >=0.50:',
          f"{tr['nearest_iou_above_0_5_frames']}/{tr['visible_frames']}",
          '| mean best IoU:',tr['mean_best_iou'])
print('Review:',OUT/'v11_4_1_manual_review_template.csv')
print('Summary:',OUT/'v11_4_1_targeted_qa_summary.json')
print('Results ZIP:',zip_out)
print('No annotations modified, no inference, no tracking metrics recomputed.')
print('='*82)
if DOWNLOAD_RESULTS:
    files.download(str(zip_out))
