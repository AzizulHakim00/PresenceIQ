# =============================================================================
# PRESENCEIQ V11.4 | W1 TRACKING GROUND-TRUTH EVALUATION
# One Colab cell | CPU only | no model loading, YOLO inference or retraining
# Uses CVAT W1 annotations + saved V11.3 predictions, via official TrackEval.
# =============================================================================

# ------------------------------ USER SETTINGS --------------------------------
PROJECT = '/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS'
IOU_THRESHOLD = 0.50                   # CLEAR / Identity IoU threshold
QA_APPROVAL = 'PENDING'                # 'PENDING' or 'CONFIRMED_AFTER_MANUAL_REVIEW'
                                        # Only set CONFIRMED if ID 16 & 17 and static boxes checked.
TRACK_EVAL_VERSION = '1.3.0'
DOWNLOAD_RESULTS = True
FORCE_REBUILD = True
# For nonstandard Drive locations, set these to the exact existing paths.
MANUAL_GROUND_TRUTH_XML = ''
MANUAL_MANIFEST_CSV = ''
MANUAL_PREDICTIONS_CSV = ''
# ------------------------------------------------------------------------------

from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
import os, sys, csv, json, math, hashlib, zipfile, subprocess, importlib, time
import xml.etree.ElementTree as ET

try:
    from google.colab import drive, files
    drive.mount('/content/drive', force_remount=False)
    RUNNING_IN_COLAB = True
except ImportError:
    # Local test support; Google Colab is used for the actual Drive workflow.
    RUNNING_IN_COLAB = False
    files = None

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(PROJECT)
QA_DIR = ROOT / 'reports/v11_3_2_ground_truth_visual_qa'
BENCH = ROOT / 'reports/v11_3_1_manual_tracking_benchmark'
OUT = ROOT / 'reports/v11_4_w1_tracking_evaluation'
OUT.mkdir(parents=True, exist_ok=True)

# Find source files: V11.3.2 audited ZIP content is preferred for ground truth.
GT_XML = Path(MANUAL_GROUND_TRUTH_XML) if MANUAL_GROUND_TRUTH_XML else QA_DIR / 'annotations.xml'
MANIFEST = Path(MANUAL_MANIFEST_CSV) if MANUAL_MANIFEST_CSV else BENCH / 'frame_manifest.csv'
PRED_CSV = Path(MANUAL_PREDICTIONS_CSV) if MANUAL_PREDICTIONS_CSV else BENCH / 'v11_3_predictions_for_benchmark.csv'

if not GT_XML.is_file() and (QA_DIR/'v11_3_2_summary.json').is_file():
    raise FileNotFoundError(f'V11.3.2 QA output exists but annotations.xml is missing: {GT_XML}')
if not GT_XML.is_file():
    raise FileNotFoundError(f'Ground truth XML not found: {GT_XML}. Run V11.3.2 or set MANUAL_GROUND_TRUTH_XML.')
if not MANIFEST.is_file():
    alternative = QA_DIR / 'supporting_files/frame_manifest.csv'
    if alternative.is_file(): MANIFEST = alternative
if not PRED_CSV.is_file():
    alternative = QA_DIR / 'supporting_files/v11_3_predictions_for_benchmark.csv'
    if alternative.is_file(): PRED_CSV = alternative
for p in (GT_XML, MANIFEST, PRED_CSV):
    if not p.is_file():
        raise FileNotFoundError(f'V11.4 missing source file: {p}')


def say(*items): print(*items, flush=True)


def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + '.partial')
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def write_json(path, value):
    temp = Path(str(path) + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def coords(row, names):
    vals = tuple(float(row[k]) for k in names)
    if not all(math.isfinite(v) for v in vals) or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError(f'Invalid box coordinates: {vals}')
    return vals


def overlaps(boxes1, boxes2):
    """Pairwise box IoU matrix, zero-sized axes allowed."""
    a = np.asarray(boxes1, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes2, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    area_i = np.maximum(0, ix2-ix1) * np.maximum(0, iy2-iy1)
    area_a = (a[:,2]-a[:,0]) * (a[:,3]-a[:,1])
    area_b = (b[:,2]-b[:,0]) * (b[:,3]-b[:,1])
    union = area_a[:,None] + area_b[None,:] - area_i
    return np.divide(area_i, union, out=np.zeros_like(area_i), where=union > 0)


say('='*79)
say('PRESENCEIQ V11.4 | W1 TRACKING GROUND-TRUTH EVALUATION')
say('Ground truth:', GT_XML)
say('Frame mapping:', MANIFEST)
say('Predictions:', PRED_CSV)
say('IoU threshold for CLEAR & Identity:', IOU_THRESHOLD)
say('QA approval:', QA_APPROVAL)
say('='*79)
start_time = time.time()

# ------------------------------ FRAME MAPPING --------------------------------
manifest_all = read_csv(MANIFEST)
w1_manifest = [r for r in manifest_all if r.get('window_id') == 'W1']
w1_manifest.sort(key=lambda r: int(r['clip_frame_index']))
if len(w1_manifest) != 50:
    raise RuntimeError(f'Expected 50 W1 frames in manifest, found {len(w1_manifest)}.')
for fidx, row in enumerate(w1_manifest):
    if int(row['clip_frame_index']) != fidx + 1 or row['frame_id'] != f'W1_F{fidx+1:03d}':
        raise RuntimeError('W1 frame indices/IDs are out of order. Refusing to compare misaligned frames.')
if len({int(r['source_frame']) for r in w1_manifest}) != 50:
    raise RuntimeError('Duplicate W1 source frames in manifest.')
frame_map = {int(r['clip_frame_index']) - 1: r for r in w1_manifest}
source_frames = {int(r['source_frame']) for r in w1_manifest}

# ------------------------------ READ CVAT XML ---------------------------------
root = ET.parse(GT_XML).getroot()
task_node = root.find('./meta/task')
if task_node is None or task_node.findtext('name') != 'PresenceIQ_W1_GroundTruth':
    raise RuntimeError('CVAT task-name mismatch. Expected PresenceIQ_W1_GroundTruth.')
if int(task_node.findtext('size', '-1')) != 50:
    raise RuntimeError('CVAT task does not contain exactly 50 frames.')
w = int(task_node.findtext('./original_size/width','0'))
h = int(task_node.findtext('./original_size/height','0'))
if w != 1920 or h != 1080:
    raise RuntimeError(f'Unexpected CVAT dimensions: {w}x{h}, expected 1920x1080.')

raw_gt = defaultdict(list)
per_track = defaultdict(list)
invalid_gt, duplicates_gt = [], []
for tr in root.findall('track'):
    if tr.get('label','') != 'person':
        raise RuntimeError(f'Non-person CVAT track label: {tr.get("label")}')
    raw_id = tr.get('id')
    if not raw_id or not raw_id.isdigit():
        raise RuntimeError(f'CVAT track ID not numeric: {raw_id}')
    for box in tr.findall('box'):
        frame = int(box.get('frame', '-1'))
        if frame not in range(50):
            raise RuntimeError(f'CVAT frame out of range: {frame}')
        b = coords(box.attrib, ('xtl','ytl','xbr','ybr'))
        if min(b[0],b[1]) < 0 or b[2] > w or b[3] > h:
            invalid_gt.append((raw_id,frame,'out_of_bounds'))
        record = {
            'track_id': raw_id, 'frame': frame, 'box': b,
            'outside': int(box.get('outside','0')),
            'occluded': int(box.get('occluded','0')),
            'keyframe': int(box.get('keyframe','0')),
        }
        per_track[raw_id].append(record)
        if record['outside'] == 0:
            raw_gt[frame].append(record)

if invalid_gt:
    raise RuntimeError(f'CVAT contains {len(invalid_gt)} out-of-image boxes. Fix and re-export first.')
for frame in range(50):
    ids = [r['track_id'] for r in raw_gt[frame]]
    if len(ids) != len(set(ids)):
        duplicates_gt.append(frame)
if duplicates_gt:
    raise RuntimeError(f'Duplicate GT track IDs in these frames: {duplicates_gt}')

# ------------------------------ READ PREDICTIONS -------------------------------
raw_preds = defaultdict(list)
pred_rows_total = 0
for r in read_csv(PRED_CSV):
    if r.get('window_id') != 'W1':
        continue
    local_frame = int(r['clip_frame_index']) - 1
    if not 0 <= local_frame < 50:
        raise RuntimeError(f'Out of range predicted frame: {local_frame}')
    expected_row = frame_map[local_frame]
    if int(r['source_frame']) != int(expected_row['source_frame']) or r['frame_id'] != expected_row['frame_id']:
        raise RuntimeError(f'Prediction/manifest misalignment at local frame {local_frame}')
    if str(r.get('class_id')) not in ('0','0.0') or str(r.get('class_name','')).lower() != 'person':
        raise RuntimeError('Unexpected non-person detection in W1 prediction CSV.')
    b = coords(r, ('x1','y1','x2','y2'))
    if b[0] < 0 or b[1] < 0 or b[2] > w+1 or b[3] > h+1:
        raise RuntimeError(f'Predicted bbox outside image on frame {local_frame}: {b}')
    pid = str(r.get('v11_3_chunk_track_id','')).strip()
    if not pid:
        raise RuntimeError(f'Predicted box lacks persistent chunk-local track ID in frame {local_frame}.')
    raw_preds[local_frame].append({'track_id':pid,'frame':local_frame,'box':b,
                                   'confidence':float(r.get('confidence','0'))})
    pred_rows_total += 1

for frame in range(50):
    ids = [r['track_id'] for r in raw_preds[frame]]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f'Same predicted ID appears twice in frame {frame}. Requires tracking-output audit.')

if pred_rows_total == 0:
    raise RuntimeError('No W1 predictions found.')

# ------------------------------ ANNOTATION QA ---------------------------------
static_ids = []
for tid, rows in per_track.items():
    unique_boxes = {tuple(round(x,2) for x in rr['box']) for rr in rows if rr['outside']==0}
    keyframes = sum(rr['keyframe']==1 for rr in rows)
    if len(unique_boxes)==1 and keyframes==1:
        static_ids.append(tid)

pair_overlap_events = []
for frame in range(50):
    gtrows = raw_gt[frame]
    smat = overlaps([x['box'] for x in gtrows], [x['box'] for x in gtrows])
    for ai in range(len(gtrows)):
        for bi in range(ai+1,len(gtrows)):
            iou = float(smat[ai,bi])
            if iou >= .50:
                pair_overlap_events.append({
                    'frame':frame, 'gt_id_a':gtrows[ai]['track_id'],
                    'gt_id_b':gtrows[bi]['track_id'],
                    'iou':round(iou,5), 'manual_review':'PENDING'
                })

critical_overlap = [r for r in pair_overlap_events if {r['gt_id_a'],r['gt_id_b']}=={'16','17'}]
qa_approved = QA_APPROVAL == 'CONFIRMED_AFTER_MANUAL_REVIEW'
qa_status = 'QA_APPROVED_BY_USER' if qa_approved else 'PROVISIONAL_QA_NOT_CLEARED'
write_csv(OUT/'w1_gt_overlap_review.csv', pair_overlap_events,
          ['frame','gt_id_a','gt_id_b','iou','manual_review'])

# ------------------------------ TrackEval library -------------------------------
# Official reference evaluator; pin version for repeatability.
try:
    from importlib.metadata import version as installed_version
    version_now = installed_version('trackeval')
except Exception:
    version_now = None
if version_now != TRACK_EVAL_VERSION:
    if not RUNNING_IN_COLAB:
        raise RuntimeError('trackeval missing locally: run this notebook in Google Colab.')
    say(f'Installing trackeval=={TRACK_EVAL_VERSION} (current: {version_now})...')
    subprocess.check_call([sys.executable,'-m','pip','install','-q','--no-deps',
                           f'trackeval=={TRACK_EVAL_VERSION}'])

# Compatibility safeguard for environments with NumPy >=2 and older TrackEval sources.
if not hasattr(np,'float'): np.float = float
if not hasattr(np,'int'): np.int = int
import trackeval

# Reindex IDs to dense zero-based integer arrays; W1 is one continuous V11.3 chunk.
gt_vocab = sorted({r['track_id'] for frame in raw_gt.values() for r in frame}, key=int)
pr_vocab = sorted({r['track_id'] for frame in raw_preds.values() for r in frame})
gt_reindex = {v:i for i,v in enumerate(gt_vocab)}
pr_reindex = {v:i for i,v in enumerate(pr_vocab)}
trackeval_data = {
    'num_timesteps': 50,
    'num_gt_ids': len(gt_vocab),
    'num_tracker_ids': len(pr_vocab),
    'num_gt_dets': sum(len(v) for v in raw_gt.values()),
    'num_tracker_dets': sum(len(v) for v in raw_preds.values()),
    'gt_ids':[], 'tracker_ids':[], 'similarity_scores':[],
}
for frame in range(50):
    gtrows = sorted(raw_gt[frame],key=lambda x:int(x['track_id']))
    prrows = sorted(raw_preds[frame],key=lambda x:x['track_id'])
    trackeval_data['gt_ids'].append(np.array([gt_reindex[x['track_id']] for x in gtrows], dtype=int))
    trackeval_data['tracker_ids'].append(np.array([pr_reindex[x['track_id']] for x in prrows], dtype=int))
    trackeval_data['similarity_scores'].append(
        overlaps([x['box'] for x in gtrows], [x['box'] for x in prrows])
    )

# Sanity check with a tiny perfect synthetic sequence: every metric should be 1.
test_data = {
    'num_timesteps':3, 'num_gt_ids':2, 'num_tracker_ids':2,
    'num_gt_dets':6, 'num_tracker_dets':6,
    'gt_ids':[np.array([0,1],dtype=int) for _ in range(3)],
    'tracker_ids':[np.array([0,1],dtype=int) for _ in range(3)],
    'similarity_scores':[np.eye(2,dtype=float) for _ in range(3)],
}
metric_objects = {
    'HOTA':trackeval.metrics.HOTA(),
    'CLEAR':trackeval.metrics.CLEAR({'THRESHOLD':IOU_THRESHOLD,'PRINT_CONFIG':False}),
    'Identity':trackeval.metrics.Identity({'THRESHOLD':IOU_THRESHOLD,'PRINT_CONFIG':False}),
}
for metric_name, obj in metric_objects.items():
    t = obj.eval_sequence(test_data)
    # Each TrackEval metric family returns its OWN keys. Never eagerly
    # build a dict with t['HOTA'], t['MOTA'], t['IDF1'] together: that
    # raises KeyError before Python selects the requested metric.
    if metric_name == 'HOTA':
        headline = float(np.mean(t['HOTA']))
    elif metric_name == 'CLEAR':
        headline = float(t['MOTA'])
    elif metric_name == 'Identity':
        headline = float(t['IDF1'])
    else:
        raise ValueError(f'Unexpected metric family: {metric_name}')
    if abs(headline - 1.0) > 1e-8:
        raise RuntimeError(f'TrackEval self-test FAILED for {metric_name}: {headline}')
    say(f'TrackEval self-test PASSED: {metric_name} = {headline:.6f}')

hota = metric_objects['HOTA'].eval_sequence(trackeval_data)
clear = metric_objects['CLEAR'].eval_sequence(trackeval_data)
identity = metric_objects['Identity'].eval_sequence(trackeval_data)

# ------------------------------ Per-frame diagnostics --------------------------
# Diagnostic box matching: IoU-valid maximum-cardinality Hungarian assignment.
# These TP/FP/FN counts are shown only for error inspection; official report
# uses TrackEval's CLEAR matching and ID-switch convention.
frame_debug = []
false_negatives = []
false_positives = []
frame_matches = []
for frame in range(50):
    g = sorted(raw_gt[frame],key=lambda x:int(x['track_id']))
    p = sorted(raw_preds[frame],key=lambda x:x['track_id'])
    scores = trackeval_data['similarity_scores'][frame]
    if len(g) and len(p):
        eligible = scores >= IOU_THRESHOLD
        # Include strong cardinality bonus to avoid false unmatched assignments.
        objective = np.where(eligible, 2.0+scores, 0.0)
        rows, cols = linear_sum_assignment(-objective)
        matches = [(int(i),int(j),float(scores[i,j])) for i,j in zip(rows,cols)
                   if eligible[i,j]]
    else:
        matches = []
    used_g = {i for i,_,_ in matches}
    used_p = {j for _,j,_ in matches}
    frame_debug.append({
        'local_frame':frame,
        'source_frame':int(frame_map[frame]['source_frame']),
        'gt_boxes':len(g),'pred_boxes':len(p),
        'matched_boxes':len(matches),
        'unmatched_gt':len(g)-len(matches),
        'unmatched_predictions':len(p)-len(matches),
        'mean_matched_iou':round(float(np.mean([sc for _,_,sc in matches])) if matches else 0.0,5),
    })
    for i,j,score in matches:
        frame_matches.append({
            'local_frame':frame,'source_frame':int(frame_map[frame]['source_frame']),
            'gt_id':g[i]['track_id'],'prediction_id':p[j]['track_id'],
            'iou':round(score,6)
        })
    for i,gi in enumerate(g):
        if i not in used_g:
            false_negatives.append({'local_frame':frame,'source_frame':int(frame_map[frame]['source_frame']),
                                    'gt_id':gi['track_id'], 'reason':'NO_PREDICTION_IOU_GE_THRESHOLD'})
    for j,pj in enumerate(p):
        if j not in used_p:
            false_positives.append({'local_frame':frame,'source_frame':int(frame_map[frame]['source_frame']),
                                    'prediction_id':pj['track_id'],
                                    'confidence':round(pj['confidence'],5),
                                    'reason':'NO_GT_IOU_GE_THRESHOLD'})

write_csv(OUT/'w1_frame_diagnostics.csv',frame_debug,
          ['local_frame','source_frame','gt_boxes','pred_boxes','matched_boxes',
           'unmatched_gt','unmatched_predictions','mean_matched_iou'])
write_csv(OUT/'w1_matched_box_pairs.csv',frame_matches,
          ['local_frame','source_frame','gt_id','prediction_id','iou'])
write_csv(OUT/'w1_unmatched_gt_boxes.csv',false_negatives,
          ['local_frame','source_frame','gt_id','reason'])
write_csv(OUT/'w1_unmatched_prediction_boxes.csv',false_positives,
          ['local_frame','source_frame','prediction_id','confidence','reason'])

# ------------------------------ Export and summaries ---------------------------
def percent(x): return round(float(x)*100, 3)
headline = {
    'HOTA_percent':percent(float(np.mean(hota['HOTA']))),
    'DetA_percent':percent(float(np.mean(hota['DetA']))),
    'AssA_percent':percent(float(np.mean(hota['AssA']))),
    'LocA_percent':percent(float(np.mean(hota['LocA']))),
    'IDF1_percent':percent(identity['IDF1']),
    'IDP_percent':percent(identity['IDP']),
    'IDR_percent':percent(identity['IDR']),
    'MOTA_percent':percent(clear['MOTA']),
    'MOTP_mean_iou_percent':percent(clear['MOTP']),
    'CLEAR_precision_percent':percent(clear['CLR_Pr']),
    'CLEAR_recall_percent':percent(clear['CLR_Re']),
    'ID_switches':int(clear['IDSW']),
    'fragmentations_CLEAR':int(clear['Frag']),
    'true_positive_matches_CLEAR':int(clear['CLR_TP']),
    'false_positive_detections_CLEAR':int(clear['CLR_FP']),
    'false_negative_detections_CLEAR':int(clear['CLR_FN']),
    'IDTP':int(identity['IDTP']), 'IDFP':int(identity['IDFP']), 'IDFN':int(identity['IDFN']),
    'mostly_tracked':int(clear['MT']), 'partially_tracked':int(clear['PT']),
    'mostly_lost':int(clear['ML'])
}

hota_curve = []
for threshold, hv, da, aa, la in zip(
        metric_objects['HOTA'].array_labels,
        hota['HOTA'], hota['DetA'], hota['AssA'], hota['LocA']):
    hota_curve.append({'iou_threshold':round(float(threshold),3),
                       'HOTA_percent':percent(hv), 'DetA_percent':percent(da),
                       'AssA_percent':percent(aa), 'LocA_percent':percent(la)})
write_csv(OUT/'w1_hota_threshold_curve.csv',hota_curve,
          ['iou_threshold','HOTA_percent','DetA_percent','AssA_percent','LocA_percent'])

qa = {
    'status':qa_status,
    'qa_user_approval':QA_APPROVAL,
    'static_single_keyframe_tracks':sorted(static_ids,key=int),
    'static_track_count':len(static_ids),
    'overlap_events_iou_ge_0_50':len(pair_overlap_events),
    'id_16_17_overlap_event_frames':[r['frame'] for r in critical_overlap],
    'must_check_before_final':[
        'Confirm that IDs 16 and 17 are separate people in frames 11-14.',
        'Review all 19 single-keyframe static tracks across the video.',
        'Ensure the moving/standing people have consistent full visible-body box conventions.',
        'If any annotation changed, re-export CVAT XML and rerun V11.3.2 and V11.4.'
    ]
}
report = {
    'project':'PresenceIQ', 'version':'V11.4',
    'status':qa_status, 'generated_utc':datetime.now(timezone.utc).isoformat(),
    'evaluator':'TrackEval', 'evaluator_version':TRACK_EVAL_VERSION,
    'thresholds':{'CLEAR_IoU':IOU_THRESHOLD,'Identity_IoU':IOU_THRESHOLD,
                  'HOTA':'0.05 through 0.95 in 0.05 steps'},
    'inputs':{'cvat_xml':str(GT_XML),'cvat_xml_sha256':file_hash(GT_XML),
              'manifest_csv':str(MANIFEST),'manifest_sha256':file_hash(MANIFEST),
              'predictions_csv':str(PRED_CSV),'predictions_sha256':file_hash(PRED_CSV)},
    'alignment':{'frames':50,'first_source_frame':int(frame_map[0]['source_frame']),
                 'last_source_frame':int(frame_map[49]['source_frame']),
                 'image_width':w,'image_height':h,
                 'all_50_prediction_frames_checked':True},
    'counts':{'ground_truth_person_ids':len(gt_vocab),
              'ground_truth_visible_boxes':trackeval_data['num_gt_dets'],
              'predicted_track_ids':len(pr_vocab),
              'predicted_person_boxes':trackeval_data['num_tracker_dets'],
              'tracks_with_single_keyframe_and_static_geometry':len(static_ids)},
    'quality_control':qa,
    'metrics':headline,
    'limitations':[
        'W1 is a six-second clip from one validation video, not an independent test benchmark.',
        'Metrics are provisional until ID 16/17 and the static tracks are manually QA-approved.',
        'CVAT interpolated boxes need not correspond to independently verified frame-by-frame ground truth.',
        'IoU matching may penalize inconsistent visible-body versus full-body box conventions.',
        'The 50 frames correspond to every third source frame (~8.33 FPS), not all original video frames.',
        'No real-world identity recognition or attendance decision is performed.',
    ],
    'elapsed_seconds':round(time.time()-start_time,2)
}
write_json(OUT/'v11_4_w1_evaluation_summary.json',report)
write_csv(OUT/'w1_metric_summary.csv',
          [{'metric':k,'value':v,'qa_status':qa_status} for k,v in headline.items()],
          ['metric','value','qa_status'])

notes = '''PresenceIQ V11.4 W1 TRACKING EVALUATION

Scores are computed with TrackEval 1.3.0 HOTA, CLEAR/MOTA and Identity/IDF1.
Default CLEAR and Identity matching requires bounding-box IoU >= 0.50.
HOTA is averaged over IoU thresholds 0.05 through 0.95 at 0.05 steps.

QA GATE:
- Default = PROVISIONAL_QA_NOT_CLEARED.
- Confirm the CVAT track ID 16/17 ambiguity on frames 11-14 and review static tracks.
- If corrections are made, repeat export + audit and rerun this evaluation.
- To mark the evaluation reviewed, set QA_APPROVAL='CONFIRMED_AFTER_MANUAL_REVIEW' only after completing that human review.

COUNTS & INTERPRETATION:
- CVAT track IDs are W1-local, not real student identities.
- V11.3 IDs are ByteTrack chunk-local.
- This six-second benchmark is exploratory and does not validate all 17 source videos.
- Negative MOTA is possible if misses/false detections are sufficiently high.
- MOTP here is reported as mean matched IoU (higher is better).
- Per-frame diagnostics use simple Hungarian IoU matching and may differ slightly from CLEAR's identity-retaining association rule.
- HOTA/IDF1/MOTA require matching box geometry conventions.

See CSVs for frame-level matches, unmatched ground truth, unmatched predictions and HOTA threshold curve.
'''
(OUT/'READ_ME_FIRST.txt').write_text(notes,encoding='utf-8')

zip_out = OUT/'PresenceIQ_V11_4_W1_Tracking_Evaluation_Results.zip'
zip_tmp = Path(str(zip_out)+'.partial')
zip_tmp.unlink(missing_ok=True)
with zipfile.ZipFile(zip_tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for f in OUT.iterdir():
        if f.is_file() and f not in (zip_out,zip_tmp) and not f.name.endswith('.partial'):
            z.write(f,arcname=f.name)
zip_tmp.replace(zip_out)

say('\n'+'='*79)
say('PRESENCEIQ V11.4 | EVALUATION COMPLETE')
say('QA Status:',qa_status)
say('Frames: 50 | GT boxes:',trackeval_data['num_gt_dets'],
    '| Predictions:',trackeval_data['num_tracker_dets'])
for name in ('HOTA_percent','IDF1_percent','MOTA_percent','CLEAR_precision_percent',
             'CLEAR_recall_percent','ID_switches','fragmentations_CLEAR'):
    say(f'{name}: {headline[name]}')
say('Unreviewed static track count:',len(static_ids))
say('ID 16/17 overlap frames:',qa['id_16_17_overlap_event_frames'])
say('Summary:',OUT/'v11_4_w1_evaluation_summary.json')
say('ZIP:',zip_out)
say('No new inference, retraining, identity recognition or attendance decisions.')
say('='*79)

if RUNNING_IN_COLAB and DOWNLOAD_RESULTS:
    files.download(str(zip_out))
