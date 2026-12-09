from pathlib import Path
import zipfile,json,hashlib,io
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
import os
R=Path(os.environ.get('PRESENCEIQ_INPUT_DIR','/mnt/data'));OUT=R/'PresenceIQ_V13_6B1_Exact_Image_Evidence';OUT.mkdir(exist_ok=True)
A=R/'PresenceIQ_V13_6A_COMPLETE.zip';RAW=R/'PresenceIQ_V13_6A_RAW_COMPLETE.zip';B=R/'PresenceIQ_V13_3B_checkpoint (2).zip'
def sha(b):return hashlib.sha256(b).hexdigest()
def verified(z):
 m=json.loads(z.read('manifest.json'));assert len(set(z.namelist()))==len(z.namelist()) and set(z.namelist())==set(m['file_hashes'])|{'manifest.json'};assert all(sha(z.read(n))==h for n,h in m['file_hashes'].items());return m

def metrics(gt,p):
 a=np.asarray(gt,float).reshape(-1,4);b=np.asarray(p,float).reshape(-1,4);i=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2);u=(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-i;m=i/np.maximum(u,1e-15);x,y=linear_sum_assignment(-((m>=.5)*(min(m.shape)+1+m)));tp=int(sum(m[x,y]>=.5));return dict(gt=len(a),pred=len(b),tp=tp,fp=len(b)-tp,fn=len(a)-tp,count_abs=abs(len(a)-len(b)),count_sq=(len(a)-len(b))**2)
with zipfile.ZipFile(A) as za,zipfile.ZipFile(RAW) as zr,zipfile.ZipFile(B) as zb:
 ma,mr,mb=map(verified,[za,zr,zb]);assert json.loads(za.read('protocol.json'))['raw_sha256']==sha(RAW.read_bytes());d=pd.read_csv(io.BytesIO(zb.read('benchmark_manifest.csv')),dtype={'group':str});audit=pd.read_csv(io.BytesIO(zb.read('image_audit.csv')));d=d.merge(audit[['image','eligible_detection','invalid_rows']],on='image',validate='one_to_one');d=d[d.eligible_detection & (d.invalid_rows==0)];boxes={v:pd.read_csv(io.BytesIO(zb.read('person_boxes_'+v+'.csv'))) for v in ['original','deduplicated']};gts={};index=[];rawrows=[];trackrows=[]
 for name in zr.namelist():
  if not name.startswith('raw/'):continue
  o=json.loads(zr.read(name))['payload'];w=o['window'];win=w['window'];gts[win]={}
  for r in o['records']:
   matches=d[d.image_sha256==r['jpeg_sha256']]
   if len(matches)!=1:continue
   row=matches.iloc[0];assert row.group==w['group'];f=r['frame'];gt={}
   for v,df in boxes.items():
    q=df[df.image==row.image];assert set(q.class_id)=={0}; assert len(q)==row['person_raw' if v=='original' else 'person_unique'];x=q[['cx','cy','w','h']].to_numpy();gt[v]=np.column_stack(((x[:,0]-x[:,2]/2)*1920,(x[:,1]-x[:,3]/2)*1080,(x[:,0]+x[:,2]/2)*1920,(x[:,1]+x[:,3]/2)*1080));assert np.isfinite(gt[v]).all() and (gt[v][:,2:]>gt[v][:,:2]).all()
   gts[win][f]=gt;index.append(dict(window=win,frame=f,source_frame=r['source_frame'],image=row.image,image_sha256=row.image_sha256,label_sha256=row.label_sha256,role=w['role'],original_gt=len(gt['original']),deduplicated_gt=len(gt['deduplicated'])))
   for precision,p in r['boxes'].items():
    for v,a in gt.items():rawrows.append(dict(window=win,frame=f,precision=precision,label_variant=v,**metrics(a,[[q[k] for k in ['x1','y1','x2','y2']] for q in p if q['confidence']>=.25])))
 for n in za.namelist():
  if not n.startswith('jobs/'):continue
  win=n.split('/')[1]
  if not gts[win]:continue
  with zipfile.ZipFile(io.BytesIO(za.read(n))) as z:
   m=verified(z);j=m['signature']['job'];t=pd.read_csv(io.BytesIO(z.read('tracks.csv')));assert not t.duplicated(['frame','track_id']).any()
   for f,gt in gts[win].items():
    p=t.loc[t.frame==f,['x1','y1','x2','y2']].to_numpy()
    for v,a in gt.items():trackrows.append(dict(**j,frame=f,label_variant=v,**metrics(a,p)))
 def agg(df,keys):
  s=df.groupby(keys,as_index=False).agg(**{k:(k,'sum') for k in ['gt','pred','tp','fp','fn','count_abs','count_sq']},n_frames=('frame','size'));s['precision']=s.tp/(s.tp+s.fp);s['recall']=s.tp/(s.tp+s.fn);s['f1']=2*s.tp/(2*s.tp+s.fp+s.fn);s['count_mae']=s.count_abs/s.n_frames;s['count_rmse']=np.sqrt(s.count_sq/s.n_frames);return s
 idx=pd.DataFrame(index);assert len(idx)==16;idx.to_csv(OUT/'exact_matches.csv',index=False);rawdf=pd.DataFrame(rawrows);tr=pd.DataFrame(trackrows);rawdf.to_csv(OUT/'raw_frame_metrics.csv',index=False);tr.to_csv(OUT/'tracker_frame_metrics.csv',index=False);# use detector_precision rather than overwriting grouping field
 # restore precision name for source
 rawsum=agg(rawdf.rename(columns={'precision':'detector_precision'}),['detector_precision','label_variant']);rawsum.to_csv(OUT/'raw_summary.csv',index=False)
 jobs=agg(tr,['baseline','method','budget','seed','label_variant']);jobs.to_csv(OUT/'tracker_job_summary.csv',index=False); cols=['precision','recall','f1','count_mae','count_rmse','tp','fp','fn'];summary=jobs.groupby(['baseline','method','budget','label_variant'],as_index=False)[cols].mean();summary.to_csv(OUT/'tracker_method_summary.csv',index=False)
 (OUT/'protocol.json').write_text(json.dumps(dict(inputs={p.name:sha(p.read_bytes()) for p in [A,RAW,B]},outer_hash_checks=[len(x['file_hashes']) for x in [ma,mr,mb]],exact_eligible_images=len(idx),reference='archived original dataset person box labels, numeric mapping inherited (not officially specified)',iou=.5,raw_conf=.25,limitations='16 exact JPEG matches, four windows, three groups, previously used detector evaluation/development; not fresh independent test. No IDs, no HOTA/IDF1/MOTA, no new inference. Random seeds averaged after per-seed scoring. Original and deduplicated labels scored separately.'),indent=2))
 print(idx.groupby(['window'])[['original_gt','deduplicated_gt']].agg(['count','sum']));print(rawsum.to_string(index=False));print(summary[(summary.label_variant=='deduplicated') & (summary.budget.isin([0,20,100]))].to_string(index=False))
