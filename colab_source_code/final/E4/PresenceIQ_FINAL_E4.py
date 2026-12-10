# PresenceIQ FINAL-E4 — frozen-result failure analysis, CPU only
# No inference, identity recognition, deployment or threshold selection.
CFG=dict(accept_scut_terms=False, accept_indoorcrowd_terms=False,
         mount_drive=True, input_dir='/content', archive=None,
         private_visuals=True, auto_download=True,
         output_dir='/content/PresenceIQ_FINAL_E4',
         drive_root='/content/drive/MyDrive/PresenceIQ')
from pathlib import Path, PurePosixPath
import hashlib, json, zipfile, io, os, tempfile, shutil, math
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
PINS={
 'PresenceIQ_FINAL_E3A_COMPLETE.zip':'6e27b2f37ed5c25e9ac2ff98b1d2f9c8d613e0f6c1184b826d7bdcf0f7afd339',
 'PresenceIQ_FINAL_E3B_RAW_COMPLETE.zip':'60e330e9582c319a7b116abf546a81747de038ab2afae8b6981e399a190f8a80',
 'PresenceIQ_FINAL_E3B_REVIEW.zip':'7036ba23eb1ca5fa9b7fca3599064d98bc76127f1821a6a62ecaa7c351ebb323',
 'PresenceIQ_FINAL_E3B_COMPLETE.zip':'501e188b3328a7e83fb42342e5d1db34a70ab274be937616c85d8168a5532004'}
XY=['x1','y1','x2','y2']; MODES=['GPU_FP32','GPU_FP16']; THRESHOLDS=[.10,.25]
TRANSFORMS=['identity','mirror_x','mirror_y','rotate180','transpose_normalized','rotate90_normalized','rotate270_normalized','anti_transpose_normalized']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def jb(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def js(z,n):return json.loads(z.read(n))
def table(z,n):return pd.read_csv(io.BytesIO(z.read(n)))
def verify(z):
    m=js(z,'manifest.json');h=m.get('file_hashes',m);names=z.namelist()
    require(len(names)==len(set(names)) and set(names)==set(h)|{'manifest.json'},'Manifest inventory mismatch')
    require(all(sha(z.read(n))==v for n,v in h.items()),'Manifest hash mismatch')
    return m,len(h)
def locate(name):
    roots=[Path(CFG['input_dir']),Path(CFG['drive_root'])/'FINAL_E3B',Path(CFG['drive_root'])/'FINAL_E3A',Path(CFG['drive_root'])/'FINAL_E4']
    for root in roots:
        p=root/name
        if p.is_file() and digest(p)==PINS[name]:return p
    for root in roots:
        for p in sorted(root.glob(name[:-4]+'*.zip')):
            if p.is_file() and digest(p)==PINS[name]:return p
    return None
def arr(rows):return np.array([[q[k] for k in XY] for q in rows],float).reshape(-1,4)
def iou(a,b):
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-15)
def pairs(m,t=.5):
    if not m.size:return []
    a,b=linear_sum_assignment(-((m>=t)*(min(m.shape)+1+m)))
    return [(int(i),int(j)) for i,j in zip(a,b) if m[i,j]>=t]
def transform(a,w,h,kind):
    # Fixed diagnostic hypotheses; never used to replace official boxes or select a model.
    if kind=='identity':return a.copy()
    x,y,X,Y=(a/np.array([w,h,w,h])).T
    v={'mirror_x':(1-X,y,1-x,Y),'mirror_y':(x,1-Y,X,1-y),'rotate180':(1-X,1-Y,1-x,1-y),
       'transpose_normalized':(y,x,Y,X),'rotate90_normalized':(1-Y,x,1-y,X),
       'rotate270_normalized':(y,1-X,Y,1-x),'anti_transpose_normalized':(1-Y,1-X,1-y,1-x)}[kind]
    return np.array(v).T*np.array([w,h,w,h])
def countstats(g,p):
    g=np.asarray(g);p=np.asarray(p);d=p-g
    return dict(n=len(g),reference_mean=float(g.mean()),predicted_mean=float(p.mean()),MAE=float(abs(d).mean()),RMSE=float(np.sqrt((d*d).mean())),bias=float(d.mean()),exact_rate=float((d==0).mean()),undercount_rate=float((d<0).mean()),overcount_rate=float((d>0).mean()),zero_when_nonempty=int(((g>0)&(p==0)).sum()),absolute_error_p90=float(np.quantile(abs(d),.9)))
def longest(mask):
    best=cur=0
    for v in mask:cur=cur+1 if v else 0;best=max(best,cur)
    return best
def runs(g,p):
    g=np.asarray(g);p=np.asarray(p);bad=p<g;severe=(g>0)&(p<=.5*g)
    return dict(**countstats(g,p),longest_under_frames=longest(bad),longest_half_or_less_frames=longest(severe),longest_zero_nonempty_frames=longest((g>0)&(p==0)),half_or_less_frames=int(severe.sum()),net_count_shortfall=float((g.sum()-p.sum())/max(1,g.sum())))
def read_raw(z):
    d=js(z,'design.json');sig=js(z,'signature.json');require(sha(jb(d))==sig['design_sha256'],'Design digest mismatch')
    raw={};expected={(r['scene'],r['row']):r for w in d['windows'] for r in w['rows']}
    for n in z.namelist():
        if not n.startswith('raw/'):continue
        v=js(z,n);o=v['payload'];a=o['audit'];k=(a['scene'],a['row']);require(sha(jb(o))==v['sha256'] and o['signature']==sig and k not in raw and expected[k]==a,'Raw record mismatch')
        require(len(o['gt'])==a['raw_objects'] and len(set(q['track_id'] for q in o['gt']))==len(o['gt']),'GT count/ID error')
        require(set(o['boxes'])==set(MODES),'Missing mode')
        for b in [o['gt']]+list(o['boxes'].values()):
            x=arr(b);require(np.isfinite(x).all() and (x[:,2:]>x[:,:2]).all(),'Invalid box')
        raw[k]=o
    require(set(raw)==set(expected) and len(raw)==500,'Incomplete raw population')
    return d,raw

def analyze_scut(z):
    f=table(z,'frame_counts.csv');require(len(f)==1000 and not f.duplicated(['part','id']).any(),'SCUT rows mismatch')
    strict=f.strict_eligible.astype(str).str.lower().eq('true');require(strict.sum()==990,'Strict count mismatch')
    out=[]
    for part,g in f.groupby('part'):
        for subset,a in [('strict',g[strict.loc[g.index]]),('all',g)]:
            for band,lo,hi in [('all',0,np.inf),('0-10',0,10),('11-25',11,25),('26-50',26,50),('51+',51,np.inf)]:
                b=a[a.reference_head_count.between(lo,hi)]
                if b.empty:continue
                for mode in ['fp32','fp16']:
                    out.append(dict(part=part,subset=subset,density=band,precision=mode,**countstats(b.reference_head_count,b[mode+'_count'])))
    return pd.DataFrame(out)

def analyze_raw(d,raw):
    rows=[];sizes=[];spatial=[];temporal=[]
    for (s,i),o in sorted(raw.items()):
        a=o['audit'];w,h=a['width'],a['height'];g=arr(o['gt']);frac=(g[:,2:]-g[:,:2]).prod(1)/(w*h)
        for mode in MODES:
            for t in THRESHOLDS:
                p=arr([q for q in o['boxes'][mode] if q['confidence']>=t]);m=iou(g,p);best=m.max(1) if m.shape[1] else np.zeros(len(g));matched={i for i,j in pairs(m)}
                rows.append(dict(scene=s,row=i,precision=mode,threshold=t,gt=len(g),pred=len(p),TP=len(matched),FP=len(p)-len(matched),FN=len(g)-len(matched),gt_best_iou_sum=float(best.sum()),gt_overlap25=int((best>=.25).sum()),gt_overlap50=int((best>=.5).sum())))
                for label,mask in [('small_area_lt_0.5pct',frac<.005),('medium_0.5_to_2pct',(frac>=.005)&(frac<.02)),('large_ge_2pct',frac>=.02)]:
                    sizes.append(dict(scene=s,precision=mode,threshold=t,size=label,GT=int(mask.sum()),matched=int(sum(mask[j] for j in matched)),any_iou25=int(((best>=.25)&mask).sum()),any_iou50=int(((best>=.5)&mask).sum()),best_iou_sum=float(best[mask].sum())))
                if mode=='GPU_FP32':
                    for kind in TRANSFORMS:
                        mm=iou(transform(g,w,h,kind),p);b=mm.max(1) if mm.shape[1] else np.zeros(len(g));spatial.append(dict(scene=s,threshold=t,hypothesis=kind,GT=len(g),pred=len(p),TP50=len(pairs(mm)),any_overlap25=int((b>=.25).sum()),best_iou_sum=float(b.sum())))
    f=pd.DataFrame(rows);group=[]
    for (s,mode,t),a in f.groupby(['scene','precision','threshold']):
        gt,pred,tp,fp,fn=[int(a[k].sum()) for k in ['gt','pred','TP','FP','FN']]
        group.append(dict(scene=s,precision=mode,threshold=t,GT=gt,pred=pred,TP=tp,FP=fp,FN=fn,precision_score=tp/max(1,pred),recall=tp/max(1,gt),F1=2*tp/max(1,gt+pred),mean_best_iou=a.gt_best_iou_sum.sum()/max(1,gt),**countstats(a["gt"],a["pred"])))
    size=pd.DataFrame(sizes).groupby(['scene','precision','threshold','size'],as_index=False).sum();size['recall']=size.matched/size.GT.replace(0,np.nan);size['mean_best_iou']=size.best_iou_sum/size.GT.replace(0,np.nan)
    sp=pd.DataFrame(spatial).groupby(['scene','threshold','hypothesis'],as_index=False).sum();sp['recall50']=sp.TP50/sp.GT.replace(0,np.nan);sp['mean_best_iou']=sp.best_iou_sum/sp.GT.replace(0,np.nan)
    for w in d['windows']:
        for mode in MODES:
            for t in THRESHOLDS:
                rr=[raw[(r['scene'],r['row'])] for r in w['rows']];g=[len(o['gt']) for o in rr];p=[sum(q['confidence']>=t for q in o['boxes'][mode]) for o in rr]
                temporal.append(dict(window=w['window'],cohort=w['cohort'],scene=w['scene'],precision=mode,threshold=t,**runs(g,p)))
    return dict(indoor_detection=pd.DataFrame(group),indoor_size=size,spatial_hypotheses=sp,raw_temporal=pd.DataFrame(temporal))

def analyze_full(z,d,raw,review):
    # Per-frame tracker counts from private job receipts, without exporting boxes/IDs.
    metrics=[];lookup={w['window']:w for w in d['windows']};rmap=review.set_index(['window','baseline','method','budget','seed']);require(len(rmap)==260 and rmap.index.is_unique,'Review job mismatch')
    for j in d['plan']:
        w=lookup[j['window']];n=w['frame_count'];key=tuple(j[k] for k in ['window','baseline','method','budget','seed']);path=f"jobs/{key[0]}/{key[1]}/{key[2]}_{key[3]:03d}_{key[4]}.zip"
        with zipfile.ZipFile(io.BytesIO(z.read(path))) as a:
            m,_=verify(a);require(m['signature']['job']==j,'Job receipt mismatch');r=js(a,'result.json');f=table(a,'frames.csv');t=table(a,'tracks.csv');trace=table(a,'selection_trace.csv')
            require(list(f.frame)==list(range(1,n+1)) and len(trace)==n,'Incomplete frame/trace records')
            require(not t.duplicated(['frame','track_id']).any() and t.frame.between(1,n).all(),'Invalid track IDs/frame index')
            g=[len(raw[(q['scene'],q['row'])]['gt']) for q in w['rows']];p=t.groupby('frame').size().reindex(range(1,n+1),fill_value=0).tolist();require(p==f.other_count.tolist(),'Track count mismatch')
            require(int(trace.verified.astype(str).str.lower().isin(['true','1']).sum())==j['budget'],'Verification budget mismatch')
            v=runs(g,p);row=rmap.loc[key]
            for k,calc in [('count_MAE',v['MAE']),('count_RMSE',v['RMSE']),('count_bias',v['bias']),('GT_observations',sum(g)),('pred_observations',sum(p))]:require(np.isclose(calc,r[k],atol=1e-9) and np.isclose(calc,row[k],atol=1e-9),'Count metric discrepancy '+k)
            metrics.append(dict(**j,cohort=w['cohort'],scene=w['scene'],**v))
    require(len(metrics)==260,'Incomplete full replay verification')
    return pd.DataFrame(metrics)

def visual(d,raw,out):
    # Select first/middle/last by frozen window, not observed error. Private runtime only.
    import cv2
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw
    receipts=d['parquet_receipts'];pick={(r['scene'],r['row']) for w in d['windows'] for r in [w['rows'][0],w['rows'][len(w['rows'])//2],w['rows'][-1]]}
    root=Path(CFG['input_dir']);paths={};zips=[Path(CFG['archive'])] if CFG['archive'] else sorted(root.glob('*.zip'))
    priv=out/'PRIVATE_VISUALS';priv.mkdir(exist_ok=True);done=0;review=[]
    with tempfile.TemporaryDirectory(dir=str(root)) as td:
        for s,rec in receipts.items():
            for p in sorted(root.glob('*.parquet')):
                if p.stat().st_size==rec['size'] and digest(p)==rec['sha256']:paths[s]=p;break
            if s in paths:continue
            for p in zips:
                if not p.is_file() or not zipfile.is_zipfile(p):continue
                with zipfile.ZipFile(p) as z:
                    hits=[n for n in z.infolist() if PurePosixPath(n.filename).name==PurePosixPath(rec['member']).name and n.file_size==rec['size']]
                    if len(hits)!=1:continue
                    q=Path(td)/(s+'.parquet')
                    with z.open(hits[0]) as src,q.open('wb') as dst:shutil.copyfileobj(src,dst,1048576)
                    require(digest(q)==rec['sha256'],'Parquet fingerprint mismatch');paths[s]=q;break
        if set(paths)!=set(receipts):return dict(status='PENDING_DATASET_UPLOAD',images_generated=0,planned=len(pick),human_review='NOT_PERFORMED')
        for s,p in paths.items():
            ix=-1
            for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['image']):
                for rr in batch.to_pylist():
                    ix+=1
                    if (s,ix) not in pick:continue
                    o=raw[(s,ix)];a=o['audit'];im=rr['image'];b=bytes(im['bytes'] if isinstance(im,dict) else im);require(sha(b)==a['image_sha256'],'Original image fingerprint mismatch')
                    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR);require(im is not None and im.shape==(a['height'],a['width'],3) and sha(im.tobytes())==o['decoded_sha256'],'Decoded pixels differ from collection; do not generate overlay')
                    g=arr(o['gt']);p32=arr([q for q in o['boxes']['GPU_FP32'] if q['confidence']>=.25]);panels=[]
                    for boxes,color,label in [(g,(0,220,0),'Reference boxes'),(p32,(255,80,0),'FP32 predictions >= 0.25')]:
                        panel=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(panel)
                        for box in boxes:draw.rectangle(tuple(box),outline=color,width=3)
                        panel.thumbnail((960,540));canvas=Image.new('RGB',(panel.width,panel.height+28),'white');canvas.paste(panel,(0,28));ImageDraw.Draw(canvas).text((6,6),label+' | n='+str(len(boxes)),fill='black');panels.append(canvas)
                    canvas=Image.new('RGB',(sum(x.width for x in panels),max(x.height for x in panels)), 'white');x=0
                    for panel in panels:canvas.paste(panel,(x,0));x+=panel.width
                    name=f'{s}_{ix:05d}.jpg';canvas.save(priv/name,quality=90);review.append(dict(file=name,scene=s,alignment='UNREVIEWED',missing_people='UNREVIEWED',annotation_coverage='UNREVIEWED',notes=''));done+=1
    require(done==len(pick),'Incomplete private visual selection');pd.DataFrame(review).to_csv(priv/'PRIVATE_review_template.csv',index=False)
    print('[PRIVATE VISUALS]',priv,done,'panels; inspect locally, do not share images or annotation records')
    return dict(status='PANELS_READY',images_generated=done,planned=len(pick),human_review='NOT_PERFORMED')

def main():
    print('PRESENCEIQ FINAL-E4 | CPU | offline failure analysis | no inference')
    if not (CFG['accept_scut_terms'] and CFG['accept_indoorcrowd_terms']):
        print('Review dataset agreements; set both flags True only if this offline noncommercial/cloud processing is authorized. No data read.');return
    if CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    paths={n:locate(n) for n in PINS};missing=[n for n in list(PINS)[:3] if paths[n] is None]
    if missing:print('[ACTION REQUIRED] Upload exact completed result ZIP(s) to /content:',missing,'No inference required.');return
    out=Path(CFG['output_dir']);out.mkdir(parents=True,exist_ok=True);tables={};receipts={}
    with zipfile.ZipFile(paths[list(PINS)[0]]) as a,zipfile.ZipFile(paths[list(PINS)[1]]) as b,zipfile.ZipFile(paths[list(PINS)[2]]) as c:
        for name,z in zip(list(PINS)[:3],[a,b,c]):
            _,n=verify(z);receipts[name]=n;print('[PIN + MANIFEST PASS]',name,n)
        d,raw=read_raw(b);review=table(c,'summary.csv');require(js(c,'protocol.json')['raw_sha256']==PINS[list(PINS)[1]] and js(c,'review_provenance.json')['full_archive_sha256']==PINS[list(PINS)[3]],'Replay provenance mismatch')
        tables['scut_failure']=analyze_scut(a);tables.update(analyze_raw(d,raw));print('[NUMERICAL PASS] 1000 SCUT entries, 500 unique IndoorCrowd frames')
        if paths[list(PINS)[3]]:
            with zipfile.ZipFile(paths[list(PINS)[3]]) as z:
                _,n=verify(z);receipts[list(PINS)[3]]=n;tables['tracker_temporal']=analyze_full(z,d,raw,review)
            print('[TRACKER COUNT PASS] 260/260 jobs')
        else:print('[OPTIONAL FULL REPLAY MISSING] No tracker-level run-length analysis; place exact full ZIP in /content and rerun.')
    vis=dict(status='DISABLED',human_review='NOT_PERFORMED')
    if CFG['private_visuals']:
        try:vis=visual(d,raw,out)
        except Exception as e:vis=dict(status='REVIEW_REQUIRED',error=type(e).__name__+': '+str(e),human_review='NOT_PERFORMED');print('[VISUAL NOTE]',vis)
    protocol=dict(stage='FINAL-E4',input_sha256={n:PINS[n] for n in receipts},manifest_counts=receipts,thresholds=THRESHOLDS,spatial_hypotheses=TRANSFORMS,thresholds_are_diagnostic_not_tuned=True,limits=['Post-hoc failure analysis, not a new external test','Fixed transforms are diagnostic only; no GT changes or benchmark replacement','SCUT counts compare visible heads with body predictions; no boxes available for SCUT prediction overlays','No human visual review inferred from generated panels','IndoorCrowd clean windows overlap across cohorts; frame indices not elapsed time','No identity, surveillance, dwell duration or deployment claims'])
    status=dict(numerical='COMPLETE',tracker_count_audit='COMPLETE' if 'tracker_temporal' in tables else 'PENDING_FULL_REPLAY',visual=vis,table_rows={k:len(v) for k,v in tables.items()})
    payload={k+'.csv':v.to_csv(index=False).encode() for k,v in tables.items()};payload.update(protocol=jb(protocol),completion=jb(status));payload['protocol.json']=payload.pop('protocol');payload['completion.json']=payload.pop('completion');dest=out.parent/'PresenceIQ_FINAL_E4_REVIEW.zip';tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in payload.items():z.writestr(n,b)
        z.writestr('manifest.json',jb({n:sha(b) for n,b in payload.items()}))
    os.replace(tmp,dest)
    with zipfile.ZipFile(dest) as z:verify(z)
    print(tables['indoor_detection'][['scene','precision','threshold','recall','MAE']].to_string(index=False));print('[E4 EXPORT]',dest,status)
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(dest))
if __name__=='__main__':main()
