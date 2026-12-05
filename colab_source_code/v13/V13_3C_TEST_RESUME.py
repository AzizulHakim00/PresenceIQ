# PresenceIQ V13.3C | single-cell Colab | read-only Drive | paired GPU inference
from pathlib import Path, PurePosixPath
import os, io, json, hashlib, zipfile, shutil, time, sys, subprocess, importlib.metadata as md, pickle, gc
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score, average_precision_score

# EDIT ONLY HERE. No model training, no image/video export, no Drive output writes.
CFG = dict(root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    archive='downloads/part1/part1.zip',
    model='training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt',
    prior_zip='/content/PresenceIQ_V13_3B_checkpoint (2).zip', resume_zip='',
    work='/content/presenceiq_v13_3c_test_resume', output='/content/PresenceIQ_V13_3C_TEST_COMPLETE.zip',
    mount_drive=True, auto_download=True, install_exact=True, ultralytics_version='8.4.212',
    device=0, imgsz=640, nms_iou=0.70, max_det=300, prediction_floor=0.001,
    operating_thresholds=[0.10,0.25], primary_threshold=0.25, match_iou=0.50,
    checkpoint_every=32, review_per_group=3, timing_images=20, timing_repeats=3,
    allow_test=True, seed=42)
SCHEMA='V13.3C-v1'
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
PRIOR_SHA='9d5335b7882e0e4f8d9a5470a53515dbc0f2a5d334d41cbe3ffde279935d9f9c'
BOX=['x1','y1','x2','y2']; MODES=['FP32','FP16']
FROZEN_SIGNATURE='663e66cb554734bdf2cab23f75a5611b148cf8ac85958d505131a3febdaa4841'
FROZEN_FILES={'class_review.json': '925913d348cbf3bcba52466da73f36c2fee18ae4d21062a2a11df4e860734f35', 'development_freeze.json': '37a03a134174f8f351935ff4dc7451750ff00e26ab757d460bcc01c1c2fb74ef', 'protocol.json': 'e80a22949301f3193eea6a82886f40bffa83b4b2d9fb89f445af644dfcaea0f3', 'val/FP16/0000.json': '0a90005f8b84ba6149e401563aa14418ab47bc963a8b179471f6b93f1b88be07', 'val/FP16/0001.json': '2ab8e34fa8c5c9efd7f5a635a93da8e7c1a2dc6d534482752b05155b7fe3cf05', 'val/FP16/0002.json': 'e408c9ed96be9beb69ffa39cf869372f7554fbd9f931dfdc2dadfd3122f3dfe6', 'val/FP16/0003.json': '8fc1ea32f81a89a4132b988e4332b813ef17253440e23c72b5010664c89c6b67', 'val/FP16/0004.json': 'a06c53cf5566c7bfa6e481ca1a77a5879b15b1f22ee529e7f07f48c94efd2cdf', 'val/FP16/0005.json': '25fa4528a4a1ab0ed8e95ae1cf329ee109855a31aec9e599ecb94555f9fc99c1', 'val/FP16/0006.json': '1bf4c2bec4e403e688946e4ae37b70a8ff0b4fdaf1a051380e0d04e19136b454', 'val/FP16/0007.json': '0c7dbe3cd3ebcd7165e0e87e131efc7639bca3aa9227e2ee36d56e7c56f35194', 'val/FP16/0008.json': 'a631132cc2ea66f142d6ff1c606ccea7938aa3a8dc418c9ebd288b1f8124c28a', 'val/FP16/0009.json': '14c8cd8a4b556991f3757953396742e2819d34c7a7d7b3d1c45cb1e3f660026a', 'val/FP16/0010.json': 'b2a1b63e7018ed605e34fb78ef055c7c1f5a9ba5f924e0fae5396b5793dd368e', 'val/FP16/0011.json': 'e965a8c8590d6912cebb9e35b10a14fd12ac84214a92b3a44097a541a2203a8e', 'val/FP16/0012.json': 'e9293fc4ba49891d7b338790cf6eaebaab217ce757c7d628cf38dfb6541acd35', 'val/FP16/0013.json': '2e92d0b3d45312f48ea5d73f67cb637d3e097ac1f93a3162797653365c57832f', 'val/FP16/0014.json': 'afb7dce8ed4b041dbea5e981cbbbd7076564a0e0d79438d86ed192fda62123b0', 'val/FP16/0015.json': '07bf6b8ce3f46ae73c2ac9a4049dd2584fcf13ea2607b8e9a00ecafdb75d2b2e', 'val/FP16/0016.json': '29050ae48087bd876893f18c1ae4b96f3a7d2a2f5e82b3cf10a8391af542b6bb', 'val/FP16/0017.json': 'a3ad670e09603eab780c85d840d4f43c6c592a3ef1e36f35bc1520d49f1808d7', 'val/FP16/0018.json': '4151883bae1060b0d000e238beab285f458e6c5630ad02514875a4717f719bc2', 'val/FP16/0019.json': '4be45bf33e5994846293389f0cc2732354e0a1f9f6d74d02ff939723efe56794', 'val/FP16/0020.json': 'ce962913c9e74268c608933311d7062a12015b504112b89bd6005d692b5deb5b', 'val/FP16/timing.json': '9bb3adc86dbab26544bdc67a3905bf30b0346a09ff818a0f865715f8bf45edfe', 'val/FP32/0000.json': '838b5686072aedf73aaabc70e09165b3386032dee67ec0346a7e4e9f3e0e419d', 'val/FP32/0001.json': '83e7effc790a35638b3e37578258d3d5ae1820810e0ad94dcdacf774c50f833a', 'val/FP32/0002.json': 'a2b71f48961af5192f7528090063cc927fd99d31bbd41f93f278c097ed204852', 'val/FP32/0003.json': '7571fb0dcc0385214c462264e75de05f9493c4fc4ad1df26c8089e108a675954', 'val/FP32/0004.json': '09a46f3685ab5832987528cad7b6d54c4803affa114525bcbe61727f0d11ae34', 'val/FP32/0005.json': '48edf249755e0d15c0284187164d7f0720387700f47d13b300c9780b8526fb37', 'val/FP32/0006.json': 'f0376570d571ef75360de34a01f7cd2dfb0af37f0ac38e8f23fff31027a1a243', 'val/FP32/0007.json': '68d40a28e408004801ab605ce5fb74983407edaf7f509b5288384890475def2e', 'val/FP32/0008.json': '9ab0cf99833f1ea01fca1ab489766d10c490a82fce5abf133297d6822a7f017e', 'val/FP32/0009.json': '6f192c5c53b73781b6507f202b371b85bb083c141e064d9bc823b475fe907797', 'val/FP32/0010.json': 'c62dc0ef4dcc40a92a8b54129d9aff3f2159cb45e6ae71c1262bfaf57037f359', 'val/FP32/0011.json': 'dea1102d9c63fc7c42f845c17b8b61ab97a47cd6ecab91a54c0f83639568e5dc', 'val/FP32/0012.json': 'c705a560b16865db0dce1e4f69632043b0511ea3d8c906c2a1c02b1ec165939f', 'val/FP32/0013.json': '82889b6bba7503783abf512b17b0d81620e821f66d3a56fc985cd228e9bfd66a', 'val/FP32/0014.json': '0b49f26ca1dd5f2aaf18af1c8517b3ef09badd1589bbd12284d9ba137af82d20', 'val/FP32/0015.json': '9fc42b17f7481f4091ceed73eafb6f6e44c678586e204b3c354f9ab7bf1471f9', 'val/FP32/0016.json': '25e88990f84ad0be47b6bc5cf949791e6e41e9d6e954ce05791083b85b64affb', 'val/FP32/0017.json': 'e9db1f6cee7b7d8bd247955e4e9e2fc237136c75674be41583abc35c85087bb1', 'val/FP32/0018.json': 'ab265a47c1971c47a51f5ff912a2522152a9d4c50983bf9f2624637514f1eb3a', 'val/FP32/0019.json': '2cf249b1b2781cdd467f6c2f5c60e65203726a5780ed34b46f2f465d8c70712c', 'val/FP32/0020.json': '6ca56671e545763dd47f7964c69c50701dfae5cb03c66e182410b0e7d8d4967d', 'val/FP32/timing.json': '4accf520c5c2d1243c4d69e9685f2e25f88d8f3fc1b7ca642c8886c15b0fec25', 'val/ap_metrics.csv': 'c2ce5661c76baf8640b0ead3378a7c6c636245aa050f23318a4f8e29c2df9c23', 'val/frame_metrics.csv': '56dffe9b6e2ffc8e6f8d19a7dff56a7e15e32a1686e9f783f9d9ec592a7281c8', 'val/operating_metrics.csv': '78a101888bfd9b408bf99f4adfacaf2d93fc6884022226f268c253f40bc01a7b', 'val/paired_metrics.csv': '12708d1ccab1f1ab7917d8ad452794ef589a0b25d2e672dfcc9d7c0fcbab29df', 'val/paired_summary.csv': '05ca2cf00653bdba919727a04b04a3dc5f7bc6ee02cd3a9834b2094d5d88f3e2', 'val/prediction_membership.csv': '660a5601d5af8384349098ea218a99cf1703cbcfbb4128021c07421b80221db2', 'val/predictions.csv': '61cf4605178843f30e035225537e9e5ee888d300f2fd24243ce19afabb87f31e', 'val/research_results.pkl': 'a7e9d28ebaa5165eb4932d6d5d76124848fa8eabf96a359e820327ec00ca7726', 'val/risk_coverage.csv': '7f12d6b5178eb649022435a1f92425f761b4281de9d9923000a5b3ca1fae57e2', 'val/summary.json': 'f1bdf59426f2510f466cbe844dd15678dd08c6e62f31ee9f9a0b0119616fe88d', 'val/timing_summary.csv': 'adb4b031b09181e1fbd5cd2c28c9474dc957305d4d141e8a38b0a4d4adb2cb6d', 'val/uncertainty_metrics.csv': '64fd5b8f889e2a1f2ec1d6e0ba5fdd147d0f1374f08b09229a93ed42bdb26959'}
EXPECTED_ENV={'cuda': '13.0', 'cudnn': 92801, 'gpu': 'Tesla T4', 'numpy': '2.4.6', 'opencv': '4.14.0', 'python': '3.13.16', 'scipy': '1.16.3', 'sklearn': '1.6.1', 'tf32': False, 'torch': '2.14.1+cu130', 'ultralytics': '8.4.212'}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p); t=p.with_name(p.name+'.tmp'); t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False,default=str)); t.replace(p)
def csvout(p,x):
    p=Path(p); t=p.with_name(p.name+'.tmp'); x.to_csv(t,index=False); t.replace(p)
def show(x):
    from IPython.display import display
    display(x)
def verified(p):
    with zipfile.ZipFile(p) as z:
        m=json.loads(z.read('manifest.json')); h=m['file_hashes']; names=z.namelist()
        require(len(names)==len(set(names)) and set(names)==set(h)|{'manifest.json'},'ZIP member mismatch')
        for n,v in h.items():
            require(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts and '\\' not in n,'unsafe member')
            require(sha(z.read(n))==v,'hash mismatch '+n)
    return m

def load_prior(p):
    require(digest(p)==PRIOR_SHA,'Wrong V13.3B archive bytes; use the audited checkpoint (2).zip, or its identical renamed copy')
    m=verified(p); require(m['status']=='COMPLETE','Prior incomplete')
    with zipfile.ZipFile(p) as z:
        bm=pd.read_csv(z.open('benchmark_manifest.csv'),dtype={'group':str}); raw=pd.read_csv(z.open('person_boxes_original.csv'),dtype={'group':str}); ded=pd.read_csv(z.open('person_boxes_deduplicated.csv'),dtype={'group':str}); dup=pd.read_csv(z.open('cross_split_duplicate_candidates.csv')); sig=json.loads(z.read('signature.json'))['source']; prov=json.loads(z.read('training_provenance.json')); cm=json.loads(z.read('class_mapping.json'))
    require(cm['person_id']==0 and bm.image.is_unique,'class or benchmark mismatch')
    require(bm.groupby('split').size().to_dict()=={'test':607,'val':641},'benchmark split count mismatch')
    require(bm.groupby('split').person_unique.sum().to_dict()=={'test':12627,'val':13260},'GT count mismatch')
    require(bm.groupby('split').person_raw.sum().to_dict()=={'test':12628,'val':13261},'raw GT count mismatch')
    for d,col in [(raw,'person_raw'),(ded,'person_unique')]:
        require((d.class_id==0).all(),'unexpected GT class')
        require(np.array_equal(bm.image.map(d.groupby('image').size()).fillna(0).to_numpy(),bm[col].to_numpy()),'per-image GT count mismatch')
        a=d[['cx','cy','w','h']].to_numpy(); require(np.isfinite(a).all() and (a[:,2:]>0).all() and (a[:,:2]-a[:,2:]/2>=-1e-6).all() and (a[:,:2]+a[:,2:]/2<=1+1e-6).all(),'invalid GT geometry')
    near=dup[(dup.dhash_distance==0)&(dup.phash_distance==0)]
    suspect=set(near.loc[(near.split_a=='train')&(near.split_b=='test'),'image_b'])|set(near.loc[(near.split_b=='train')&(near.split_a=='test'),'image_a'])
    bm['train_hash_collision_candidate']=bm.image.isin(suspect)
    print('[PRIOR VERIFIED]',len(m['file_hashes']),'hashes;',len(bm),'benchmark images;',len(suspect),'test hash-collision candidates')
    return bm.sort_values(['split','group','image']).reset_index(drop=True),raw,ded,sig,prov

def fingerprint(z):
    h=hashlib.sha256()
    for i in z.infolist(): h.update(json.dumps([i.filename,i.file_size,i.CRC,i.compress_size],ensure_ascii=False).encode()); h.update(b'\n')
    return h.hexdigest()
def read_image(z,r):
    b=z.read(r.image); require(sha(b)==r.image_sha256,'image hash mismatch '+r.image)
    require(sha(z.read(r.label))==r.label_sha256,'label hash mismatch '+r.label)
    a=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR); require(a is not None,'decode failure '+r.image)
    return a

def gt_dict(df):
    out={}
    for k,g in df.groupby('image'):
        a=g[['cx','cy','w','h']].to_numpy(float); out[k]=np.column_stack((a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2))
    return out
EMPTY=np.empty((0,4),float)
def iou(a,b):
    a=np.asarray(a).reshape(-1,4); b=np.asarray(b).reshape(-1,4)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])); inter=wh.prod(2)
    ar=(a[:,2:]-a[:,:2]).prod(1); br=(b[:,2:]-b[:,:2]).prod(1)
    return inter/np.maximum(ar[:,None]+br[None,:]-inter,1e-15)
def greedy(p,g,thr):
    # p must be confidence-descending; highest-IoU unmatched GT, one-to-one.
    m=iou(p,g); used=np.zeros(len(g),bool); hits=np.zeros(len(p),bool)
    for j in range(len(p)):
        if not len(g): break
        v=np.where(used,-1,m[j]); k=int(v.argmax())
        if v[k]>=thr: used[k]=True; hits[j]=True
    return hits

def spatial(a,b,thr):
    # Maximum-cardinality valid matches, then highest total IoU.
    m=iou(a,b)
    if not m.size: return np.array([],int),np.array([],int),np.array([],float)
    r,c=linear_sum_assignment(-np.where(m>=thr,1+min(m.shape)+m,0)); keep=m[r,c]>=thr
    return r[keep],c[keep],m[r[keep],c[keep]]

def ap101(records,total):
    if not total: return None
    if not records: return 0.0
    # Deterministic score ordering, ties by image and within-image prediction rank.
    q=sorted(records,key=lambda x:(-x[0],x[1],x[2])); tp=np.cumsum([x[3] for x in q]); rec=tp/total; prec=tp/np.arange(1,len(q)+1)
    env=np.maximum.accumulate(prec[::-1])[::-1]; idx=np.searchsorted(rec,np.linspace(0,1,101),side='left')
    return float(np.where(idx<len(env),env[np.minimum(idx,len(env)-1)],0).mean())

def predictions_for(records,mode,image):
    a=np.asarray(records[(mode,image)]['boxes'],float).reshape(-1,5)
    return a[np.argsort(-a[:,4],kind='stable')]

def evaluate(bm,records,gt,rawgt):
    rows=[]; ap_rows=[]; frame=[]; paired=[]; uncertainty=[]; curves=[]
    subsets=[('all',bm)]+[(str(g),x) for g,x in bm.groupby('group')]
    if (bm.split=='test').all(): subsets.append(('exclude_hash_collision_candidates',bm[~bm.train_hash_collision_candidate]))
    for subset,images in subsets:
      if images.empty: continue
      for policy,gtd in [('deduplicated',gt),('original',rawgt)]:
       for mode in MODES:
        aps=[]; n_gt=sum(len(gtd.get(k,EMPTY)) for k in images.image)
        for iou_t in np.linspace(.5,.95,10):
            events=[]
            for k in images.image:
                p=predictions_for(records,mode,k); hit=greedy(p[:,:4],gtd.get(k,EMPTY),iou_t)
                events.extend((float(s),k,j,int(h)) for j,(s,h) in enumerate(zip(p[:,4],hit)))
            aps.append(ap101(events,n_gt))
        ap_rows.append(dict(split=images.split.iloc[0],subset=subset,policy=policy,precision=mode,images=len(images),gt=n_gt,AP50=aps[0],AP50_95=float(np.mean(aps)) if n_gt else None,method=f'101-point interpolated single-class AP, maxDet={CFG["max_det"]}, floor={CFG["prediction_floor"]}; not official COCO evaluator'))
        for th in CFG['operating_thresholds']:
            local=[]
            for k in images.image:
                p=predictions_for(records,mode,k); p=p[p[:,4]>=th]; g=gtd.get(k,EMPTY); tp=int(greedy(p[:,:4],g,CFG['match_iou']).sum()); n=len(p); t=len(g)
                d=dict(image=k,precision=mode,policy=policy,threshold=th,gt=t,pred=n,tp=tp,fp=n-tp,fn=t-tp,count_error=n-t,confidence_uncertainty=float(1-p[:,4].mean()) if n else 1.0)
                local.append(d)
            df=pd.DataFrame(local); tp=int(df.tp.sum()); fp=int(df.fp.sum()); fn=int(df.fn.sum()); pr=tp/max(1,tp+fp); re=tp/max(1,tp+fn); e=df.count_error.to_numpy()
            rows.append(dict(split=images.split.iloc[0],subset=subset,policy=policy,precision=mode,threshold=th,images=len(df),tp=tp,fp=fp,fn=fn,precision_score=pr,recall=re,f1=2*pr*re/max(pr+re,1e-15),count_mae=float(abs(e).mean()),count_rmse=float(np.sqrt((e**2).mean())),bias=float(e.mean()),exact_count=float((e==0).mean()),within_one=float((abs(e)<=1).mean())))
            if subset=='all': frame.extend(local)
    for r in bm.itertuples(index=False):
        p=predictions_for(records,'FP32',r.image); q=predictions_for(records,'FP16',r.image)
        for th in CFG['operating_thresholds']:
            a=p[p[:,4]>=th]; b=q[q[:,4]>=th]; u,v,mi=spatial(a[:,:4],b[:,:4],CFG['match_iou']); unmatched=len(a)+len(b)-2*len(u); denom=len(a)+len(b)
            paired.append(dict(image=r.image,group=r.group,split=r.split,threshold=th,fp32_count=len(a),fp16_count=len(b),abs_count_difference=abs(len(a)-len(b)),unmatched=unmatched,unmatched_fraction=unmatched/max(1,denom),mean_matched_iou=float(mi.mean()) if len(mi) else None,geometric_uncertainty=float(1-mi.mean()) if len(mi) else float(denom>0),mean_abs_score_delta=float(abs(a[u,4]-b[v,4]).mean()) if len(u) else None))
    f=pd.DataFrame(frame).merge(bm[['image','group','split']],on='image',validate='many_to_one'); pp=pd.DataFrame(paired); joined=f[(f.policy=='deduplicated')&(f.threshold==CFG['primary_threshold'])].merge(pp[pp.threshold==CFG['primary_threshold']],on=['image','threshold'],validate='many_to_one')
    for mode,t in joined.groupby('precision'):
      for outcome,y in [('any_count_error',(t.count_error!=0).astype(int)),('any_detection_error',((t.fp+t.fn)>0).astype(int))]:
       for score in ['confidence_uncertainty','abs_count_difference','unmatched_fraction','geometric_uncertainty']:
        s=t[score].to_numpy(float); yy=y.to_numpy(); n=len(yy); both=len(np.unique(yy))==2
        uncertainty.append(dict(split=bm.split.iloc[0],precision=mode,outcome=outcome,score=score,n=n,positives=int(yy.sum()),prevalence=float(yy.mean()),AUROC=float(roc_auc_score(yy,s)) if both else None,AUPRC=float(average_precision_score(yy,s)) if both else None))
        # Tie-preserving risk-coverage; no arbitrary within-tie ordering.
        for cutoff in np.unique(s):
            keep=s<=cutoff; curves.append(dict(split=bm.split.iloc[0],precision=mode,outcome=outcome,score=score,cutoff=float(cutoff),coverage=float(keep.mean()),risk=float(yy[keep].mean())))
    ps=[]
    for subset,im in subsets:
        for th,t in pp[pp.image.isin(im.image)].groupby('threshold'):
            ps.append(dict(split=bm.split.iloc[0],subset=subset,threshold=th,images=len(t),cross_precision_count_mae=float(t.abs_count_difference.mean()),exact_count_agreement=float((t.abs_count_difference==0).mean()),unmatched=int(t.unmatched.sum()),mean_unmatched_fraction=float(t.unmatched_fraction.mean()),mean_image_matched_iou=float(t.mean_matched_iou.mean()),mean_image_abs_score_delta=float(t.mean_abs_score_delta.mean())))
    return dict(operating_metrics=pd.DataFrame(rows),ap_metrics=pd.DataFrame(ap_rows),frame_metrics=f,paired_metrics=pp,paired_summary=pd.DataFrame(ps),uncertainty_metrics=pd.DataFrame(uncertainty),risk_coverage=pd.DataFrame(curves))

class Store:
    def __init__(self,work,out,sig): self.work=work; self.out=out; self.sig=sig
    def checkpoint(self,status):
        h={p.relative_to(self.work).as_posix():digest(p) for p in sorted(self.work.rglob('*')) if p.is_file() and p.name!='manifest.json' and not p.name.endswith('.tmp')}
        dump(self.work/'manifest.json',dict(schema=SCHEMA,signature=self.sig,status=status,file_hashes=h)); tmp=self.out.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for n in h: z.write(self.work/n,n)
            z.write(self.work/'manifest.json','manifest.json')
        tmp.replace(self.out); print('[CHECKPOINT]',status,round(self.out.stat().st_size/2**20,2),'MiB',flush=True)

def verify_frozen(work):
    for n,h in FROZEN_FILES.items():
        q=Path(work)/n
        require(q.is_file() and digest(q)==h, 'Frozen development artifact missing or changed: '+n)
    print('[DEVELOPMENT VERIFIED]',len(FROZEN_FILES),'frozen artifacts; 1282 completed predictions retained')

def valid_resume(p):
    m=verified(p)
    require(m['schema']==SCHEMA and m['signature']==FROZEN_SIGNATURE, 'Resume signature does not match audited development run')
    require(m['status'] in ('DEVELOPMENT_COMPLETE','IN_PROGRESS','CLASS_REVIEW_PASS','COMPLETE'), 'Resume status not supported')
    require(all(m['file_hashes'].get(n)==h for n,h in FROZEN_FILES.items()), 'Resume does not preserve audited development files')
    return m

def upload_input():
    from google.colab import files
    work=Path(CFG['work']); local=(work/'protocol.json').is_file()
    p=None; resume=None; best=-1
    def inspect(paths):
        nonlocal p,resume,best
        for q in paths:
            q=Path(q)
            if not q.is_file() or q.suffix.lower()!='.zip': continue
            if q.stat().st_size==6691606 and digest(q)==PRIOR_SHA:
                p=q; continue
            if local: continue
            try:
                m=valid_resume(q)
                score=sum(n.startswith('test/') and n.endswith('.json') for n in m['file_hashes'])
                if score>best: resume=q; best=score
            except (RuntimeError,KeyError,ValueError,zipfile.BadZipFile,OSError):
                continue
    candidates=[Path(CFG['prior_zip'])]+([Path(CFG['resume_zip'])] if CFG['resume_zip'] else [])+list(Path('/content').glob('*.zip'))
    inspect(candidates)
    if p is None or (resume is None and not local):
        print('Upload the audited V13.3B ZIP (6.38 MiB) AND the V13.3C development/resume ZIP (8.53 MiB or larger).')
        uploaded=files.upload(); inspect([Path(n).resolve() for n in uploaded]); del uploaded
        # Colab may rename duplicate uploads; inspect the actual saved files too.
        inspect(list(Path('/content').glob('*.zip')))
    require(p is not None,'Audited V13.3B ZIP missing or wrong SHA-256')
    require(local or resume is not None,'Audited V13.3C development/resume ZIP missing or invalid; cannot restart development')
    if local: verify_frozen(work); resume=None
    print('[INPUT]',p.name,'|',resume.name if resume else 'existing verified local state')
    return p,resume

def review(z,bm,work):
    from IPython.display import display, clear_output
    import matplotlib.pyplot as plt
    samples=[]
    for _,g in bm[bm.split=='val'].groupby('group'):
        samples.extend(g.iloc[np.linspace(0,len(g)-1,CFG['review_per_group'],dtype=int)].itertuples(index=False))
    path=work/'class_review.json'
    if path.exists():
        r=json.loads(path.read_text()); require(r['confirmed'] and r['images']==[x.image for x in samples],'review mismatch'); return True
    print('Verify GREEN class 0 boxes are people/full bodies (including occluded persons); ORANGE class 1 boxes are faces. Display only; not exported.')
    for r in samples:
        a=read_image(z,r); h,w=a.shape[:2]
        for line in z.read(r.label).decode('utf-8-sig').splitlines():
            if not line.strip(): continue
            c,x,y,bw,bh=map(float,line.split());
            if int(c) not in (0,1): continue
            cv2.rectangle(a,(int((x-bw/2)*w),int((y-bh/2)*h)),(int((x+bw/2)*w),int((y+bh/2)*h)),(0,210,0) if c==0 else (0,140,255),2)
        fig,ax=plt.subplots(figsize=(15,8)); ax.imshow(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)); ax.set_title(Path(r.image).name+' | green: 0; orange: 1'); ax.axis('off'); plt.show(); plt.close(fig)
    ok=input('If the displayed labels confirm class 0 = person and class 1 = face, type CONFIRM_PERSON: ').strip()=='CONFIRM_PERSON'
    if ok: dump(path,dict(confirmed=True,images=[x.image for x in samples],basis='user visual confirmation on selected development examples; not exhaustive label audit'))
    return ok

def main():
    print('='*80+'\nPRESENCEIQ V13.3C | FROZEN TEST RESUME | GPU | NO TRAINING\n'+'='*80)
    from google.colab import drive,files
    if CFG['mount_drive']: drive.mount('/content/drive')
    prior,resume=upload_input(); bm,raw,ded,source,prov=load_prior(prior); root=Path(CFG['root']); archive=root/CFG['archive']; weight=root/CFG['model']; require(weight.is_file() and digest(weight)==MODEL_SHA,'Model missing or SHA-256 mismatch; do not substitute weights')
    require(archive.stat().st_size==source['archives'][0]['size'],'dataset archive size differs')
    z=zipfile.ZipFile(archive); require(fingerprint(z)==source['archives'][0]['central_directory_sha256'],'dataset central-directory mismatch')
    # Record actual split manifest and historical artifact evidence, without claiming membership proof.
    splitfile=root/source['config']['split_manifest']; require(splitfile.is_file() and digest(splitfile)==source['split_sha256'],'split manifest missing or changed')
    require(CFG['primary_threshold'] in CFG['operating_thresholds'] and all(CFG['prediction_floor']<=t<=1 for t in CFG['operating_thresholds']),'Invalid confidence settings')
    require(CFG['checkpoint_every']>0 and 1<=CFG['review_per_group']<=204 and 1<=CFG['timing_images']<=641 and CFG['timing_repeats']>0,'Invalid batch/review/timing setting')
    print('[MODEL PASS]',MODEL_SHA,'[DATA PASS] archive/split fingerprints')
    import torch
    require(torch.cuda.is_available(),'GPU required: select GPU runtime in Colab; CPU FP16 is not a valid substitute')
    try: ver=md.version('ultralytics')
    except md.PackageNotFoundError: ver=None
    if ver!=CFG['ultralytics_version'] and CFG['install_exact']:
        require('ultralytics' not in sys.modules,'Restart runtime before changing installed Ultralytics version')
        subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics=='+CFG['ultralytics_version']])
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    require(ultralytics.__version__==CFG['ultralytics_version'],'Unexpected Ultralytics version')
    torch.cuda.set_device(CFG['device']); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
    env=dict(gpu=torch.cuda.get_device_name(CFG['device']),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),ultralytics=ultralytics.__version__,numpy=np.__version__,opencv=cv2.__version__,python=sys.version.split()[0],scipy=md.version('scipy'),sklearn=md.version('scikit-learn'),tf32=False)
    protocol=dict(schema=SCHEMA,prior_sha256=PRIOR_SHA,model_sha256=MODEL_SHA,env=env,config={k:v for k,v in CFG.items() if k not in ['root','archive','model','prior_zip','resume_zip','work','output','mount_drive','auto_download','install_exact','allow_test']},ground_truth='deduplicated primary; raw sensitivity; direct JPGs',test_role='previously used benchmark, not independent holdout',provenance='actual historical training membership not established',scores='fixed untrained image-level diagnostic scores; no PATU fitted',ap='single-class 101-point AP using low-floor NMS predictions; see config for maxDet')
    sig=sha(json.dumps(protocol,sort_keys=True,default=str).encode()); work=Path(CFG['work']); out=Path(CFG['output']); work.mkdir(parents=True,exist_ok=True)
    if sig!=FROZEN_SIGNATURE:
        print('[ENV DIFFERENCES]',json.dumps({k:{'expected':v,'actual':env.get(k)} for k,v in EXPECTED_ENV.items() if env.get(k)!=v},indent=2))
        raise RuntimeError('Frozen protocol/environment differs. Use original compatible Tesla T4 runtime; do not weaken this gate.')
    if resume is not None:
        m=valid_resume(resume); require(m['signature']==sig,'Resume protocol/environment mismatch'); require(not any(work.iterdir()),'Resume into empty local working directory or use existing local state without resume_zip')
        with zipfile.ZipFile(resume) as rz: rz.extractall(work)
    if (work/'protocol.json').exists(): require(json.loads((work/'protocol.json').read_text())==json.loads(json.dumps(protocol,default=str)),'Existing run configuration/environment mismatch; use new work directory')
    else: require(not any(work.iterdir()),'Unrecognized existing working directory'); dump(work/'protocol.json',protocol)
    verify_frozen(work)
    store=Store(work,out,sig); csvout(work/'benchmark_manifest.csv',bm)
    evidence=[]
    for r in prov['records']:
        p=Path(r['path']); actual=digest(p) if p.is_file() else None; evidence.append(dict(path=str(p),kind=r['kind'],recorded_sha256=r['sha256'],actual_sha256=actual,match=actual==r['sha256'] if actual else False))
    csvout(work/'provenance_recheck.csv',pd.DataFrame(evidence))
    model_local=Path('/content')/('presenceiq_v13_3c_'+MODEL_SHA[:12]+'.pt'); shutil.copyfile(weight,model_local); require(digest(model_local)==MODEL_SHA,'Local model copy mismatch')
    model=YOLO(str(model_local)); names=model.names; name0=names[0] if isinstance(names,(dict,list)) else None
    require(str(name0).strip().lower() in ('person','people','human'),'Model class 0 is not person: '+str(names)); dump(work/'model_metadata.json',dict(sha256=MODEL_SHA,names=names,training_membership='NOT_ESTABLISHED')); del model; gc.collect()
    if not review(z,bm,work): store.checkpoint('CLASS_REVIEW_REQUIRED'); return
    store.checkpoint('CLASS_REVIEW_PASS'); gt=gt_dict(ded); rawgt=gt_dict(raw)
    def make_model(mode):
        m=YOLO(str(model_local)); half=mode=='FP16'
        # API has transitioned from half to quantize; use installed version's accepted config.
        precision={'quantize':16 if half else 32} if 'quantize' in DEFAULT_CFG_DICT else {'half':half}
        kwargs=dict(device=CFG['device'],imgsz=CFG['imgsz'],conf=CFG['prediction_floor'],iou=CFG['nms_iou'],max_det=CFG['max_det'],classes=[0],rect=True,augment=False,agnostic_nms=False,verbose=False,save=False,save_txt=False,**precision)
        def predict(a):
            torch.cuda.synchronize(); start=time.perf_counter(); r=m.predict(source=a,**kwargs)[0]; torch.cuda.synchronize(); elapsed=(time.perf_counter()-start)*1000
            backend=m.predictor.model; module=getattr(backend,'model',None)
            if not isinstance(module,torch.nn.Module): module=getattr(getattr(backend,'backend',None),'model',None)
            require(isinstance(module,torch.nn.Module),'Cannot verify actual backend parameter precision'); params=[p for p in module.parameters() if p.is_floating_point()]; dtypes={p.dtype for p in params}; expect=torch.float16 if half else torch.float32
            require(all(p.device.type=='cuda' and p.device.index==CFG['device'] for p in params),'Model parameters are not on the selected GPU')
            require(dtypes=={expect},f'Actual model parameter dtype {dtypes} differs from {expect}')
            require(tuple(r.orig_shape)==tuple(a.shape[:2]),'Prediction shape mismatch'); b=r.boxes; xy=b.xyxy.detach().float().cpu().numpy(); sc=b.conf.detach().float().cpu().numpy(); cls=b.cls.detach().cpu().numpy(); require((cls==0).all(),'Non-person prediction returned')
            h,w=a.shape[:2]; xy=xy/np.array([w,h,w,h]); require(np.isfinite(xy).all() and np.isfinite(sc).all() and (xy[:,2:]>=xy[:,:2]).all() and (xy>=-1e-6).all() and (xy<=1+1e-6).all() and (sc>=0).all() and (sc<=1).all(),'Invalid prediction geometry or score')
            return np.column_stack([xy,sc]).tolist(),elapsed,str(expect)
        return m,predict
    for split in ['test']:
        print('[RESUME] Skipping all development inference, timing, and metric recomputation; running frozen test only.')
        part=bm[bm.split==split].copy(); d=work/split; d.mkdir(exist_ok=True)
        if split=='test':
            lock=work/'development_freeze.json'; require(lock.is_file(),'Development freeze missing')
            if not CFG['allow_test']: store.checkpoint('DEVELOPMENT_COMPLETE'); break
            approval=work/'test_approval.json'
            if not approval.exists():
                print('[FREEZE]',digest(lock),'No test-driven threshold or model selection. This is a previously used benchmark.')
                if input('Type RUN_TEST to proceed with the unchanged protocol, or Enter to stop: ').strip()!='RUN_TEST': store.checkpoint('DEVELOPMENT_COMPLETE'); break
                dump(approval,dict(freeze_sha256=digest(lock),approved=True))
            require(json.loads(approval.read_text())==dict(freeze_sha256=digest(lock),approved=True),'Test approval does not match frozen development protocol')
        records={}; timing=[]
        for mode in MODES:
            mode_dir=d/mode; mode_dir.mkdir(exist_ok=True); chunks=[part.iloc[i:i+CFG['checkpoint_every']] for i in range(0,len(part),CFG['checkpoint_every'])]
            missing=any(not (mode_dir/f'{i:04d}.json').exists() for i in range(len(chunks))); timing_path=mode_dir/'timing.json'
            if missing or (split=='val' and not timing_path.exists()):
                m,predict=make_model(mode); warm=read_image(z,part.iloc[0]);
                for _ in range(5): predict(warm)
                if split=='val' and not timing_path.exists():
                    tr=[]; base=int(torch.cuda.memory_allocated()); torch.cuda.reset_peak_memory_stats()
                    for r in part.iloc[np.linspace(0,len(part)-1,CFG['timing_images'],dtype=int)].itertuples(index=False):
                        a=read_image(z,r)
                        for j in range(CFG['timing_repeats']):
                            _,ms,_=predict(a); tr.append(dict(image=r.image,repeat=j,ms=ms))
                    dump(timing_path,dict(records=tr,baseline_allocated_bytes=base,peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),scope='synchronized warmed predict call; decode excluded; not kernel-only; separate model per precision'))
                for i,chunk in enumerate(chunks):
                    path=mode_dir/f'{i:04d}.json'
                    if path.exists(): continue
                    rr=[]
                    for r in chunk.itertuples(index=False):
                        a=read_image(z,r); boxes,ms,dtype=predict(a); rr.append(dict(image=r.image,boxes=boxes,dtype=dtype,latency_ms=ms,shape=list(a.shape[:2])))
                    dump(path,rr); print(f'[{split}/{mode}] {min((i+1)*CFG["checkpoint_every"],len(part))}/{len(part)}',flush=True); store.checkpoint('IN_PROGRESS')
                del predict,m; gc.collect(); torch.cuda.empty_cache()
            for i,chunk in enumerate(chunks):
                rr=json.loads((mode_dir/f'{i:04d}.json').read_text()); require([r['image'] for r in rr]==chunk.image.tolist(),'resume chunk membership mismatch')
                for r in rr: require(r['dtype']==('torch.float16' if mode=='FP16' else 'torch.float32'),'resume precision mismatch'); records[(mode,r['image'])]=r
            if timing_path.exists():
                t=json.loads(timing_path.read_text()); ms=np.array([r['ms'] for r in t['records']]); timing.append(dict(precision=mode,n=len(ms),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),mean_ms=float(ms.mean()),baseline_allocated_bytes=t['baseline_allocated_bytes'],peak_allocated_bytes=t['peak_allocated_bytes']))
        require(len(records)==2*len(part),'incomplete paired predictions')
        tables=evaluate(part,records,gt,rawgt); tables['timing_summary']=pd.DataFrame(timing)
        for k,v in tables.items(): csvout(d/(k+'.csv'),v)
        # Export flat predictions, including separate membership for zero-detection images.
        flat=[]; membership=[]
        for (mode,k),r in records.items():
            membership.append(dict(image=k,precision=mode,detections=len(r['boxes']),dtype=r['dtype'],height=r['shape'][0],width=r['shape'][1]))
            flat.extend(dict(image=k,precision=mode,**dict(zip(BOX+['confidence'],b))) for b in r['boxes'])
        csvout(d/'predictions.csv',pd.DataFrame(flat,columns=['image','precision']+BOX+['confidence'])); csvout(d/'prediction_membership.csv',pd.DataFrame(membership))
        t=d/'research_results.pkl.tmp'; t.write_bytes(pickle.dumps(tables,protocol=4)); t.replace(d/'research_results.pkl')
        dump(d/'summary.json',dict(split=split,images=len(part),paired_predictions=len(records),operating=tables['operating_metrics'].query("subset=='all' and policy=='deduplicated'").to_dict('records'),ap=tables['ap_metrics'].query("subset=='all' and policy=='deduplicated'").to_dict('records'))); print('[RESULT]',split); show(tables['operating_metrics'].query("subset=='all' and policy=='deduplicated'")); show(tables['ap_metrics'].query("subset=='all' and policy=='deduplicated'")); show(tables['paired_summary']); show(tables['uncertainty_metrics']);
        if timing: show(tables['timing_summary'])
        if split=='val':
            freeze=dict(protocol_sha256=sig,development_predictions_sha256=digest(d/'predictions.csv'),development_operating_metrics_sha256=digest(d/'operating_metrics.csv'),primary_threshold=CFG['primary_threshold'],uncertainty_scores=['confidence_uncertainty','abs_count_difference','unmatched_fraction','geometric_uncertainty'],note='Fixed diagnostic evaluation; no threshold fitted or selected from test. No PATU training.')
            lock=work/'development_freeze.json'
            if lock.exists(): require(json.loads(lock.read_text())==freeze,'Development freeze changed')
            else: dump(lock,freeze)
            store.checkpoint('DEVELOPMENT_COMPLETE')
        else:
            verify_frozen(work)
            store.checkpoint('COMPLETE')
    z.close()
    if CFG['auto_download'] and out.exists(): files.download(str(out))

if __name__=='__main__':
    main()
