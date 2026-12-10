# PresenceIQ FINAL-E3A | paired frozen SCUT-HEAD counting | single-cell Colab
from pathlib import Path, PurePosixPath
from collections import Counter
import os, sys, json, hashlib, base64, zlib, zipfile, shutil, tempfile, math, csv, io, time, re, subprocess, importlib.metadata as md

CFG=dict(
    archive=None, input_dir='/content',
    accept_scut_terms=True, # Retains your supplied setting; set False if academic cloud processing is not authorized.
    mount_drive=True, checkpoint_to_drive=True,
    weights=None, # auto: /content/best.pt or existing frozen Drive model
    checkpoint_dir=None, # default compact Drive checkpoint, or local if checkpoint_to_drive=False
    resume=True, checkpoint_every=10, max_new_pairs=None,
    install_dependencies=True, auto_download=True,
    output_dir='/content',
)
VERSION='FINAL-E3A-scut-frozen-v1.0'
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
MODEL_REL='PresenceIQ/AIRC_SMARTCLASS/training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt'
AUDIT_SHA='f7fe8784b950abdb7e28e3395bdf732461bb609c00a52a58cd57a8cc1f5e6ad0'
AUDIT_PLAN_SHA='0fac47dbcfd1307ea751bdab1f5ce25aa6b2865e262e0762067e5b0cbecca882'
PART_SHA={'A':'2a1a0e2a588b10248456fa24abd483d8655aadddbe17628e319cb5e7216a61c9','B':'02afedc58065aca9cb5f28333963a818e37564d75d8420f9bcb94d1e6c340a98'}
DETECTOR=dict(imgsz=640,conf=.25,iou=.70,max_det=300,classes=[0],device=0,verbose=False)
# Embedded immutable compact plan derived from the verified FINAL-E2R archive.
PLAN_B64_PATH=Path(CFG['input_dir'])/'PresenceIQ_FINAL_E3A_private_plan.b64'
PLAN_SHA='b6fd462f53ea4b88b5eeab6da13d988ce6b07f32df57ce8505bef1bab4c28c00'

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def jb(o): return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def atomic(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_bytes(b);os.replace(tmp,p)
def plan_load():
    b=zlib.decompress(base64.b64decode(PLAN_B64_PATH.read_text(encoding='ascii').strip()));require(sha(b)==PLAN_SHA,'Embedded plan fingerprint mismatch')
    p=json.loads(b);require(len(p)==1000 and len({(r['part'],r['id']) for r in p})==1000,'Plan inventory changed')
    for part,n in [('A',499),('B',491)]:
        rr=[r for r in p if r['part']==part];require(len(rr)==500 and sum(r['strict_eligible'] for r in rr)==n,'Plan eligibility mismatch')
    return p

def scan(root):
    ans=[]
    for folder,dirs,files in os.walk(root,followlinks=False):
        depth=len(Path(folder).relative_to(root).parts)
        dirs[:]=[d for d in dirs if d.lower() not in {'drive','sample_data','previous_results','final_results','manuscript','__pycache__'} and not d.startswith('.') and not d.lower().startswith('presenceiq_final_e') and not (Path(folder)/d).is_symlink()] if depth<4 else []
        ans.extend(Path(folder)/n for n in files if n.lower().endswith('.zip'))
    return sorted(ans)
def part_key(n):
    stem=PurePosixPath(n.replace('\\','/')).stem.lower();stem=re.sub(r'\s*\(\d+\)$','',stem);stem=re.sub('[^a-z0-9]','',stem)
    for p in ('a','b'):
        if stem in ('part'+p,'scutheadpart'+p,'scutheadpart'+p+'v10','part'+p+'v10'):return p.upper()
    return None

def locate(cfg):
    root=Path(cfg['input_dir']);paths=[Path(cfg['archive'])] if cfg['archive'] else scan(root)
    sources={p:[] for p in PART_SHA}
    for path in paths:
        if not path.is_file() or not zipfile.is_zipfile(path):continue
        if part_key(path.name):sources[part_key(path.name)].append((path,None));continue
        if re.search(r'FINAL_E\d',path.name,re.I):continue
        with zipfile.ZipFile(path) as z:
            for i in z.infolist():
                if not i.is_dir() and i.filename.lower().endswith('.zip') and part_key(i.filename):sources[part_key(i.filename)].append((path,i.filename))
    for p in PART_SHA:
        require(len(sources[p])==1,f'Need exactly one SCUT Part {p} archive; found {sources[p]}. Upload the combined ZIP or both original SCUT ZIPs. Set archive to an exact path if duplicates exist.')
    return {k:v[0] for k,v in sources.items()}

def materialize(source,part,td):
    path,member=source
    if member is None:p=path
    else:
        p=Path(td)/f'SCUT_{part}.zip'
        with zipfile.ZipFile(path) as z:
            require(sum(i.filename==member for i in z.infolist())==1,'Duplicate nested archive name')
            require(shutil.disk_usage(td).free>z.getinfo(member).file_size+64*2**20,'Insufficient temporary disk')
            with z.open(member) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst,4<<20)
    require(digest(p)==PART_SHA[part],f'SCUT {part} SHA mismatch; use the exact previously audited archive')
    return p

def pkg(k):
    try:return md.version(k)
    except md.PackageNotFoundError:return None

def environment(cfg):
    for name,ver in [('ultralytics','8.4.212'),('lap','0.5.14')]:
        if pkg(name)!=ver:
            require(cfg['install_dependencies'] and name not in sys.modules,f'Restart runtime to install pinned {name}=={ver}')
            subprocess.check_call([sys.executable,'-m','pip','install','-q',f'{name}=={ver}'])
        require(pkg(name)==ver,'Dependency pin mismatch '+name)
    import torch, cv2, numpy as np
    require(torch.cuda.is_available(),'Select T4 GPU runtime; no inference started')
    torch.cuda.set_device(0);torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env={k:pkg(k) for k in ['ultralytics','lap','numpy','scipy','pandas','torch','opencv-python']}
    env.update(python=sys.version.split()[0],cv2=cv2.__version__,gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),tf32=False,torch_threads=1,cv2_threads=1)
    return torch,cv2,np,env

def checked_weights(cfg):
    candidates=[Path(cfg['weights'])] if cfg['weights'] else [Path('/content/best.pt'),Path('/content/drive/MyDrive')/MODEL_REL]
    for p in candidates:
        if p.is_file() and digest(p)==MODEL_SHA:return p
    raise ValueError('Frozen model not found or SHA mismatch. Mount Drive with existing PresenceIQ model or upload the exact best.pt to /content. Checked: '+str(candidates))

def checkpoint_read(p,signature,plan):
    if not p.exists():return []
    wrapper=json.loads(p.read_bytes());body=wrapper['body'];require(sha(jb(body))==wrapper['sha256'],'Checkpoint fingerprint failure')
    require(body['signature']==signature,'Checkpoint environment/protocol mismatch; use a separate checkpoint_dir or restore identical environment. Do not mix runs.')
    rows=body['rows'];require(len(rows)<=len(plan),'Checkpoint longer than plan')
    for r,t in zip(rows,plan):
        require(all(r[k]==t[k] for k in ('part','id','image_sha256','xml_sha256','reference_head_count','strict_eligible')),'Checkpoint plan mismatch')
        for prec in ('fp32','fp16'):
            require(type(r[prec+'_count']) is int and 0<=r[prec+'_count']<=300,'Invalid checkpoint count')
            require(type(r[prec+'_degenerate']) is int and 0<=r[prec+'_degenerate']<=300-r[prec+'_count'],'Invalid rejected box count')
        require(isinstance(r['decoded_bgr_sha256'],str) and len(r['decoded_bgr_sha256'])==64,'Missing pixel fingerprint')
    return rows

def checkpoint_save(p,signature,rows):
    body=dict(signature=signature,rows=rows);atomic(p,jb(dict(body=body,sha256=sha(jb(body)))))

def predict_pair(models,img,torch,np):
    out={}
    for prec,half in [('fp32',False),('fp16',True)]:
        model=models[prec]
        with torch.inference_mode():r=model.predict(img,half=half,**DETECTOR)[0]
        require(bool(model.predictor.model.fp16)==half,'Backend precision mismatch: '+prec)
        arr=r.boxes.data.detach().cpu().float().numpy() if r.boxes is not None else np.empty((0,6))
        require(arr.ndim==2 and arr.shape[1]==6 and len(arr)<=300 and np.isfinite(arr).all(),'Invalid detection output')
        require((arr[:,5]==0).all() and (arr[:,4]>=.25-1e-6).all() and (arr[:,4]<=1+1e-6).all(),'Class/confidence mismatch')
        good=(arr[:,2]>arr[:,0])&(arr[:,3]>arr[:,1]);out[prec+'_count']=int(good.sum());out[prec+'_degenerate']=int((~good).sum());out[prec+'_cap_hit']=bool(len(arr)==300)
    return out

def groups(rows):
    for part in ('A','B'):
        full=[r for r in rows if r['part']==part];strict=[r for r in full if r['strict_eligible']]
        yield part,'strict','all',strict;yield part,'raw_sensitivity','all',full
        for name,rr in [('strict',strict),('raw_sensitivity',full)]:
            seen={};dedup=[]
            for r in rr:
                h=r['image_sha256'];ref=r['reference_head_count']
                if h in seen:require(seen[h]==ref,'Duplicate image reference count conflict');continue
                seen[h]=ref;dedup.append(r)
            yield part,name+'_deduplicated','all',dedup
        for lo,hi,label in [(0,10,'0–10'),(11,25,'11–25'),(26,50,'26–50'),(51,float('inf'),'51+')]:
            yield part,'strict',label,[r for r in strict if lo<=r['reference_head_count']<=hi]

def summarize(rows):
    metrics=[];paired=[]
    for part,subset,density,rr in groups(rows):
        n=len(rr)
        if not n:continue
        for p in ('fp32','fp16'):
            e=[r[p+'_count']-r['reference_head_count'] for r in rr]
            metrics.append(dict(part=part,subset=subset,density=density,precision=p,n=n,reference_mean=sum(r['reference_head_count'] for r in rr)/n,predicted_mean=sum(r[p+'_count'] for r in rr)/n,mae=sum(map(abs,e))/n,rmse=math.sqrt(sum(x*x for x in e)/n),signed_bias=sum(e)/n,exact_count_rate=sum(x==0 for x in e)/n,under_count_rate=sum(x<0 for x in e)/n,over_count_rate=sum(x>0 for x in e)/n,degenerate_rejected=sum(r[p+'_degenerate'] for r in rr),cap_hit_images=sum(r[p+'_cap_hit'] for r in rr)))
        d=[r['fp16_count']-r['fp32_count'] for r in rr];delta=[abs(r['fp16_count']-r['reference_head_count'])-abs(r['fp32_count']-r['reference_head_count']) for r in rr]
        paired.append(dict(part=part,subset=subset,density=density,n=n,count_agreement=sum(x==0 for x in d)/n,mean_abs_precision_difference=sum(map(abs,d))/n,signed_precision_difference=sum(d)/n,fp16_minus_fp32_mae=sum(delta)/n,fp16_win=sum(x<0 for x in delta),tie=sum(x==0 for x in delta),fp16_loss=sum(x>0 for x in delta)))
    return metrics,paired

def csv_bytes(rows):
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return s.getvalue().encode()

def export(cfg,rows,signature,plan):
    require(len(rows)==1000,'No COMPLETE export until all 1000 pairs are present')
    metrics,paired=summarize(rows)
    limitations=['Reference counts are visible annotated heads, not a complete census of all occupants; detector predicts bodies. No body mAP, identity or tracking accuracy inferred.', 'Primary Part A strict 499; separate Part B strict 491; original 500+500 and exact-image deduplication sensitivity. No external threshold tuning.', 'Images may be temporally/source correlated. No independent-image significance claims. No measured end-to-end latency claim in this experiment.', 'Part A one invalid-geometry test entry, Part B nine XML-dimension mismatch entries; retained in sensitivity only. Part B test duplicate and development/test overlap documented; no training on SCUT.', 'Environment may differ from earlier internal experiments; compare precision within this paired run.']
    payload={'protocol.json':jb(signature),'completion.json':jb(dict(status='COMPLETE',pairs=1000,inference_calls=2000,strict_A=499,strict_B=491,limitations=limitations)), 'frame_counts.csv':csv_bytes(rows),'count_metrics.csv':csv_bytes(metrics),'paired_precision.csv':csv_bytes(paired),'frozen_plan.json':jb(plan)}
    dest=Path(cfg['output_dir'])/'PresenceIQ_FINAL_E3A_COMPLETE.zip';dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in payload.items():z.writestr(k,v)
        z.writestr('manifest.json',jb({k:sha(v) for k,v in payload.items()}))
    os.replace(tmp,dest)
    with zipfile.ZipFile(dest) as z:
        require(z.testzip() is None and all(sha(z.read(k))==h for k,h in json.loads(z.read('manifest.json')).items()),'Export verification failure')
    for m in metrics:
        if m['subset']=='strict' and m['density']=='all': print(f"[RESULT] {m['part']} {m['precision']} n={m['n']} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} bias={m['signed_bias']:.4f}")
    print('[FINAL-E3A COMPLETE]',dest,dest.stat().st_size,'bytes',flush=True)
    return dest

def main(cfg=CFG):
    print('PRESENCEIQ FINAL-E3A | GPU | frozen SCUT-HEAD count evaluation',flush=True)
    print('[RUNNER] E3A startup diagnostics R1 | accept_scut_terms =', cfg['accept_scut_terms'], flush=True)
    if not cfg['accept_scut_terms']:
        print('Review https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release#remark and confirm authorized academic cloud processing. Then set accept_scut_terms=True. No data read.');return
    require(type(cfg['checkpoint_every']) is int and cfg['checkpoint_every']>0,'Invalid checkpoint interval')
    require(cfg['max_new_pairs'] is None or type(cfg['max_new_pairs']) is int and cfg['max_new_pairs']>0,'Invalid max_new_pairs')
    import torch
    if not torch.cuda.is_available():
        print('[ACTION REQUIRED] Select T4 GPU in Runtime > Change runtime type, then upload the dataset to the new runtime. No inference run.');return
    print('[GPU READY]',torch.cuda.get_device_name(0),flush=True)
    print('[UPLOAD CHECK]',cfg['input_dir'],flush=True)
    paths=[Path(cfg['archive'])] if cfg['archive'] else scan(Path(cfg['input_dir']))
    if not paths:print('  No ZIP files found in the current runtime.',flush=True)
    for path in paths:
        if path.is_file(): print(f'  {path} | {path.stat().st_size/2**20:.2f} MiB | ZIP structure valid: {zipfile.is_zipfile(path)}',flush=True)
        else: print('  MISSING:',path,flush=True)
    try: sources=locate(cfg)
    except (ValueError, OSError, zipfile.BadZipFile) as e:
        print('[ACTION REQUIRED]',e,flush=True)
        print('Upload PresenceIQ_Final_Research.zip (previously audited 741.99 MiB) to /content using the Files sidebar. Wait for upload completion. Alternatively upload both unchanged SCUT_HEAD_Part_A.zip and SCUT_HEAD_Part_B.zip. Rerun THIS cell. No audit repetition or inference has run.',flush=True)
        return
    for part,(path,member) in sources.items():print('[FOUND]',part,path,member or '(separate archive)',flush=True)
    if cfg['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    if cfg['checkpoint_to_drive'] and not Path('/content/drive/MyDrive').is_dir():print('[ACTION REQUIRED] Mount Drive for small checkpoints, or set checkpoint_to_drive=False for temporary local resume.');return
    try: weights=checked_weights(cfg)
    except ValueError as e:print('[ACTION REQUIRED]',e);return
    plan=plan_load();torch,cv2,np,env=environment(cfg)
    signature=dict(version=VERSION,plan_sha256=PLAN_SHA,audit_archive_sha256=AUDIT_SHA,audit_plan_sha256=AUDIT_PLAN_SHA,model_sha256=MODEL_SHA,part_sha256=PART_SHA,detector=DETECTOR,environment=env,training=False,external_tuning=False,decode='cv2.IMREAD_COLOR; verified dimensions; same BGR array for both modes',reference='visible head annotations',primary='A strict',supplementary='B strict',sensitivity='raw counts and deduplicated entries')
    root=Path(cfg['checkpoint_dir'] or ('/content/drive/MyDrive/PresenceIQ/FINAL_E3A' if cfg['checkpoint_to_drive'] else '/content/PresenceIQ_E3A_checkpoint'));root.mkdir(parents=True,exist_ok=True);cp=root/'pairs.json'
    require(cfg['resume'] or not cp.exists(),'Existing checkpoint; keep resume=True or set a new checkpoint_dir')
    rows=checkpoint_read(cp,signature,plan);print('[RESUME]',len(rows),'/1000 paired images; GPU',env['gpu'],flush=True)
    if len(rows)<1000:
        from ultralytics import YOLO
        # Materialize each original SCUT archive one at a time; no extracted images saved.
        with tempfile.TemporaryDirectory(prefix='presenceiq_e3a_',dir='/content') as td:
            local=Path(td)/'best.pt';shutil.copyfile(weights,local);require(digest(local)==MODEL_SHA,'Local model hash mismatch')
            models={p:YOLO(str(local)) for p in ('fp32','fp16')};require(all(m.names[0].lower()=='person' for m in models.values()),'Class 0 not person')
            new=0
            try:
                for part in ('A','B'):
                    if all(t['part']!=part for t in plan[len(rows):]):continue
                    p=materialize(sources[part],part,td);print('[PIN PASS] SCUT',part,flush=True)
                    with zipfile.ZipFile(p) as z:
                        for t in plan[len(rows):]:
                            if t['part']!=part:break
                            if cfg['max_new_pairs'] is not None and new>=cfg['max_new_pairs']:
                                print('[PAUSED]',len(rows),'/1000; rerun same cell to resume',flush=True);return
                            imgbytes=z.read(t['image_member']);xml=z.read(t['xml_member']);require(sha(imgbytes)==t['image_sha256'] and sha(xml)==t['xml_sha256'],'Audited image/XML changed '+t['id'])
                            img=cv2.imdecode(np.frombuffer(imgbytes,np.uint8),cv2.IMREAD_COLOR);require(img is not None and img.shape==(t['height'],t['width'],3),'Decoded image shape mismatch '+t['id'])
                            rec={k:t[k] for k in ('part','id','image_sha256','xml_sha256','reference_head_count','strict_eligible')};rec['decoded_bgr_sha256']=sha(img.tobytes());rec.update(predict_pair(models,img,torch,np));rows.append(rec);new+=1
                            if len(rows)%cfg['checkpoint_every']==0 or len(rows)==1000:checkpoint_save(cp,signature,rows);print('[PAIR]',len(rows),'/1000',flush=True)
                    if sources[part][1] is not None:p.unlink()
            finally:checkpoint_save(cp,signature,rows)
    dest=export(cfg,rows,signature,plan)
    if cfg['checkpoint_to_drive']:atomic(root/dest.name,dest.read_bytes())
    if cfg['auto_download']:
        try:
            from google.colab import files
            files.download(str(dest))
        except Exception as e:print('Download manually from Files sidebar:',e)
    return dest
if __name__=='__main__':main()
