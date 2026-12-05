# PresenceIQ V13.3A — single-cell, read-only ground-truth audit
from pathlib import Path, PurePosixPath
import zipfile, hashlib, json, re, csv, io, math, os, shutil, tempfile, time, pickle
from collections import Counter, defaultdict
import pandas as pd
import numpy as np

# EDIT ONLY HERE
CFG = dict(root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    archive_paths=['downloads/part1/part1.zip'],
    split_manifest='reports/part1_preparation_v7/video_grouped_split_manifest.csv',
    work_dir='/content/presenceiq_v13_3a', output='/content/PresenceIQ_V13_3A_checkpoint.zip',
    full_archive_sha256=False, batch_size=250, video_probe=True, probe_groups=['001','006'],
    probe_images_per_video=3, probe_max_candidates=60, probe_mae_limit=3.0, probe_margin=0.5,
    mount_drive=True, ask_resume=False, auto_download=True)
CLASS_NAMES={0:'person',1:'face',2:'status',3:'mode',4:'fan_lv',5:'temp'} # prior visually verified mapping; verify metadata separately
PRIOR_SPLIT={**{g:'train' for g in '002 003 004 005 007 008 009 010 011 014 015 016'.split()},
             '001':'val','012':'val','006':'test','013':'test','017':'test'}
IMG={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}; VID={'.avi','.mp4','.mov','.mkv','.mpeg','.mpg','.wmv'}

def jdump(p,obj):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)); t.replace(p)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def ext(n): return PurePosixPath(n).suffix.lower()
def stem(n): return PurePosixPath(n.replace('\\','/')).stem.lower()
def clean(n): return n.replace('\\','/')
def norm(n): return re.sub('[^a-z0-9]','',str(n).lower())
def show(df):
    try:
        from IPython.display import display
        display(df)
    except ImportError: print(df.to_string(index=False))
def write_df(p, rows, columns=None):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); pd.DataFrame(rows,columns=columns).to_csv(t,index=False); t.replace(p)
def zip_fingerprint(z):
    h=hashlib.sha256()
    for i in z.infolist():
        h.update(json.dumps([i.filename,i.file_size,i.CRC,i.compress_size],ensure_ascii=False).encode());h.update(b'\n')
    return h.hexdigest()
def group_of(n, groups):
    # Exact parent component or leading token, never a random numeric token in the frame suffix.
    p=PurePosixPath(clean(n)); s=p.stem.lower(); hits=[]
    for g in groups:
        if s==g or re.match(r'^'+re.escape(g)+r'(?:[^0-9]|$)',s) or g in [x.lower() for x in p.parts[:-1]]:
            hits.append(g)
    return hits[0] if len(hits)==1 else ''
def label_read(z,n):
    out=dict(rows=0,valid_yolo_rows=0,invalid_rows=0,non_yolo_rows=0,person_boxes=0,face_boxes=0,class_counts={},out_of_bounds=0,duplicate_rows=0,error='')
    seen=set(); counts=Counter()
    try: lines=z.read(n).decode('utf-8-sig').splitlines()
    except Exception as e: out['error']=str(e);return out
    for line in lines:
        if not line.strip(): continue
        out['rows']+=1; a=line.split()
        if len(a)!=5: out['non_yolo_rows']+=1;continue
        try:
            c,x,y,w,h=map(float,a)
            if not all(math.isfinite(v) for v in (c,x,y,w,h)) or c<0 or c!=int(c) or not(0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1): raise ValueError('bad YOLO values')
            c=int(c)
            if min(x-w/2,y-h/2)<-1e-5 or max(x+w/2,y+h/2)>1+1e-5:out['out_of_bounds']+=1
            key=(c,x,y,w,h)
            if key in seen:out['duplicate_rows']+=1
            seen.add(key); counts[c]+=1;out['valid_yolo_rows']+=1
        except (ValueError,OverflowError):out['invalid_rows']+=1
    out.update(class_counts=dict(counts),person_boxes=counts[0],face_boxes=counts[1]);return out

def read_split(p):
    if not p.exists(): return None,{},'manifest_missing',[]
    df=pd.read_csv(p,dtype=str,keep_default_na=False); cols=list(df.columns); lookup={norm(c):c for c in cols}
    def pick(names):return next((lookup[n] for n in names if n in lookup),None)
    sc=pick(['split','subset','partition','set','dataset split'.replace(' ','')]); ic=pick(['image','imagepath','imagesrc','imagefile','imagefilename','imagemember','imagezipmember','imagezip','imagename','imagearchivepath','filename','filepath','imageentry','imgpath','imgname','sourceimage','sourceimagepath','imagearcname','imagezipname','imagearchive','imagekey','imageid','imagezipentry','imagezipath','imagezipfilepath'])
    gc=pick(['group','groupid','videogroup','videogroupid','video','videoid','clip','clipid','sequence','sequenceid','sourcevideo'])
    if not sc:
        # Detect a unique column containing only split labels (plus empty values).
        cand=[c for c in cols if set(df[c].str.lower().str.strip())-set(['','train','training','val','valid','validation','test','testing'])==set() and df[c].str.strip().ne('').any()]
        if len(cand)==1:sc=cand[0]
    if not ic:
        cand=[c for c in cols if len(df) and df[c].map(lambda x:ext(clean(x)) in IMG).mean()>.8]
        if len(cand)==1:ic=cand[0]
    if not sc or not (ic or gc):return df,{},'unrecognized_columns',cols
    mapping=defaultdict(set); gmap=defaultdict(set); image_groups=defaultdict(set)
    for _,r in df.iterrows():
        s=r[sc].strip().lower(); s={'training':'train','valid':'val','validation':'val','testing':'test'}.get(s,s)
        if s not in ['train','val','test']: continue
        if ic and r[ic]:mapping[stem(r[ic])].add(s)
        if gc and r[gc]:
            g=stem(r[gc]);g=g.zfill(3) if g.isdigit() else g;gmap[g].add(s)
            if ic and r[ic]:image_groups[stem(r[ic])].add(g)
    return df,{'image':dict(mapping),'group':dict(gmap),'image_groups':dict(image_groups),'columns':{'split':sc,'image':ic,'group':gc}},'parsed',cols

def checkpoint(work,out,status,signature,extra=None):
    manifest={'status':status,'signature':signature,'settings':CFG,'file_hashes':{},'note':'Central-directory fingerprint is not a full archive SHA256; label member CRC is checked when read.'}
    if extra:manifest.update(extra)
    for p in sorted(work.rglob('*')):
        if p.is_file() and p.name not in ['manifest.json'] and not p.name.endswith('.tmp'):
            manifest['file_hashes'][str(p.relative_to(work))]=digest(p)
    jdump(work/'manifest.json',manifest);tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'): z.write(p,str(p.relative_to(work)))
    tmp.replace(out);print(f'[CHECKPOINT] {status} | {out.stat().st_size/2**20:.2f} MiB',flush=True)

def restore(work, path, sig):
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))
        if m['signature']!=sig:raise RuntimeError('Resume signature differs; use clean run.')
        for n,h in m['file_hashes'].items():
            p=PurePosixPath(n)
            if p.is_absolute() or '..' in p.parts:raise ValueError('unsafe resume path')
            b=z.read(n)
            if hashlib.sha256(b).hexdigest()!=h:raise ValueError('resume hash mismatch '+n)
            dest=work/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)

def probe_video(z,video,images,group,cfg):
    # Local temporary video only; no frame images written. Candidate matches are diagnostic, not proof of global mapping.
    import cv2
    results=[]; info={'group':group,'video_member':video,'status':'not_run'}
    with tempfile.TemporaryDirectory(prefix='presenceiq_gt_') as td:
        p=Path(td)/('video'+ext(video)); required=z.getinfo(video).file_size
        if shutil.disk_usage(td).free<required+(128<<20):return info|{'status':'insufficient_local_disk'},[]
        print('[VIDEO PROBE] extracting temporarily',group,round(required/2**20),'MiB',flush=True)
        with z.open(video) as src, p.open('wb') as dst:shutil.copyfileobj(src,dst,8<<20)
        cap=cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened():return info|{'status':'decode_failed'},[]
            fps=float(cap.get(cv2.CAP_PROP_FPS)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            info.update(status='probed',fps=fps,frames=n,width=w,height=h)
            if not math.isfinite(fps) or fps<=0 or n<=0:return info|{'status':'invalid_video_metadata'},[]
            # Natural sort only suggests ordinal candidates; never accepted without image comparison.
            def natural(s):return [(0,int(v)) if v.isdigit() else (1,v.lower()) for v in re.split(r'(\d+)',s)]
            images=sorted(images,key=natural); indices=np.unique(np.linspace(0,len(images)-1,min(len(images),cfg['probe_images_per_video']),dtype=int)) if images else []
            def tiny(im):return cv2.resize(im,(160,90),interpolation=cv2.INTER_AREA).astype(np.float32)
            for idx in indices:
                name=images[idx]; im=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
                if im is None:results.append(dict(group=group,image=name,status='image_decode_failed'));continue
                target=tiny(im); s=stem(name); rem=re.sub(r'^'+re.escape(group)+r'(?:[^0-9]*)','',s); nums=[int(x) for x in re.findall(r'\d+',rem)]
                seeds={round(idx*3*fps),round((idx+1)*3*fps)}
                for v in nums[-3:]:seeds.update([v,v-1,round(v*fps),round(v*3*fps),round((v-1)*3*fps),round(v*fps/1000)])
                candidates=sorted({v+d for v in seeds for d in [-1,0,1] if 0<=v+d<n})[:cfg['probe_max_candidates']]
                scores=[]
                for k in candidates:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,k); ok,frame=cap.read(); nextpos=cap.get(cv2.CAP_PROP_POS_FRAMES)
                    if ok and frame is not None and abs(nextpos-(k+1))<.5:
                        scores.append((float(np.mean(np.abs(target-tiny(frame)))),k))
                scores.sort(); best=scores[0] if scores else (float('nan'),None)
                second=scores[1][0] if len(scores)>1 else float('nan')
                # Near-adjacent duplicate frames may be indistinguishable; never call these verified exact correspondence.
                status='candidate_strong' if len(scores)>1 and best[0]<=cfg['probe_mae_limit'] and second-best[0]>=cfg['probe_margin'] else 'ambiguous_or_unmatched'
                results.append(dict(group=group,image=name,status=status,candidate_source_frame_zero_based=best[1],best_mae=best[0],second_mae=second,candidates_tested=len(scores),image_width=im.shape[1],image_height=im.shape[0]))
        finally:cap.release()
    return info,results

def main(cfg=CFG):
    print('='*75+'\nPRESENCEIQ V13.3A | GROUND-TRUTH AUDIT | READ-ONLY DRIVE | NO INFERENCE\n'+'='*75)
    root=Path(cfg['root']);work=Path(cfg['work_dir']);out=Path(cfg['output']);work.mkdir(parents=True,exist_ok=True);out.parent.mkdir(parents=True,exist_ok=True)
    try:from google.colab import drive,files; colab=True
    except ImportError:colab=False
    if colab and cfg['mount_drive'] and not root.exists():drive.mount('/content/drive')
    paths=[root/p for p in cfg['archive_paths']]; missing=[str(p) for p in paths if not p.is_file()]
    if missing: print('[MISSING ARCHIVE]',missing);print('Edit CFG archive_paths. No data downloaded.');return
    sp=root/cfg['split_manifest']; split,sm,ss,cols=read_split(sp)
    sigdata={'schema':'V13.3A-v1','config':{k:v for k,v in cfg.items() if k not in ['ask_resume','auto_download','work_dir','output','mount_drive']},'split_sha256':digest(sp) if sp.exists() else None,'archives':[]}
    for p in paths:
        with zipfile.ZipFile(p) as z: sigdata['archives'].append(dict(path=str(p),size=p.stat().st_size,central_directory_sha256=zip_fingerprint(z),archive_sha256=digest(p) if cfg['full_archive_sha256'] else None))
    sig=hashlib.sha256(json.dumps(sigdata,sort_keys=True).encode()).hexdigest()
    if colab and cfg['ask_resume']:
        print('Optional: upload previous V13.3A ZIP (cancel to start fresh).'); uploads=files.upload()
        if uploads:
            rp=Path(next(iter(uploads)));restore(work,rp,sig)
    if (work/'signature.json').exists():
        if json.loads((work/'signature.json').read_text())['signature']!=sig:raise RuntimeError('Different audit configuration or source. Choose a new work_dir.')
    elif any(work.iterdir()): raise RuntimeError('Existing unrecognized work directory; choose a new work_dir.')
    jdump(work/'signature.json',{'signature':sig,'source':sigdata});jdump(work/'split_schema.json',{'status':ss,'columns':cols,'selected_columns':sm.get('columns',{}),'manifest_path':str(sp),'prior_split_reference':PRIOR_SPLIT,'class_mapping_prior':CLASS_NAMES})
    print('[SPLIT MANIFEST]',ss,cols,flush=True)
    rows=[]; inventories=[]; metadata=[]; videos=[]; probes=[]; split_issues=[]; orphan=[]
    for ai,p in enumerate(paths):
        with zipfile.ZipFile(p) as z:
            names=[i.filename for i in z.infolist() if not i.is_dir()]; images=[n for n in names if ext(n) in IMG]; vids=[n for n in names if ext(n) in VID]; groups=sorted(set(stem(n) for n in vids)); txt=[n for n in names if ext(n)=='.txt']; labs=defaultdict(list)
            for n in txt:labs[stem(n)].append(n)
            image_stems=Counter(stem(n) for n in images); used=set(); inventory=dict(archive=ai,path=str(p),files=len(names),images=len(images),videos=len(vids),txt=len(txt),duplicate_image_stem_groups=sum(v>1 for v in image_stems.values()),duplicate_archive_member_names=len(names)-len(set(names)))
            if inventory['duplicate_archive_member_names']:raise RuntimeError('Duplicate ZIP member names; cannot audit unambiguously.')
            print('[ARCHIVE]',inventory,flush=True)
            cache=work/f'labels_{ai}.json'; saved=json.loads(cache.read_text()) if cache.exists() else {}; ar=[]
            for idx,n in enumerate(images):
                key=stem(n); candidates=labs.get(key,[]); g=group_of(n,groups); mg=sm.get('image_groups',{}).get(key,set());
                if not g and len(mg)==1 and next(iter(mg)) in groups:g=next(iter(mg))
                ms=sm.get('image',{}).get(key,set()); gs=sm.get('group',{}).get(g,set());
                if ms and gs and ms!=gs:split_issues.append(dict(archive=ai,image=n,group=g,issue='image_group_split_conflict',image_splits='|'.join(sorted(ms)),group_splits='|'.join(sorted(gs))))
                evidence=ms|gs; actual=next(iter(evidence)) if len(evidence)==1 else 'conflict' if evidence else 'unverified'
                # Never assign the prior split as verified when the manifest is unavailable.
                rec=dict(archive=ai,image=n,stem=key,group=g,split=actual,split_evidence='image_manifest' if ms else 'group_manifest' if gs else 'none',prior_expected_split=PRIOR_SPLIT.get(g,'unknown'),label='',label_status='missing',image_crc=z.getinfo(n).CRC, image_size=z.getinfo(n).file_size)
                if len(candidates)==1 and image_stems[key]==1:
                    l=candidates[0];used.add(l);rec['label']=l
                    if l not in saved:saved[l]=label_read(z,l)
                    a=saved[l];rec.update(a);rec['class_counts']=json.dumps(a['class_counts'],sort_keys=True);rec['label_status']='read_error' if a['error'] else 'invalid_or_other_format' if a['invalid_rows'] or a['non_yolo_rows'] else 'empty_label' if not a['rows'] else 'yolo_detection_candidate'
                elif candidates:rec['label_status']='ambiguous_stem'
                ar.append(rec)
                if (idx+1)%cfg['batch_size']==0:
                    jdump(cache,saved);print(f'  labels {idx+1}/{len(images)}',flush=True)
                    if (idx+1)%(cfg['batch_size']*4)==0:checkpoint(work,out,'LABEL_BATCH_PROGRESS',sig)
            jdump(cache,saved);rows.extend(ar);inventory['matched_labels']=len(used);inventories.append(inventory)
            orphan.extend(dict(archive=ai,member=n,reason='unpaired_txt_candidate_not_assumed_label') for n in txt if n not in used)
            for n in names:
                if ext(n) in {'.csv','.json','.xml','.yaml','.yml','.mat','.xlsx','.parquet','.tsv'} or (ext(n)=='.txt' and n not in used):
                    entry=dict(archive=ai,member=n,size=z.getinfo(n).file_size,format=ext(n),schema='',possible_track_id=False)
                    try:
                        if entry['size']<=4*2**20:
                            b=z.read(n)
                            if ext(n) in {'.csv','.tsv'}:
                                d=pd.read_csv(io.BytesIO(b),sep='\t' if ext(n)=='.tsv' else ',',nrows=10);entry['schema']='|'.join(map(str,d.columns));entry['possible_track_id']=any(norm(c) in {'trackid','trackletid','objectid','instanceid','identityid','personid'} for c in d.columns)
                            elif ext(n)=='.json':
                                obj=json.loads(b); keys=list(obj.keys()) if isinstance(obj,dict) else list(obj[0].keys()) if isinstance(obj,list) and obj and isinstance(obj[0],dict) else [];entry['schema']='|'.join(map(str,keys));entry['possible_track_id']=bool(re.search(rb'"(?:track_id|trackid|tracklet_id|object_id|instance_id)"\s*:',b,re.I))
                            elif ext(n)=='.xml':entry['possible_track_id']=bool(re.search(rb'<track\b|track_id\s*=',b,re.I));entry['schema']='XML candidate; manual review'
                    except Exception as e:entry['schema']='unparsed: '+type(e).__name__
                    metadata.append(entry)
            for v in vids:videos.append(dict(archive=ai,video_member=v,group=stem(v),size=z.getinfo(v).file_size))
            write_df(work/'archive_inventory.csv',inventories);write_df(work/'image_label_audit.csv',rows);write_df(work/'metadata_inventory.csv',metadata);write_df(work/'video_inventory.csv',videos)
            checkpoint(work,out,'LABEL_AUDIT_PROGRESS',sig)
            if cfg['video_probe']:
                for g in cfg['probe_groups']:
                    v=[n for n in vids if stem(n)==g]
                    if len(v)!=1:continue
                    pc=work/f'probe_{ai}_{g}.json'
                    if pc.exists():r=json.loads(pc.read_text());info,pr=r['video'],r['matches']
                    else:
                        try:info,pr=probe_video(z,v[0],[r['image'] for r in ar if r['group']==g],g,cfg)
                        except Exception as e:info,pr=dict(group=g,video_member=v[0],status='probe_error',error=str(e)),[]
                        jdump(pc,{'video':info,'matches':pr})
                    probes.extend([dict(archive=ai,**r) for r in pr]);videos.extend([dict(archive=ai,**info)])
                    print('[PROBE]',g,info.get('status'),Counter(r['status'] for r in pr),flush=True);checkpoint(work,out,'VIDEO_PROBE_PROGRESS',sig)
    if not rows:
        checkpoint(work,out,'NO_IMAGES_FOUND',sig);print('[STOP] No supported image members in configured archives.');return
    df=pd.DataFrame(rows); write_df(work/'image_label_audit.csv',rows);write_df(work/'archive_inventory.csv',inventories);write_df(work/'video_inventory.csv',videos);write_df(work/'metadata_inventory.csv',metadata);write_df(work/'video_probe_matches.csv',probes, None if probes else ['archive','group','image','status']);write_df(work/'orphan_txt.csv',orphan,None if orphan else ['archive','member','reason'])
    group_summary=df.groupby(['archive','group','split'],dropna=False).agg(images=('image','size'),yolo_candidate=('label_status',lambda s:(s=='yolo_detection_candidate').sum()),empty_labels=('label_status',lambda s:(s=='empty_label').sum())).reset_index()
    group_summary.to_csv(work/'group_split_summary.csv',index=False)
    plan=[]
    for _,g in group_summary.iterrows():
        role='development_only' if g['split'] in {'train','val'} else 'candidate_held_out_verify_model_provenance' if g['split']=='test' else 'split_unconfirmed'
        if g['group']=='001':role='development_only_prior_precision_experiments'
        plan.append(dict(archive=g['archive'],group=g['group'],split=g['split'],role=role,images=g['images'],detection_label_candidates=g['yolo_candidate'],mot_identity_ground_truth='not_established',next_action='verify class semantics and exact source-frame alignment; independently annotate contiguous tracking windows if IDs absent'))
    write_df(work/'annotation_plan.csv',plan)
    for (a,g),d in df[df.group!=''].groupby(['archive','group']):
        s=set(d.split)&{'train','val','test'}
        if len(s)>1:split_issues.append(dict(archive=a,group=g,issue='video_group_multiple_splits',image_splits='|'.join(sorted(s))))
    for _,r in df.iterrows():
        if r['split'] in {'train','val','test'} and r['prior_expected_split']!='unknown' and r['split']!=r['prior_expected_split']:split_issues.append(dict(archive=r.archive,image=r.image,group=r.group,issue='prior_split_mismatch',image_splits=r['split'],group_splits=r['prior_expected_split']))
    # CRC+size is only a duplicate candidate, not a cryptographic proof. No full image decode needed.
    for (_, _),d in df.groupby(['image_crc','image_size']):
        s=set(d.split)&{'train','val','test'}
        if len(s)>1:split_issues.append(dict(issue='cross_split_crc_size_candidate',image='|'.join(d.image),image_splits='|'.join(sorted(s))))
    write_df(work/'split_issues.csv',split_issues,None if split_issues else ['archive','image','group','issue','image_splits','group_splits'])
    cc=Counter()
    for r in rows:
        if 'class_counts' in r:cc.update({int(k):v for k,v in json.loads(r['class_counts']).items()})
    write_df(work/'class_summary.csv',[dict(class_id=k,prior_class_name=CLASS_NAMES.get(k,'unknown'),boxes=v) for k,v in sorted(cc.items())],['class_id','prior_class_name','boxes'])
    summary=dict(images=len(df),label_status=df.label_status.value_counts().to_dict(),split_status=df.split.value_counts().to_dict(),unknown_group=int((df.group=='').sum()),split_issues=len(split_issues),person_boxes_using_prior_mapping=cc[0],class_counts=dict(cc),track_id_metadata_candidates=sum(r['possible_track_id'] for r in metadata),video_probe_status=dict(Counter(r['status'] for r in probes)),ground_truth_mot='NOT_ESTABLISHED',image_video_exact_mapping='NOT_ESTABLISHED',training_model_provenance='NOT_ESTABLISHED',note='YOLO detection candidate labels are not persistent track identities. Empty labels require verification. Group split manifest is not proof of actual model training inputs. Probe candidates are not confirmed exact source-frame matches. No annotations generated.')
    jdump(work/'summary.json',summary)
    with open(work/'research_results.pkl','wb') as f:pickle.dump({'summary':summary,'group_split_summary':group_summary.to_dict('records'),'class_counts':dict(cc),'probe_matches':probes,'split_issues':split_issues},f)
    print('\n[FINAL] Dataset label status');show(pd.DataFrame(list(summary['label_status'].items()),columns=['status','images']));print('\n[FINAL] Split and video groups');show(group_summary);print('\n[FINAL] Summary');print(json.dumps(summary,indent=2,default=str));checkpoint(work,out,'COMPLETE',sig,{'summary':summary})
    if colab and cfg['auto_download']:files.download(str(out))

if __name__=='__main__':main()
