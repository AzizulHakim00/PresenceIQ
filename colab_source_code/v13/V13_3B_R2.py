# PresenceIQ V13.3B — single-cell ground truth verification, read-only Drive
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
import os, io, re, json, hashlib, zipfile, shutil, tempfile, pickle, math, itertools
import pandas as pd
import numpy as np
import cv2

# EDIT ONLY HERE. Outputs are local; nothing is written to Drive.
CFG = dict(root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    archive='downloads/part1/part1.zip', split_manifest='reports/part1_preparation_v7/video_grouped_split_manifest.csv',
    prior_zip='/content/PresenceIQ_V13_3A_checkpoint.zip', resume_zip='',
    work='/content/presenceiq_v13_3b_r2', output='/content/PresenceIQ_V13_3B_checkpoint.zip',
    mount_drive=True, auto_download=True, probes_per_other_video=9, probe_all_test=True,
    sample_interval_sec=3.0, neighbor_offsets=[-15,-2,-1,0,1,2,15],
    thumb_mae_limit=3.0, full_mae_limit=8.0, min_thumb_margin=0.02, min_full_margin=0.05,
    dhash_max=5, phash_max=8, near_candidates_per_image_per_split=3,
    provenance_dirs=['training_runs','reports'], provenance_max_files=2000,
    model_paths=[], expected_model_sha256='', mot_window_seconds=12, mot_windows_per_group=2)
SCHEMA='V13.3B-v2'

def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False,default=str)); t.replace(p)
def csvout(p,rows,cols=None):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); pd.DataFrame(rows,columns=cols).to_csv(t,index=False); t.replace(p)
def show(x):
    try:
        from IPython.display import display
        display(x)
    except ImportError: print(x)
def fingerprint(z):
    h=hashlib.sha256()
    for i in z.infolist(): h.update(json.dumps([i.filename,i.file_size,i.CRC,i.compress_size],ensure_ascii=False).encode());h.update(b'\n')
    return h.hexdigest()
def safe(n):
    p=PurePosixPath(n)
    return not p.is_absolute() and '..' not in p.parts and '\\' not in n

def verified_zip(p):
    with zipfile.ZipFile(p) as z:
        assert len(z.namelist())==len(set(z.namelist())), 'duplicate ZIP members'
        m=json.loads(z.read('manifest.json')); hashes=m['file_hashes']
        assert set(z.namelist())==set(hashes)|{'manifest.json'}, 'unlisted members'
        for n,h in hashes.items():
            assert safe(n) and sha(z.read(n))==h, 'hash/path mismatch: '+n
    return m

def checkpoint(work,out,sig,status):
    hashes={p.relative_to(work).as_posix():digest(p) for p in sorted(work.rglob('*')) if p.is_file() and p.name!='manifest.json' and not p.name.endswith('.tmp')}
    dump(work/'manifest.json',dict(schema=SCHEMA,signature=sig,status=status,file_hashes=hashes))
    temp=out.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for n in sorted(hashes): z.write(work/n,n)
        z.write(work/'manifest.json','manifest.json')
    temp.replace(out); print(f'[CHECKPOINT] {status} | {out.stat().st_size/2**20:.2f} MiB',flush=True)

def get_prior(path):
    m=verified_zip(path); assert m['status']=='COMPLETE', 'V13.3A not complete'
    with zipfile.ZipFile(path) as z:
        s=json.loads(z.read('signature.json'))['source']; a=pd.read_csv(z.open('image_label_audit.csv'),dtype=str,keep_default_na=False); v=pd.read_csv(z.open('video_inventory.csv'),dtype=str,keep_default_na=False)
    # V13.3A contains inventory rows plus repeated probe metadata for 001 and 006.
    v=v[['group','video_member']].drop_duplicates().reset_index(drop=True)
    assert len(s['archives'])==1 and a['image'].is_unique and v['group'].is_unique
    print('[PRIOR VERIFIED]',len(m['file_hashes']),'hashes;',len(a),'images;',len(v),'videos',flush=True)
    return s,a,v

def prior_numeric_mapping(path):
    # get_prior() has already checked this archive's hashes and COMPLETE status.
    with zipfile.ZipFile(path) as z:
        df=pd.read_csv(z.open('class_summary.csv'),dtype=str,keep_default_na=False)
    if df['class_id'].duplicated().any(): raise ValueError('Duplicate prior class IDs')
    mapping={int(r['class_id']):r['prior_class_name'].strip().casefold() for r in df.to_dict('records')}
    expected={0:'person',1:'face',2:'status',3:'mode',4:'fan_lv',5:'temp'}
    if mapping!=expected: raise ValueError('Prior mapping differs from the documented V13.3A mapping: '+str(mapping))
    return mapping

def official_mapping(z, prior_map):
    names=[n for n in z.namelist() if PurePosixPath(n).name.lower()=='labels_list.csv']
    assert len(names)==1, 'Expected one labels_list.csv'
    raw=z.read(names[0]); df=pd.read_csv(io.BytesIO(raw),dtype=str,keep_default_na=False,encoding='utf-8-sig')
    cols={re.sub('[^a-z0-9]','',c.lower()):c for c in df.columns}
    assert 'labelid' in cols and 'labeltype' in cols, 'Unrecognized class metadata columns: '+str(list(df.columns))
    semantic=[]
    for r in df.to_dict('records'):
        token=r[cols['labelid']].strip().casefold()
        if not token and not any(str(x).strip() for x in r.values()): continue
        semantic.append(dict(metadata_id=token,label_type=r[cols['labeltype']].strip(),description=r.get(cols.get('description',''),''),note=r.get(cols.get('note',''),'')))
    tokens=[r['metadata_id'] for r in semantic]
    inverse={v:k for k,v in prior_map.items()}
    unique=len(tokens)==len(set(tokens))
    named=unique and set(tokens)==set(inverse)
    rows=[]; pid=None; basis='UNRESOLVED'; official_numeric=False; reason='Unexpected or duplicated semantic IDs; inspect original metadata.'
    if named:
        by_name={r['metadata_id']:r for r in semantic}
        # CSV row order is NOT numeric YOLO ordering. Reuse the hash-verified prior
        # class map only; prior visual-review history is not official numeric proof.
        person=by_name['person']; evidence=(person['label_type']+' '+person['description']).casefold()
        if re.search(r'\b(persons?|people|human(s)?|individuals?|students?|body|pedestrians?)\b',evidence):
            rows=[dict(class_id=k,**by_name[v]) for k,v in sorted(prior_map.items())]
            pid=inverse['person']; basis='PRIOR_MAPPING_WITH_OFFICIAL_SEMANTIC_NAMES'; reason='Textual metadata agrees with prior class names; numeric ordering is not specified by the metadata.'
        else: reason='Person semantic description could not be recognized.'
    elif unique and tokens and all(re.fullmatch(r'\d+',t) for t in tokens):
        # Accept numeric metadata only if it covers all expected IDs
        # and explicitly identifies the person class. Never silently reorder IDs.
        by_id={int(r['metadata_id']):r for r in semantic}
        if len(by_id)==len(semantic) and set(by_id)==set(prior_map):
            person_rows=[]
            for k,r in by_id.items():
                t=r['label_type'].casefold(); d=r['description'].casefold()
                if re.search(r'\b(persons?|people|human(s)?|students?|body|pedestrians?)\b',t) and not re.search(r'\b(face|head|status|mode|temperature)\b',t) or re.search(r'\bfull[ -]body\b',d) and not re.search(r'\b(face|head)\b',t): person_rows.append(k)
            if len(person_rows)==1:
                pid=person_rows[0]; rows=[dict(class_id=k,**r) for k,r in sorted(by_id.items())]; basis='EXPLICIT_NUMERIC_PERSON_METADATA'; official_numeric=True; reason='Metadata explicitly identifies numeric person class; other class names not independently verified.'
    return dict(member=names[0],sha256=sha(raw),person_id=pid,prior_id=0,prior_agrees=pid==0,rows=rows,raw_metadata_rows=semantic,metadata_columns=list(df.columns),numeric_mapping_basis=basis,official_numeric_person_id=official_numeric,reason=reason,prior_numeric_mapping=prior_map)

def parse_label(raw, allowed, person_id):
    seen=set(); boxes=[]; duplicates=[]; invalid=[]; counts=Counter()
    for line_no,line in enumerate(raw.decode('utf-8-sig').splitlines(),1):
        if not line.strip(): continue
        try:
            c,x,y,w,h=map(float,line.split())
            if not all(math.isfinite(k) for k in (c,x,y,w,h)) or int(c)!=c or int(c) not in allowed or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1) or min(x-w/2,y-h/2)<-1e-5 or max(x+w/2,y+h/2)>1+1e-5: raise ValueError('invalid geometry/class')
            key=(int(c),x,y,w,h); dup=key in seen; seen.add(key); counts[int(c)]+=1
            b=dict(line=line_no,class_id=int(c),cx=x,cy=y,w=w,h=h,duplicate=dup)
            if dup: duplicates.append(b)
            if int(c)==person_id: boxes.append(b)
        except (ValueError,OverflowError): invalid.append(dict(line=line_no,text=line[:300]))
    return boxes,duplicates,invalid,dict(counts)

def image_hashes(raw):
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if im is None: raise ValueError('image decode failed')
    small=cv2.resize(im,(9,8),interpolation=cv2.INTER_AREA); d=(small[:,1:]>small[:,:-1]).reshape(-1)
    a=cv2.dct(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].reshape(-1); p=a>np.median(a[1:]); p[0]=False
    return sha(raw),np.packbits(d).tobytes().hex(),np.packbits(p).tobytes().hex()

def scan_group(z,rows,meta):
    allowed={r['class_id'] for r in meta['rows']}; pid=meta['person_id']; result=[]; boxes=[]; dup=[]; bad=[]
    for r in rows:
        n=r['image']; raw=z.read(n); rec=dict(image=n,group=r['group'],split=r['split'],label=r['label'],prior_status=r['label_status'])
        assert z.getinfo(n).CRC==int(r['image_crc']) and z.getinfo(n).file_size==int(r['image_size']), 'image differs: '+n
        try: rec['image_sha256'],rec['dhash'],rec['phash']=image_hashes(raw); rec['decode_ok']=True
        except ValueError: rec.update(image_sha256=sha(raw),dhash='',phash='',decode_ok=False)
        if r['label']:
            data=z.read(r['label']); b,d,e,c=parse_label(data,allowed,pid); rec.update(label_sha256=sha(data),person_raw=len(b),person_unique=sum(not k['duplicate'] for k in b),duplicate_rows=len(d),invalid_rows=len(e),class_counts=c)
            if r['duplicate_rows']!='' and int(float(r['duplicate_rows']))!=len(d): raise ValueError('duplicate audit mismatch '+n)
            for src,dst in [(b,boxes),(d,dup),(e,bad)]: dst.extend(dict(image=n,group=r['group'],split=r['split'],**x) for x in src)
            rec['eligible_detection']=bool(rec['decode_ok'] and not e and r['label_status']=='yolo_detection_candidate' and pid is not None and r['split'] in ['train','val','test'])
        else: rec.update(label_sha256='',person_raw=None,person_unique=None,duplicate_rows=0,invalid_rows=0,eligible_detection=False)
        result.append(rec)
    return dict(images=result,person_boxes=boxes,duplicates=dup,invalid=bad)

def near_screen(records,cfg):
    rows=[r for r in records if r['split'] in ['train','val','test'] and r['dhash']]; lut=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    dh=np.array([list(bytes.fromhex(r['dhash'])) for r in rows],np.uint8).reshape(-1,8); ph=np.array([list(bytes.fromhex(r['phash'])) for r in rows],np.uint8).reshape(-1,8)
    splits=np.array([r['split'] for r in rows]); result=[]; counts={}
    for a,b in itertools.combinations(['train','val','test'],2):
        ia=np.flatnonzero(splits==a); ib=np.flatnonzero(splits==b); total=0; exact=0
        for i in ia:
            dd=lut[np.bitwise_xor(dh[ib],dh[i])].sum(axis=1); pp=lut[np.bitwise_xor(ph[ib],ph[i])].sum(axis=1)
            ex=np.array([rows[i]['image_sha256']==rows[j]['image_sha256'] for j in ib],dtype=bool); mask=((dd<=cfg['dhash_max'])&(pp<=cfg['phash_max']))|ex; inds=np.flatnonzero(mask); total+=len(inds);exact+=int(ex.sum())
            ranked=sorted(inds,key=lambda k:(not ex[k],int(dd[k])+int(pp[k]),rows[ib[k]]['image']))
            for k in [k for k in ranked if ex[k]]+[k for k in ranked if not ex[k]][:cfg['near_candidates_per_image_per_split']]:
                j=ib[k]; result.append(dict(image_a=rows[i]['image'],split_a=a,image_b=rows[j]['image'],split_b=b,dhash_distance=int(dd[k]),phash_distance=int(pp[k]),exact_bytes=bool(ex[k]),status='review_candidate_not_proof'))
        counts[a+'_'+b]=dict(candidate_pairs=total,exact_byte_pairs=exact,exported_pairs=sum(x['split_a']==a and x['split_b']==b for x in result))
    return result,counts

def measures(a,b):
    # Full-resolution grayscale error + thumbnail color error; no image files exported.
    thumb=lambda x:cv2.resize(x,(160,90),interpolation=cv2.INTER_AREA).astype(np.float32)
    g=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    return float(np.abs(thumb(a)-thumb(b)).mean()),float(cv2.absdiff(g(a),g(b)).mean())

def probe(z,video,group,rows,cfg):
    info=dict(group=group,video=video,status='not_run'); matches=[]; candidates=[]
    with tempfile.TemporaryDirectory(prefix='presenceiq_v13_3b_') as td:
        p=Path(td)/('video'+PurePosixPath(video).suffix); size=z.getinfo(video).file_size
        if shutil.disk_usage(td).free<size+(256<<20): return info|{'status':'insufficient_disk'},matches,candidates
        with z.open(video) as src,p.open('wb') as dst: shutil.copyfileobj(src,dst,8<<20)
        cap=cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened(): return info|{'status':'open_failed'},matches,candidates
            fps=float(cap.get(cv2.CAP_PROP_FPS)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            info.update(fps=fps,frames=n,width=w,height=h,status='probed')
            if not math.isfinite(fps) or fps<=0 or n<=0: return info|{'status':'metadata_invalid'},matches,candidates
            rows=sorted(rows,key=lambda r:r['stem']); test=bool(rows and rows[0]['split']=='test')
            sel=rows if test and cfg['probe_all_test'] else [rows[i] for i in np.unique(np.linspace(0,len(rows)-1,min(len(rows),cfg['probes_per_other_video']),dtype=int))] if rows else []
            for j,r in enumerate(sel):
                rec=dict(group=group,image=r['image'],split=r['split'],expected_frame=None,best_frame=None,status='unverified')
                m=re.fullmatch(re.escape(group)+r'_(\d+)',r['stem'])
                if not m or int(m[1])<1: matches.append(rec|{'status':'filename_unrecognized'});continue
                expect=round((int(m[1])-1)*fps*cfg['sample_interval_sec']); rec['expected_frame']=expect
                im=cv2.imdecode(np.frombuffer(z.read(r['image']),np.uint8),cv2.IMREAD_COLOR)
                if im is None or im.shape[:2]!=(h,w) or not 0<=expect<n: matches.append(rec|{'status':'image_or_index_invalid'});continue
                scores=[]
                for k in sorted({expect+d for d in cfg['neighbor_offsets'] if 0<=expect+d<n}):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,k); ok,fr=cap.read(); pos=cap.get(cv2.CAP_PROP_POS_FRAMES)
                    if not ok or fr is None or fr.shape!=im.shape or abs(pos-(k+1))>.5:continue
                    t,f=measures(im,fr); scores.append((k,t,f)); candidates.append(dict(group=group,image=r['image'],candidate_frame=k,offset=k-expect,thumb_mae=t,gray_full_mae=f))
                target=next((x for x in scores if x[0]==expect),None)
                if target is None or len(scores)<2: matches.append(rec|{'status':'insufficient_decoded_candidates'});continue
                ts=sorted(scores,key=lambda x:(x[1],x[0])); fs=sorted(scores,key=lambda x:(x[2],x[0])); tm=ts[1][1]-ts[0][1]; fm=fs[1][2]-fs[0][2]
                both=ts[0][0]==fs[0][0]==expect; close=target[1]<=cfg['thumb_mae_limit'] and target[2]<=cfg['full_mae_limit']
                status='strong_local_support' if both and close and tm>=cfg['min_thumb_margin'] and fm>=cfg['min_full_margin'] else 'ambiguous_local_support' if both and close else 'metric_disagreement_or_offset' if close else 'poor_match'
                matches.append(rec|dict(status=status,best_frame=ts[0][0],best_full_frame=fs[0][0],expected_thumb_mae=target[1],expected_full_mae=target[2],thumb_margin=tm,full_margin=fm,candidates=len(scores)))
                if (j+1)%25==0: print(f'  [ALIGN] {group}: {j+1}/{len(sel)}',flush=True)
        finally: cap.release()
    return info,matches,candidates

def provenance(root,cfg):
    # Inventory candidate files only. Never unpickle model weights or execute YAML.
    records=[]; seen=set(); limit=cfg['provenance_max_files']; allowed={'args.yaml','args.yml','data.yaml','data.yml','results.csv','train.txt','val.txt','test.txt','best.pt','last.pt','manifest.json','protocol.json','video_grouped_split_manifest.csv'}
    paths=[root/p for p in cfg['model_paths']]
    for d in cfg['provenance_dirs']:
        base=root/d
        if base.is_dir():
            for dirpath,dirs,files in os.walk(base):
                dirs[:]=sorted(x for x in dirs if x not in ['images','labels','frames','videos','.git','__pycache__'])
                for name in sorted(files):
                    if name.lower() in allowed: paths.append(Path(dirpath)/name)
                if len(paths)>=limit:break
        if len(paths)>=limit:break
    for p in paths[:limit]:
        if not p.is_file() or str(p) in seen:continue
        seen.add(str(p)); rec=dict(path=str(p),size=p.stat().st_size,sha256=digest(p),kind='weight' if p.suffix=='.pt' else 'training_record_candidate')
        if p.suffix=='.pt':rec['matches_expected_model_hash']=bool(cfg['expected_model_sha256'] and rec['sha256']==cfg['expected_model_sha256'])
        elif p.suffix.lower() in ['.yaml','.yml','.txt'] and p.stat().st_size<=2<<20:
            text=p.read_text(errors='replace'); rec['split_config_lines']=[l.strip()[:500] for l in text.splitlines() if re.match(r'^\s*(path|data|train|val|test|model|seed|epochs|imgsz|classes)\s*:',l)][:30]
        records.append(rec)
    return dict(status='NOT_ESTABLISHED',expected_model_sha256=cfg['expected_model_sha256'],scan_limit=limit,scan_truncated=len(paths)>=limit,records=records,note='Hash matches identify weight bytes only; actual training membership and model selection require linked run evidence. No weights loaded.')

def mot_plan(videos,records,cfg):
    rows=[]
    for v in videos:
        if v['status']!='probed':continue
        g=v['group']; ss={r['split'] for r in records if r['group']==g and r['split'] in ['val','test']}
        if len(ss)!=1:continue
        s=next(iter(ss)); n=v['frames']; fps=v['fps']; length=round(cfg['mot_window_seconds']*fps)
        if length<1 or n<length:continue
        starts=np.linspace(0,n-length,cfg['mot_windows_per_group']+2,dtype=int)[1:-1]
        for k,start in enumerate(starts,1): rows.append(dict(window=f'{g}_W{k:02d}',group=g,split=s,start_frame=int(start),end_frame_exclusive=int(start+length),fps=fps,annotation_stride=3,status='planned_unannotated',anonymous_track_ids_required=True))
    return rows

def main(cfg=CFG):
    print('='*76+'\nPRESENCEIQ V13.3B R2 | ALIGNMENT / LABEL QUALITY / PROVENANCE | NO INFERENCE\n'+'='*76,flush=True)
    try: from google.colab import drive,files; colab=True
    except ImportError: colab=False
    root=Path(cfg['root']);work=Path(cfg['work']);out=Path(cfg['output']);prior=Path(cfg['prior_zip']);work.mkdir(parents=True,exist_ok=True);out.parent.mkdir(parents=True,exist_ok=True)
    if colab and cfg['mount_drive'] and not root.exists(): drive.mount('/content/drive')
    if colab and not prior.exists():
        print('Upload V13.3A checkpoint ZIP (and optional V13.3B resume ZIP).'); uploads=files.upload()
        for n in uploads:
            if 'V13_3A' in n: prior=Path(n)
            elif 'V13_3B' in n: cfg=dict(cfg,resume_zip=n)
    if not prior.exists(): raise FileNotFoundError('Set prior_zip to V13.3A checkpoint.')
    src,a,v=get_prior(prior); archive=root/cfg['archive']; sp=root/cfg['split_manifest']
    assert archive.is_file() and sp.is_file(), 'Archive or split manifest missing: check CFG paths'
    assert digest(sp)==src['split_sha256'], 'Split manifest differs from V13.3A'
    assert archive.stat().st_size==src['archives'][0]['size'], 'Archive size differs from V13.3A'
    with zipfile.ZipFile(archive) as z:
        assert fingerprint(z)==src['archives'][0]['central_directory_sha256'], 'Archive central directory differs'
        sig=sha(json.dumps(dict(schema=SCHEMA,prior= digest(prior),source=src,config={k:v for k,v in cfg.items() if k not in ['work','output','prior_zip','resume_zip','auto_download','mount_drive']},opencv=cv2.__version__),sort_keys=True).encode())
        if cfg['resume_zip']:
            rp=Path(cfg['resume_zip']); m=verified_zip(rp); assert m['signature']==sig,'Resume configuration differs'
            if not any(work.iterdir()):
                with zipfile.ZipFile(rp) as rz:
                    for n in m['file_hashes']:
                        p=work/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(rz.read(n))
        marker=work/'signature.json'
        if marker.exists(): assert json.loads(marker.read_text())['signature']==sig,'Existing work differs; choose fresh work path'
        else: assert not any(work.iterdir()),'Unknown work files';dump(marker,dict(signature=sig,prior_sha256=digest(prior),source=src))
        meta=official_mapping(z,prior_numeric_mapping(prior));dump(work/'class_mapping.json',meta);(work/'labels_list_source.csv').write_bytes(z.read(meta['member']));show(pd.DataFrame(meta['rows'] or meta['raw_metadata_rows']));print('[CLASS] person ID:',meta['person_id'],'prior agrees:',meta['prior_agrees']);print('[CLASS BASIS]',meta['numeric_mapping_basis'], '|',meta['reason'],flush=True)
        if meta['person_id']!=0:
            checkpoint(work,out,sig,'CLASS_MAPPING_REVIEW_REQUIRED' if meta['person_id'] is None else 'CLASS_MAPPING_CONFLICT')
            if colab and cfg['auto_download']:files.download(str(out))
            return
        groups=sorted(a['group'].unique()); allrec=[]; allboxes=[]; alldup=[]; allbad=[]
        for g in groups:
            cache=work/f'labels_{g}.json'; print('[LABELS]',g,flush=True)
            data=json.loads(cache.read_text()) if cache.exists() else scan_group(z,a[a.group==g].to_dict('records'),meta)
            if not cache.exists():dump(cache,data);checkpoint(work,out,sig,'LABEL_PROGRESS')
            allrec+=data['images'];allboxes+=data['person_boxes'];alldup+=data['duplicates'];allbad+=data['invalid']
        csvout(work/'image_audit.csv',allrec);csvout(work/'duplicate_annotations.csv',alldup,['image','group','split','line','class_id','cx','cy','w','h','duplicate']);csvout(work/'invalid_annotations.csv',allbad,['image','group','split','line','text'])
        csvout(work/'person_boxes_original.csv',allboxes,['image','group','split','line','class_id','cx','cy','w','h','duplicate']);csvout(work/'person_boxes_deduplicated.csv',[b for b in allboxes if not b['duplicate']],['image','group','split','line','class_id','cx','cy','w','h','duplicate'])
        if (work/'near_summary.json').exists(): near=json.loads((work/'near_summary.json').read_text())
        else:
            pairs,near=near_screen(allrec,cfg);csvout(work/'cross_split_duplicate_candidates.csv',pairs,['image_a','split_a','image_b','split_b','dhash_distance','phash_distance','exact_bytes','status']);dump(work/'near_summary.json',near)
        checkpoint(work,out,sig,'LABEL_AND_LEAKAGE_SCREEN_COMPLETE')
        vm=[];mm=[];cc=[]
        for r in v.to_dict('records'):
            g=r['group']; cache=work/f'probe_{g}.json';print('[VIDEO]',g,flush=True)
            if cache.exists(): d=json.loads(cache.read_text())
            else:
                info,matches,candidates=probe(z,r['video_member'],g,a[a.group==g].to_dict('records'),cfg);d=dict(video=info,matches=matches,candidates=candidates);dump(cache,d);checkpoint(work,out,sig,'VIDEO_PROGRESS')
            vm.append(d['video']);mm+=d['matches'];cc+=d['candidates'];print(Counter(x['status'] for x in d['matches']),flush=True)
        csvout(work/'video_metadata.csv',vm);csvout(work/'alignment_candidates.csv',mm);csvout(work/'alignment_scores.csv',cc)
        # Provenance is re-inventoried on each invocation; never accepted solely from split assignment.
        prov=provenance(root,cfg);dump(work/'training_provenance.json',prov);csvout(work/'training_provenance_inventory.csv',prov['records'])
        lookup={r['image']:r for r in mm}; bench=[]
        for r in allrec:
            if r['eligible_detection'] and r['split'] in ['val','test']:
                m=lookup.get(r['image'],{});bench.append({k:r[k] for k in ['image','label','group','split','image_sha256','label_sha256','person_raw','person_unique']}|dict(frame_candidate=m.get('expected_frame'),alignment_status=m.get('status','not_probed'),tracking_gt='not_available',role='development' if r['split']=='val' else 'previously_used_test_candidate',provenance_status='NOT_ESTABLISHED',person_mapping_basis=meta['numeric_mapping_basis']))
        csvout(work/'benchmark_manifest.csv',bench);windows=mot_plan(vm,allrec,cfg);csvout(work/'mot_annotation_windows.csv',windows)
        summary=dict(images=len(allrec),person_class=meta['person_id'],person_mapping_basis=meta['numeric_mapping_basis'],official_numeric_person_id=meta['official_numeric_person_id'],person_boxes_raw=len(allboxes),person_boxes_deduplicated=sum(not b['duplicate'] for b in allboxes),duplicate_rows=len(alldup),duplicates_by_class=dict(Counter(b['class_id'] for b in alldup)),invalid_rows=len(allbad),eligible_by_split=dict(Counter(r['split'] for r in allrec if r['eligible_detection'])),benchmark_by_split=dict(Counter(r['split'] for r in bench)),alignment_status=dict(Counter(r['status'] for r in mm)),alignment_by_group={g:dict(Counter(r['status'] for r in mm if r['group']==g)) for g in groups},videos_probed=sum(r['status']=='probed' for r in vm),near_duplicate_screen=near,provenance_status=prov['status'],provenance_files=len(prov['records']),mot_windows=len(windows),mot_ground_truth='NOT_ESTABLISHED',exact_global_alignment='NOT_ESTABLISHED',note='Local visual support is not exact frame proof. Deduplication is a candidate policy, not human correction. Previously used test images are not guaranteed untouched. No inference or annotations generated.')
        dump(work/'summary.json',summary)
        dump(work/'evaluation_protocol.json',dict(development=['001','012'],previously_used_test_candidates=['006','013','017'],final_independent_test='requires separately established holdout',person_mapping_basis=meta['numeric_mapping_basis'],official_numeric_person_id=meta['official_numeric_person_id'],person_label_policy='report original and exact-row-deduplicated sensitivity; do not alter source',alignment_policy='use direct JPGs for detection; video labels require confirmed correspondence',mot_policy='manual anonymous persistent IDs on contiguous sampled sequences; no model predictions as ground truth',tuning_policy='freeze E01/E03 and PATU choices on development only; no test-driven tuning',status='proposed_not_finalized'))
        with (work/'research_results.pkl.tmp').open('wb') as f:pickle.dump(dict(summary=summary,benchmark=bench,windows=windows),f)
        (work/'research_results.pkl.tmp').replace(work/'research_results.pkl')
        show(pd.DataFrame(vm));show(pd.DataFrame(summary['alignment_by_group']).fillna(0).T);print('[FINAL]',json.dumps(summary,indent=2),flush=True);checkpoint(work,out,sig,'COMPLETE')
    if colab and cfg['auto_download']:files.download(str(out))

if __name__=='__main__': main()
