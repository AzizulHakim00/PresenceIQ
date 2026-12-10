# PresenceIQ FINAL-E2 | CPU dataset audit | single-cell Colab
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
import os, io, json, hashlib, zipfile, shutil, math, re, sys, csv, tempfile, statistics, subprocess, importlib.util
import xml.etree.ElementTree as ET
from PIL import Image

CFG = dict(
    archive=None,  # Auto-detect uploaded ZIP. Or specify its exact path.
    input_dir='/content',  # Also accepts the six separately uploaded dataset files.
    # Files must be in the current Colab runtime, not just on your PC.
    # Permission flags intentionally remain False until you confirm the terms.
    work_dir='/content/PresenceIQ_FINAL_E2_work', output_dir='/content',
    accept_scut_terms=False, accept_indoorcrowd_terms=False,
    # Optional overrides ONLY after checking the actual dataset documentation/schema.
    # Dot paths e.g. 'metadata.video_id'; leave None for unambiguous explicit field detection.
    sequence_field=None, frame_field=None, bbox_format=None, frame_step=None,
    # Set after verifying numeric category semantics, if necessary. Example: [1].
    person_categories=None,
    # Confirm the documented coordinate convention, category semantics and sampling step
    # before approving the IndoorCrowd protocol. Audit does NOT need this confirmation.
    confirm_indoor_schema=False,
    # Optional small persistent checkpoint folder. Leave None to use runtime only.
    checkpoint_dir=None, resume=True, auto_download_report=True,
)
VERSION='FINAL-E2-v1.1-input-fix'
E1_SHA='73fb9904100192c2d0d2e9a81515ae3c547f0af28f2c868a3a1569eba6722de4'
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
FROZEN_REF='31c03f5ca06af56fdf9b80eda219119485b55e70'
SCENES=('acs_ec','acs_eg','ie_central','r_central')
EXPECTED={'A':(2000,1500,500,67321),'B':(2405,1905,500,43930)}

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def atomic_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8');os.replace(t,p)
def require(v,msg):
    if not v:raise ValueError(msg)
def read_json(p):return json.loads(Path(p).read_text())
def safe_name(n):
    n=n.replace('\\','/');p=PurePosixPath(n)
    require(not p.is_absolute() and '..' not in p.parts and not re.match(r'^[A-Za-z]:',n),'Unsafe archive path')
    return n
def members(z):
    d={}
    for i in z.infolist():
        if i.is_dir():continue
        n=safe_name(i.filename)
        if n.startswith('__MACOSX/') or PurePosixPath(n).name.startswith('._'):continue
        require(n not in d,'Duplicate ZIP member: '+n);d[n]=i
    return d

def img_size(b):
    with Image.open(io.BytesIO(b)) as im:
        im.load();return im.size

def stats(a):
    return dict(n=len(a),min=min(a) if a else None,max=max(a) if a else None,mean=statistics.mean(a) if a else None)

def scut_audit(path,part):
    expected,tr,te,heads=EXPECTED[part];errors=[];warnings=[];images={};labels={};splits={};plan=[];counts=[]
    with zipfile.ZipFile(path) as z:
        m=members(z)
        for n,i in m.items():
            p=PurePosixPath(n);ext=p.suffix.lower();stem=p.stem
            if ext in {'.jpg','.jpeg','.png','.bmp'}:
                require(stem not in images,'Duplicate image stem: '+stem);images[stem]=n
            elif ext=='.xml':
                require(stem not in labels,'Duplicate XML stem: '+stem);labels[stem]=n
            elif ext=='.txt' and stem.lower() in {'train','test','trainval','val'}:
                key=stem.lower();require(key not in splits,'Ambiguous split file: '+key)
                ls=[]
                for line in z.read(i).decode('utf-8-sig').splitlines():
                    if line.strip():ls.append(PurePosixPath(line.strip().split()[0].replace('\\','/')).stem)
                require(len(ls)==len(set(ls)),'Duplicate image ID in '+key);splits[key]=ls
        # Some official archives put train/test in separate directories rather than TXT lists.
        for k in ('train','test'):
            if k not in splits:
                ls=[s for s,n in images.items() if k in [p.lower() for p in PurePosixPath(n).parts[:-1]]]
                if ls:splits[k]=sorted(ls);warnings.append('Split '+k+' derived from explicit directory names; confirm official release layout.')
        if 'train' not in splits and len(splits.get('trainval',[]))==tr:
            splits['train']=splits['trainval'];warnings.append('Using explicit trainval list with expected training size; verify release convention.')
        if len(images)!=expected:errors.append(f'Expected {expected} images, got {len(images)}')
        if set(images)!=set(labels):errors.append(f'Image/XML mismatch: {len(set(images)-set(labels))} missing XML; {len(set(labels)-set(images))} extra XML')
        train=set(splits.get('train',[]));test=set(splits.get('test',[]))
        if len(train)!=tr or len(test)!=te:errors.append(f'Expected train/test {tr}/{te}, observed {len(train)}/{len(test)}')
        if train & test or train | test !=set(images):errors.append('Train/test overlap or incomplete split coverage')
        class_counts=Counter();duplicate_boxes=0;out_of_bounds=0;image_hashes={};test_hashes=set();train_hashes=set();bad=0;difficult=0;truncated=0;dimensions=Counter()
        for idx,s in enumerate(sorted(set(images)&set(labels)),1):
            try:
                ib=z.read(m[images[s]]);xb=z.read(m[labels[s]]);w,h=img_size(ib);ih=sha_bytes(ib);image_hashes[s]=ih;dimensions[f'{w}x{h}']+=1
                root=ET.fromstring(xb);size=root.find('size')
                if size is not None:require((int(size.findtext('width')),int(size.findtext('height')))==(w,h),'XML image size mismatch')
                objs=root.findall('object');seen=set();valid_count=0
                for o in objs:
                    name=(o.findtext('name') or '').strip().lower();class_counts[name]+=1
                    require(bool(name),'Missing object category')
                    box=o.find('bndbox');require(box is not None,'Missing bndbox')
                    xy=tuple(float(box.findtext(k)) for k in ('xmin','ymin','xmax','ymax'))
                    require(all(math.isfinite(v) for v in xy) and xy[2]>xy[0] and xy[3]>xy[1],'Degenerate box')
                    if xy[0]<0 or xy[1]<0 or xy[2]>w+1 or xy[3]>h+1:out_of_bounds+=1
                    if xy in seen:duplicate_boxes+=1
                    seen.add(xy);valid_count+=1
                    difficult+=int(o.findtext('difficult','0')=='1');truncated+=int(o.findtext('truncated','0')=='1')
                counts.append(valid_count)
                if s in train:train_hashes.add(ih)
                if s in test:
                    test_hashes.add(ih);plan.append(dict(image_member=images[s],xml_member=labels[s],image_sha256=ih,xml_sha256=sha_bytes(xb),width=w,height=h,reference_head_count=valid_count))
            except Exception as e:
                bad+=1
                if bad<=10:errors.append(f'Invalid pair {s}: {type(e).__name__}: {e}')
            if idx%500==0:print(f'  SCUT {part}: {idx} pairs checked',flush=True)
        if out_of_bounds:errors.append(f'{out_of_bounds} boxes outside image bounds; resolve annotation convention')
        if duplicate_boxes:errors.append(f'{duplicate_boxes} repeated boxes; resolve count convention')
        if len(class_counts)!=1 or '' in class_counts:errors.append('Unexpected annotation categories; inspect semantics')
        if len(plan)!=te:errors.append('Incomplete test plan')
        if sum(counts)!=heads:
            warnings.append(f'Published expected total {heads}, audited {sum(counts)}. Official README itself also gives 43940 for B; reconcile release/version before claims.')
        if len(plan)!=len(test_hashes):warnings.append('Exact image duplicates within test split; keep official split, disclose dependence.')
        if train_hashes&test_hashes:warnings.append(f'{len(train_hashes&test_hashes)} exact image hashes shared between train/test; no external training planned')
        return dict(part=part,images=len(images),xml=len(labels),train=len(train),test=len(test),annotated_heads=sum(counts),categories=dict(class_counts),difficult=difficult,truncated=truncated,dimensions=dict(dimensions),count_stats=stats(counts),invalid_pairs=bad,duplicates=duplicate_boxes,out_of_bounds=out_of_bounds,train_test_exact_overlap=len(train_hashes&test_hashes),test_duplicate_hashes=len(plan)-len(test_hashes),warnings=warnings,errors=errors,plan=plan,split_files=sorted(splits),status='PASS_STRUCTURE' if not errors else 'REVIEW_REQUIRED')

def flatten(d,p=''):
    out={}
    if isinstance(d,dict):
        for k,v in d.items():
            name=f'{p}.{k}' if p else k
            if isinstance(v,dict):out.update(flatten(v,name))
            elif isinstance(v,(str,int,float,bool)) or v is None:out[name]=v
    return out

def field(f,override,candidates):
    if override:return override if override in f else None
    matches=[k for k,v in f.items() if k.split('.')[-1].lower() in candidates and v is not None]
    return matches[0] if len(matches)==1 else None

def obj_rows(o):
    if isinstance(o,list):
        require(all(isinstance(x,dict) for x in o),'Objects list is not records');return o
    require(isinstance(o,dict),'Unexpected objects representation')
    require('bbox' in o and 'track_id' in o,'Missing bbox/track_id arrays')
    require(isinstance(o['bbox'],list),'bbox is not an array')
    n=len(o['bbox']);keys=[k for k,v in o.items() if isinstance(v,list)]
    require(all(len(o[k])==n for k in keys),'Unequal objects array lengths')
    return [{k:o[k][i] for k in keys} for i in range(n)]

def int_exact(v):
    require(v is not None and not isinstance(v,bool),'Missing/non-integer index')
    f=float(v);require(math.isfinite(f) and f.is_integer(),'Noninteger index');return int(f)

def box_valid(b,w,h,fmt):
    if not isinstance(b,(list,tuple)) or len(b)!=4:return False
    try:a,c,d,e=map(float,b)
    except Exception:return False
    if not all(map(math.isfinite,(a,c,d,e))):return False
    x2,y2=(a+d,c+e) if fmt=='xywh' else (d,e)
    return a>=-1 and c>=-1 and x2>a and y2>c and x2<=w+1 and y2<=h+1

def indoor_audit(path,scene,cfg):
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(path);errors=[];warnings=[];counts=[];cats=Counter();fields=Counter();field_examples={};types=Counter();seqs=defaultdict(list);dims=Counter();invalid=Counter();format_valid=Counter();row_index=0;missing_fields=Counter();img_hashes=set();duplicates=0;allkeys=set()
    for batch in pf.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            i=row_index;row_index+=1
            try:
                # Never include embedded image bytes or object IDs in exported diagnostics.
                meta={k:v for k,v in row.items() if k not in ('image','objects')}
                if isinstance(meta.get('metadata'),str):
                    try:
                        parsed=json.loads(meta['metadata'])
                        if isinstance(parsed,dict):meta['metadata']=parsed
                    except ValueError:pass
                f=flatten(meta);allkeys.update(f)
                for k,v in f.items():
                    fields[k]+=1
                    if k not in field_examples:field_examples[k]=str(type(v).__name__)
                if row.get('type') is not None:types[str(row['type'])]+=1
                if 'scene' in row and str(row['scene']).lower().replace('-','_')!=scene:invalid['scene_mismatch']+=1
                im=row.get('image');b=im.get('bytes') if isinstance(im,dict) else im
                require(isinstance(b,(bytes,bytearray,memoryview)),'Image bytes absent; cannot audit external path')
                b=bytes(b);w,h=img_size(b);ih=sha_bytes(b);dims[f'{w}x{h}']+=1
                if ih in img_hashes:duplicates+=1
                img_hashes.add(ih)
                objects=obj_rows(row.get('objects'));ids=[];counts.append(len(objects))
                for o in objects:
                    tid=int_exact(o.get('track_id'));ids.append(tid)
                    if tid<0:invalid['negative_track_id']+=1
                    cat=o.get('category',o.get('category_id',None));cats[json.dumps(cat,sort_keys=True)]+=1
                    if cfg['person_categories'] is not None and cat not in cfg['person_categories']:invalid['unaccepted_category']+=1
                    for fmt in ('xywh','xyxy'):
                        if box_valid(o.get('bbox'),w,h,fmt):format_valid[fmt]+=1
                        else:invalid['invalid_'+fmt]+=1
                if len(set(ids))!=len(ids):invalid['duplicate_id_in_frame']+=1
                sk=field(f,cfg['sequence_field'],{'video_id','video','video_name','sequence_id','sequence','sequence_name','recording_id','recording','clip_id','clip_name','source_video','video_filename','sequence_name','recording_name'})
                fk=field(f,cfg['frame_field'],{'frame_id','frame_idx','frame_index','frame_number','frame','frame_num'})
                if not sk or not fk:missing_fields['sequence_or_frame']+=1;continue
                seq=f[sk];fr=int_exact(f[fk]);require(seq is not None and str(seq).strip()!='','Empty sequence ID')
                seqkey=sha_bytes((scene+'|'+json.dumps(seq,sort_keys=True)).encode())[:24]
                seqs[seqkey].append(dict(row=i,frame=fr,image_sha256=ih,width=w,height=h,count=len(objects)))
            except Exception as e:
                invalid['row_error']+=1
                if invalid['row_error']<=5:errors.append(f'Row {i}: {type(e).__name__}: {e}')
        if row_index%200<8:print(f'  {scene}: {row_index} rows checked',flush=True)
    summary=[];plan=[]
    for seq,rr in sorted(seqs.items()):
        rr.sort(key=lambda x:x['frame']);frames=[r['frame'] for r in rr];steps=Counter(b-a for a,b in zip(frames,frames[1:]));same=len(frames)-len(set(frames))
        summary.append(dict(sequence_key=seq,frames=len(rr),first=frames[0],last=frames[-1],steps={str(k):v for k,v in steps.items()},duplicate_frames=same))
        if same:invalid['duplicate_sequence_frame']+=same;continue
        if cfg['frame_step'] is None:continue
        step=int(cfg['frame_step']);require(step>0,'frame_step must be positive')
        runs=[];run=[]
        for r in rr:
            if run and r['frame']-run[-1]['frame']!=step:runs.append(run);run=[]
            run.append(r)
        if run:runs.append(run)
        # Exactly one central 100-frame window per sequence, longest contiguous run.
        # Tie break by earliest source frame, never by performance or crowd count.
        longest=sorted(runs,key=lambda x:(-len(x),x[0]['frame']))[0]
        if len(longest)>=100:
            start=(len(longest)-100)//2;plan.append(dict(sequence_key=seq,rows=longest[start:start+100],contiguous_run_length=len(longest)))
    if missing_fields:errors.append('Explicit sequence/frame fields unresolved. Do not use scene or row order as video identity.')
    for k in ('row_error','scene_mismatch','negative_track_id','duplicate_id_in_frame','duplicate_sequence_frame','unaccepted_category'):
        if invalid[k]:errors.append(f'{k}: {invalid[k]}')
    if not cfg['confirm_indoor_schema']:warnings.append('Need confirmation of source sequence/frame semantics, category and coordinate convention before inference.')
    fmt=cfg['bbox_format']
    if fmt not in ('xywh','xyxy'):warnings.append('bbox_format unset: both interpretations audited; no automatic choice.')
    elif invalid['invalid_'+fmt]:errors.append(f'{invalid["invalid_"+fmt]} invalid boxes under confirmed convention {fmt}')
    if cfg['person_categories'] is None:warnings.append('person_categories unset; confirm actual category coding.')
    if cfg['frame_step'] is None:warnings.append('frame_step unset; confirm native 5 FPS index convention, never infer across gaps.')
    if cfg['frame_step'] is not None and not plan:warnings.append('No eligible 100-frame contiguous window; evaluate alternative protocol before any inference.')
    ready=(not errors and cfg['confirm_indoor_schema'] and fmt in ('xywh','xyxy') and cfg['person_categories'] is not None and cfg['frame_step'] is not None and bool(plan))
    return dict(scene=scene,rows=row_index,metadata_rows=pf.metadata.num_rows,dimensions=dict(dims),schema=str(pf.schema_arrow),scalar_fields=dict(fields),field_types=field_examples,types=dict(types),categories=dict(cats),missing_fields=dict(missing_fields),object_count_stats=stats(counts),objects=sum(counts),valid_boxes=dict(format_valid),invalid=dict(invalid),duplicate_image_bytes=duplicates,sequences=summary,plan=plan,errors=errors,warnings=warnings,status='PASS_STRUCTURE' if ready else 'REVIEW_REQUIRED')

REQUIRED={'A','B',*SCENES}

def dataset_key(n):
    p=PurePosixPath(str(n).replace('\\','/'))
    stem=re.sub(r'\s*\(\d+\)$','',p.stem.lower())
    norm=re.sub(r'[^a-z0-9]','',stem)
    if p.suffix.lower()=='.zip':
        for part in ('a','b'):
            if norm in ('part'+part,'scutheadpart'+part,'scutheadpart'+part+'v10','part'+part+'v10'):
                return part.upper()
            if 'scut' in str(p).lower() and re.search(r'part'+part+r'(?:v\d+)?$',norm):
                return part.upper()
    if p.suffix.lower()=='.parquet':
        return next((scene for scene in SCENES if stem==scene or stem.startswith(scene+'-') or stem.startswith(scene+'_')),None)
    return None

def locate(m):
    selected={}
    for n in m:
        key=dataset_key(n)
        if key:
            require(key not in selected,'Multiple candidates for '+key+'; keep only one original archive/shard.')
            selected[key]=n
    return selected

def scan_uploads(root,depth=4):
    root=Path(root)
    if not root.is_dir():return []
    found=[]
    for folder,dirs,files in os.walk(root,followlinks=False):
        p=Path(folder);level=len(p.relative_to(root).parts)
        dirs[:]=sorted(d for d in dirs if not d.startswith('.') and d.lower() not in {
            'drive','sample_data','previous_results','final_results','manuscript','__macosx','__pycache__'}
            and not d.lower().startswith('presenceiq_final_e2_work') and not (p/d).is_symlink()) if level<depth else []
        for name in sorted(files):
            f=p/name
            if f.suffix.lower() in ('.zip','.parquet') and f.is_file() and not f.is_symlink():found.append(f)
    return sorted(found)

def resolve_input(cfg):
    root=Path(cfg['input_dir']);explicit=cfg.get('archive')
    files=scan_uploads(root)
    print('[UPLOAD CHECK] Search folder:',root,flush=True)
    for p in files[:40]:print(f'  {p} | {p.stat().st_size/1024**2:.2f} MiB')
    if len(files)>40:print(f'  ... {len(files)-40} additional ZIP/Parquet files')
    if explicit:
        p=Path(explicit).expanduser()
        if not p.is_file():
            print('[ACTION REQUIRED] Specified ZIP does not exist:',p);return None
        candidates=[p]
    else:
        candidates=[p for p in files if p.suffix.lower()=='.zip' and dataset_key(p.as_posix()) is None
                    and not re.search(r'final_e[12]_(?:complete|audit)',p.name,re.I)]
    complete=[];notes=[]
    for p in candidates:
        try:
            with zipfile.ZipFile(p) as z:
                m=members(z);selected=locate(m)
                if set(selected)==REQUIRED:complete.append((p,selected))
                elif explicit or 'research' in p.name.lower() or selected:
                    notes.append(f'{p.name}: found {sorted(selected)}; missing {sorted(REQUIRED-set(selected))}')
        except (OSError,ValueError,zipfile.BadZipFile) as e:
            if explicit or 'research' in p.name.lower():notes.append(f'{p.name}: {type(e).__name__}: {e}')
    for n in notes:print('[INPUT NOTE]',n)
    if len(complete)>1:
        print('[ACTION REQUIRED] Multiple complete combined archives found. Set archive to ONE exact path:')
        for p,_ in complete:print(' ',str(p))
        return None
    if complete:
        p,selected=complete[0];print('[FOUND COMBINED ZIP]',p,flush=True);return ('combined',p,selected)
    if explicit:
        print('[ACTION REQUIRED] The selected ZIP must contain both SCUT ZIPs and four IndoorCrowd Parquet files.');return None
    try:
        loose=locate({p.as_posix():p for p in files})
    except ValueError as e:
        print('[ACTION REQUIRED]',e);return None
    if set(loose)==REQUIRED:
        print('[FOUND SIX SEPARATE FILES]',flush=True);return ('separate',None,loose)
    print('[ACTION REQUIRED] Dataset input is not ready. Missing separate files:',sorted(REQUIRED-set(loose)))
    print('1. Open the Colab Files sidebar (folder icon).')
    print('2. Upload your combined ZIP from the PC into /content, or upload the six original files individually.')
    print('3. Wait until the upload finishes. Then rerun this same cell. No GPU or Drive mount is needed.')
    print('If uploaded to another folder, set input_dir to that folder or archive to the exact combined ZIP path.')
    print('No audit was run; no completed result ZIP was generated by this attempt.')
    return None

def main(cfg):
    print('PRESENCEIQ FINAL-E2 | CPU | dataset audit only | no inference',flush=True)
    if not (cfg['accept_scut_terms'] and cfg['accept_indoorcrowd_terms']):
        print('Review https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release and https://huggingface.co/datasets/sebnae/IndoorCrowd. Confirm authorized cloud processing for offline noncommercial research, no surveillance or re-identification. Set both accept_* flags True only if permitted. No data read.');return
    resolved=resolve_input(cfg)
    if resolved is None:return
    mode,source,selected=resolved
    if importlib.util.find_spec('pyarrow') is None:subprocess.check_call([sys.executable,'-m','pip','-q','install','pyarrow'])
    work=Path(cfg['work_dir']);work.mkdir(parents=True,exist_ok=True);out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    cache=Path(cfg['checkpoint_dir'] or work/'checkpoints');cache.mkdir(parents=True,exist_ok=True)
    config_id=sha_bytes(json.dumps({k:cfg[k] for k in ('sequence_field','frame_field','bbox_format','frame_step','person_categories','confirm_indoor_schema')},sort_keys=True).encode())
    results={};receipts=[];inventory=[]
    from contextlib import nullcontext
    with (zipfile.ZipFile(source) if mode=='combined' else nullcontext(None)) as z:
        if z is not None:
            m=members(z);require(locate(m)==selected,'Combined input changed after discovery')
            source_sha=digest(source);print('[INPUT SHA256]',source_sha,flush=True)
            inventory=[dict(key=k,member=n,size=m[n].file_size,crc32=f'{m[n].CRC:08x}') for k,n in sorted(selected.items())]
            if shutil.disk_usage(work).free<=max(x['size'] for x in inventory)+256*1024**2:
                print('[ACTION REQUIRED] Insufficient runtime disk for the largest nested member plus 256 MiB buffer. Upload the six original files separately to avoid nested copies.');return
        else:
            inventory=[dict(key=k,member=Path(n).name,size=Path(n).stat().st_size,crc32=None) for k,n in sorted(selected.items())]
            source_sha=None
        for k,n in sorted(selected.items()):
            tmp=work/('temporary_'+k+PurePosixPath(n).suffix) if z is not None else None
            path=tmp if tmp is not None else Path(n)
            try:
                if z is not None:
                    h=hashlib.sha256()
                    with z.open(m[n]) as f,tmp.open('wb') as g:
                        for block in iter(lambda:f.read(1<<20),b''):h.update(block);g.write(block)
                    sh=h.hexdigest()
                else:sh=digest(path)
                token=sha_bytes(f'{VERSION}|{config_id}|{k}|{sh}'.encode());cp=cache/(token+'.json')
                if cfg['resume'] and cp.exists():
                    saved=read_json(cp);require(saved['receipt']==token and saved['payload_sha']==sha_bytes(json.dumps(saved['result'],sort_keys=True,allow_nan=False).encode()),'Checkpoint hash mismatch');res=saved['result'];print('[RESUME]',k,flush=True)
                else:
                    res=scut_audit(path,k) if k in ('A','B') else indoor_audit(path,k,cfg)
                    atomic_json(cp,dict(receipt=token,result=res,payload_sha=sha_bytes(json.dumps(res,sort_keys=True,allow_nan=False).encode())))
                results[k]=res;receipts.append(dict(key=k,member=n if z is not None else Path(n).name,sha256=sh,size=path.stat().st_size,status=res['status']));print('[AUDIT]',k,res['status'],flush=True)
            except Exception as e:
                results[k]=dict(status='REVIEW_REQUIRED',errors=[f'{type(e).__name__}: {e}'],warnings=[],plan=[]);print('[BLOCKED]',k,type(e).__name__,str(e),flush=True)
            finally:
                if tmp is not None and tmp.exists():tmp.unlink()
    if mode=='separate' and len(receipts)==len(REQUIRED):
        source_sha=sha_bytes(json.dumps({r['key']:r['sha256'] for r in receipts},sort_keys=True).encode())
    indoor_total=sum(results[s].get('rows',0) for s in SCENES)
    scut_ready=all(results[k]['status']=='PASS_STRUCTURE' for k in ('A','B'))
    indoor_ready=all(results[s]['status']=='PASS_STRUCTURE' for s in SCENES) and indoor_total==2552
    cross_ab=len({p['image_sha256'] for p in results['A'].get('plan',[])}&{p['image_sha256'] for p in results['B'].get('plan',[])})
    status='AUDIT_COMPLETE_PROTOCOL_REVIEW_REQUIRED' if not(scut_ready and indoor_ready) else 'STRUCTURE_PASSED_PROTOCOL_REVIEW_REQUIRED'
    # No prediction outputs exist. Approval of semantic assumptions remains explicit, even on structure pass.
    protocol=dict(version=VERSION,status=status,prior_E1_sha256=E1_SHA,prior_git_ref=FROZEN_REF,model_sha256=MODEL_SHA,training=False,external_tuning=False,scut=dict(ready_for_protocol_review=scut_ready,primary='A official test split',secondary='B official test split',metrics=['visible-head-reference count MAE','RMSE','signed bias','exact count agreement','paired FP32-FP16 count disagreement'],confidence=.25,imgsz=640,nms_iou=.70,max_det=300,class_id=0,limitations='Head reference versus body detector; no body AP, trajectory or named attendance claim; zero counts require explicit empty labels.'),indoor=dict(ready_for_protocol_review=indoor_ready,observed_rows=indoor_total,expected_rows=2552,sequence_selection='one central 100-frame window in longest contiguous run per recording; tie earliest; no scene concatenation; no tuning',budget_primary=20,methods=['FP32','FP16','PATU_V2','V21','CONFIDENCE','PERIODIC','RANDOM','INIT_PERIODIC','INIT_RANDOM'],random_seeds=[42,43,44],baselines=['B0','B1'],metrics=['HOTA','IDF1','MOTA','DetA','AssA','count MAE','FP','FN','ID switches'],detector=dict(imgsz=640,confidence=.10,nms_iou=.70,max_det=300,class_id=0),limitations='Offline anonymous benchmark only; no surveillance, re-identification, individual attendance or full-session inference. Explicit sequence/frame/category/box semantics required.'),cross_part_test_exact_overlap=cross_ab,notes=['Only six selected dataset files audited; unrelated files ignored. For separate uploads source_sha256 is the SHA-256 of the sorted JSON mapping from dataset key to file SHA-256, not a combined ZIP hash.','Audit cannot prove annotation completeness or historical pretraining independence.','No dataset images or per-person trajectories exported.','Protocol parameters proposed before external inference; final review and locked plan required.','Source documentation: https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release ; https://huggingface.co/datasets/sebnae/IndoorCrowd'])
    plans={k:r.pop('plan',[]) for k,r in results.items()}
    bundle={'audit_summary.json':dict(version=VERSION,status=status,source_sha256=source_sha,source_mode=mode,inventory=inventory,receipts=receipts,results=results,indoor_total=indoor_total,scut_ready=scut_ready,indoor_ready=indoor_ready,cross_part_test_exact_overlap=cross_ab),'proposed_protocol.json':protocol,'candidate_frame_plan.json':plans}
    bs={k:json.dumps(v,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n' for k,v in bundle.items()}
    bs['manifest.json']=json.dumps({k:sha_bytes(v) for k,v in bs.items()},indent=2,sort_keys=True).encode()+b'\n'
    dest=out/'PresenceIQ_FINAL_E2_AUDIT.zip';tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in bs.items():z.writestr(k,v)
    os.replace(tmp,dest)
    print('\n[SCUT]',scut_ready,'[INDOOR]',indoor_ready,'[INDOOR ROWS]',indoor_total,'/ 2552')
    for k,r in results.items():
        print(k,r['status'], 'errors:',r.get('errors',[]),'warnings:',r.get('warnings',[]))
    print('[FINAL-E2 AUDIT EXPORTED]',dest,dest.stat().st_size,'bytes')
    print('Upload the compact audit ZIP to the research chat. No inference has run.')
    if cfg['auto_download_report']:
        try:
            from google.colab import files
            files.download(str(dest))
        except Exception as e:print("Automatic download unavailable; use the Files sidebar:",e)
    return dest

if __name__=='__main__':main(CFG)
