# PresenceIQ FINAL-E2R | CPU | single cell | no inference
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
import os, io, json, hashlib, zipfile, shutil, math, re, sys, csv, statistics, subprocess, importlib.util
from contextlib import nullcontext
import xml.etree.ElementTree as ET
from PIL import Image

CFG = dict(
    archive=None, input_dir='/content',
    # Set True only after confirming the dataset terms permit offline academic
    # research AND third-party cloud processing. No surveillance/re-identification.
    accept_scut_terms=False, accept_indoorcrowd_terms=False,
    work_dir='/content/PresenceIQ_FINAL_E2R_work', output_dir='/content',
    resume=True, auto_download_report=True,
)
VERSION='FINAL-E2R-v1.0'
CODE_ID='d6454a85a5abd3d5d7ad794732de4d1f7a03bda41ed64b5e36dd12289ee3e7ef'
SCENES=('acs_ec','acs_eg','ie_central','r_central')
REQUIRED={'A','B',*SCENES}
EXPECTED={'A':(2000,1500,500,67321),'B':(2405,1905,500,43930)}
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
E1_SHA='73fb9904100192c2d0d2e9a81515ae3c547f0af28f2c868a3a1569eba6722de4'
E2_SHA='0a3acf2d8589590eabf1f92cb0a38c982af729f2372ecd2450da01fff0b66659'
FROZEN_REF='31c03f5ca06af56fdf9b80eda219119485b55e70'
EXPECTED_ROWS={'acs_ec':174,'acs_eg':215,'ie_central':536,'r_central':380}
PINNED_MEMBERS={'A': '2a1a0e2a588b10248456fa24abd483d8655aadddbe17628e319cb5e7216a61c9', 'B': '02afedc58065aca9cb5f28333963a818e37564d75d8420f9bcb94d1e6c340a98', 'acs_ec': '2d0cdeef7f2d99c6b18a61ea25205c71e307053634f516a969ee98d91015be23', 'acs_eg': 'ad9cfb68c68b832c59a6c046b447113d91b228358743f0f230315b621949ea56', 'ie_central': 'c4b4c101bfb36a0205f86c75830211fcbe931e5f04470c6a421c4b3a2d08d99c', 'r_central': 'b99754a397609c2e96ea5b40f3e2cde90eb7382b2f1dfbdf90ea237b7dcbc4d8'}
PRIOR_SCUT_PLAN_HASH={'A': 'd1ca02c16d5e723f7c7b15f3db4d4614f450340de9c752afa314a1c508cbd344', 'B': '1947846830998eff2923be0494fe5b613981c7e4d08437cad72cf0ee1199b707'}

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
            and not d.lower().startswith(('presenceiq_final_e2_work','presenceiq_final_e2r_work')) and not (p/d).is_symlink()) if level<depth else []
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
                    and not re.search(r'final_e(?:1|2r?)_(?:complete|audit)',p.name,re.I)]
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

def canon(x):
    return sha_bytes(json.dumps(x,sort_keys=True,allow_nan=False).encode())


def scut_reconcile(path,part):
    expected,tr,te,published=EXPECTED[part]
    errors=[]; images={}; labels={}; splits={}; rows=[]; categories=Counter()
    with zipfile.ZipFile(path) as z:
        m=members(z)
        for n,i in m.items():
            p=PurePosixPath(n); s=p.stem; ext=p.suffix.lower()
            if ext in {'.jpg','.jpeg','.png','.bmp'}:
                require(s not in images,'Duplicate image stem');images[s]=n
            elif ext=='.xml':
                require(s not in labels,'Duplicate XML stem');labels[s]=n
            elif ext=='.txt' and s.lower() in {'train','val','trainval','test'}:
                k=s.lower();require(k not in splits,'Duplicate split file '+k)
                ids=[PurePosixPath(t.split()[0].replace('\\','/')).stem for t in z.read(i).decode('utf-8-sig').splitlines() if t.strip()]
                require(len(ids)==len(set(ids)),'Repeated IDs in '+k);splits[k]=set(ids)
        train=splits.get('train',set());val=splits.get('val',set());dev=splits.get('trainval',set());test=splits.get('test',set())
        if not dev:dev=train|val
        if train&val or train|val!=dev:errors.append('train + val != trainval or overlap')
        if len(images)!=expected or set(images)!=set(labels):errors.append('Inventory mismatch')
        if len(dev)!=tr or len(test)!=te or dev&test or dev|test!=set(images):errors.append('Development/test split coverage mismatch')
        for idx,s in enumerate(sorted(set(images)&set(labels)),1):
            flags=[];r=dict(id=s,split='test' if s in test else 'development',image_member=images[s],xml_member=labels[s])
            try:
                ib=z.read(m[images[s]]);xb=z.read(m[labels[s]])
                r.update(image_sha256=sha_bytes(ib),xml_sha256=sha_bytes(xb))
                with Image.open(io.BytesIO(ib)) as im:
                    im.load();w,h=im.size;orientation=int(im.getexif().get(274,1))
                r.update(width=w,height=h,exif_orientation=orientation)
                root=ET.fromstring(xb);size=root.find('size');xml_size=None
                if size is not None:
                    try:xml_size=[int(size.findtext('width')),int(size.findtext('height'))]
                    except (ValueError,TypeError):flags.append('invalid_xml_size')
                r['xml_size']=xml_size
                if xml_size is not None and xml_size!=[w,h]:
                    flags.append('xml_size_mismatch')
                    if xml_size==[h,w]:flags.append('xml_size_swapped')
                if orientation!=1:flags.append('nondefault_exif_orientation')
                objs=root.findall('object');seen=set();raw_count=0;valid=0;bad_geom=0;outside=0;repeated=0
                for o in objs:
                    name=(o.findtext('name') or '').strip().lower();categories[name]+=1
                    if name!='person':flags.append('unexpected_category');continue
                    raw_count+=1
                    try:
                        b=o.find('bndbox');xy=tuple(float(b.findtext(k)) for k in ('xmin','ymin','xmax','ymax'))
                        if not all(map(math.isfinite,xy)) or xy[2]<=xy[0] or xy[3]<=xy[1]:raise ValueError('degenerate')
                    except Exception:bad_geom+=1;continue
                    if xy[0]<0 or xy[1]<0 or xy[2]>w+1 or xy[3]>h+1:outside+=1
                    if xy in seen:repeated+=1
                    seen.add(xy);valid+=1
                if bad_geom:flags.append('invalid_geometry')
                if outside:flags.append('out_of_bounds')
                if repeated:flags.append('exact_repeated_box')
                r.update(reference_head_count=raw_count,valid_geometry_count=valid,object_records=len(objs),bad_geometry=bad_geom,outside=outside,repeated_boxes=repeated)
                # Sensitivity only: preserve all original person records, even invalid geometry.
                # No clipping, relabeling, scaling, dropping single boxes or imputing counts.
                r['raw_count_eligible']='unexpected_category' not in flags
                # Reproduce previous strict eligibility exactly (orientation is disclosed separately).
                r['strict_eligible']=not (set(flags)-{'nondefault_exif_orientation','xml_size_swapped'})
            except Exception as e:
                flags.append('unreadable_pair');r['error']=type(e).__name__+': '+str(e);r['raw_count_eligible']=False;r['strict_eligible']=False
            r['flags']=sorted(set(flags));rows.append(r)
            if idx%500==0:print(f'  SCUT {part}: {idx}/{expected} pairs',flush=True)
    test_rows=[r for r in rows if r['split']=='test'];strict=[r for r in test_rows if r['strict_eligible']];raw=[r for r in test_rows if r['raw_count_eligible']]
    check={r['image_member']:(r['image_sha256'],r['xml_sha256'],r['reference_head_count']) for r in strict}
    same_prior=canon(check)==PRIOR_SCUT_PLAN_HASH[part]
    if not same_prior:errors.append('Strict test population differs from E2 receipt; review before inference')
    if len(test_rows)!=te or not strict:errors.append('Test inventory missing')
    # Identical images with different annotations are disclosed, never automatically deduplicated.
    dh=defaultdict(list)
    for r in test_rows:
        if 'image_sha256' in r:dh[r['image_sha256']].append(r)
    dupe_groups=[dict(image_sha256=k,entries=len(v),counts=[x.get('reference_head_count') for x in v]) for k,v in dh.items() if len(v)>1]
    devhash={r['image_sha256'] for r in rows if r['split']=='development' and 'image_sha256' in r}
    summary=dict(part=part,images=len(images),xml=len(labels),split_counts={k:len(v) for k,v in splits.items()},development_count=len(dev),test_count=len(test),strict_count=len(strict),raw_count=len(raw),prior_strict_plan_match=same_prior,raw_head_total=sum(r.get('reference_head_count',0) for r in rows),published_head_total=published,categories=dict(categories),flag_counts=dict(Counter(f for r in rows for f in r['flags'])),test_flag_counts=dict(Counter(f for r in test_rows for f in r['flags'])),test_duplicate_groups=dupe_groups,development_test_exact_overlap=len(devhash&set(dh)),errors=errors)
    summary['status']='READY_COUNT_PROTOCOL_REVIEW' if not errors else 'REVIEW_REQUIRED'
    # No images or object coordinates exported. Keep per-image hashes and counts.
    return dict(summary=summary,rows=rows,primary_plan=strict,sensitivity_plan=raw)


def frame_number(name):
    # Author's sample_frames.py and benchmark_mot.py explicitly use frame_00001.jpg.
    # Never use row index, lexicographic order, or global image ID as time.
    base=PurePosixPath(str(name).replace('\\','/')).name
    m=re.fullmatch(r'frame_(\d+)\.(?:jpg|jpeg|png)',base,re.I)
    return int(m.group(1)) if m else None


def box_diagnostic(b,w,h):
    if not isinstance(b,(list,tuple)) or len(b)!=4:return 'malformed'
    try:x,y,bw,bh=map(float,b)
    except Exception:return 'malformed'
    if not all(map(math.isfinite,(x,y,bw,bh))):return 'nonfinite'
    if bw<=0 or bh<=0:return 'nonpositive_size'
    if x+bw<=0 or y+bh<=0 or x>=w or y>=h:return 'fully_outside'
    if x<0 or y<0 or x+bw>w or y+bh>h:
        if x>=-1 and y>=-1 and x+bw<=w+1 and y+bh<=h+1:return 'boundary_1px'
        return 'partially_outside'
    return 'inside'


def runs_of(rows,step=1,clean=True):
    runs=[];run=[]
    for r in sorted(rows,key=lambda r:r['frame']):
        if clean and not r['clean']:
            if run:runs.append(run);run=[]
            continue
        if run and r['frame']-run[-1]['frame']!=step:runs.append(run);run=[]
        run.append(r)
    if run:runs.append(run)
    return runs


def indoor_reconcile(path,scene):
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(path);rows=[];seqs=defaultdict(list);errors=[];cats=Counter();box_counts=Counter();dup_counts=Counter();patterns=Counter();img_hashes=Counter();object_count=0;area_match=0;area_n=0;meta=pf.schema_arrow.metadata or {}
    hf_features={}
    try:
        h=json.loads(meta.get(b'huggingface',b'{}'));hf_features=h.get('info',{}).get('features',{})
    except Exception:pass
    for batch in pf.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            i=len(rows);r=dict(row=i,scene=scene,flags=[]);flags=r['flags']
            try:
                rec=row.get('recording_id');require(isinstance(rec,str) and rec.strip(),'missing recording_id')
                fn=row.get('file_name');require(isinstance(fn,str) and fn.strip(),'missing file_name')
                # Pseudonymize clip/recording IDs. Path parent hash helps detect
                # whether one recording_id unexpectedly contains multiple clips.
                parent=str(PurePosixPath(fn.replace('\\','/')).parent)
                seq=canon([scene,rec])[:24];r['sequence_key']=seq;r['file_parent_key']=canon(parent)[:16]
                fr=frame_number(fn);r['frame']=fr;r['image_id']=int_exact(row.get('image_id'))
                base=PurePosixPath(fn.replace('\\','/')).name
                patterns[re.sub(r'\d+','#',base)[:100]]+=1
                if fr is None:flags.append('unresolved_frame_filename')
                if row.get('type')!='tracking':flags.append('wrong_type')
                if str(row.get('scene')).lower().replace('-','_')!=scene:flags.append('wrong_scene')
                im=row.get('image');b=im.get('bytes') if isinstance(im,dict) else im
                require(isinstance(b,(bytes,bytearray,memoryview)),'missing image bytes');b=bytes(b);w,h=img_size(b);ih=sha_bytes(b);img_hashes[ih]+=1
                r.update(image_sha256=ih,width=w,height=h)
                if (row.get('width'),row.get('height'))!=(w,h):flags.append('image_size_mismatch')
                objs=obj_rows(row.get('objects'));object_count+=len(objs);ids=defaultdict(list);annotations=[]
                for o in objs:
                    cat=o.get('category');cats[str(cat)]+=1
                    if cat!=0:flags.append('unexpected_category')
                    tid=int_exact(o.get('track_id'))
                    if tid<0:flags.append('negative_id')
                    bb=o.get('bbox');d=box_diagnostic(bb,w,h);box_counts[d]+=1
                    if d!='inside':flags.append('bbox_'+d)
                    # Candidate format verified by MOT author code and area check; do not modify coordinates.
                    if d not in ('malformed','nonfinite') and o.get('area') is not None:
                        ar=float(o['area']);v=float(bb[2])*float(bb[3]);area_n+=1
                        area_match+=int(math.isfinite(ar) and abs(ar-v)<=max(1,abs(v)*.001))
                    # Use exact raw bbox/category/track_id identity for duplicate classification only.
                    objkey=canon([tid,cat,repr(bb)]);ids[tid].append(objkey);annotations.append(objkey)
                dup_types=[]
                for values in ids.values():
                    if len(values)>1:dup_types.append('exact_duplicate_id_box' if len(set(values))==1 else 'conflicting_duplicate_id')
                for d in set(dup_types):flags.append(d);dup_counts[d]+=1
                r.update(raw_objects=len(objs),unique_track_ids=len(ids),annotation_sha256=canon(annotations))
            except Exception as e:flags.append('row_error');r['error']=type(e).__name__+': '+str(e)
            r['flags']=sorted(set(flags));r['clean']=not r['flags'];rows.append(r)
            if r.get('sequence_key') is not None and r.get('frame') is not None:seqs[r['sequence_key']].append(r)
        if len(rows)%200<8:print(f'  {scene}: {len(rows)}/{pf.metadata.num_rows} rows',flush=True)
    summaries=[];plans=[];short=[]
    for seq,rr in sorted(seqs.items()):
        nums=Counter(r['frame'] for r in rr);parents={r['file_parent_key'] for r in rr};rr=sorted(rr,key=lambda r:r['frame'])
        steps=Counter(b['frame']-a['frame'] for a,b in zip(rr,rr[1:]));idsteps=Counter(b['image_id']-a['image_id'] for a,b in zip(rr,rr[1:]))
        for r in rr:
            if nums[r['frame']]>1:r['flags'].append('duplicate_frame_index')
            if len(parents)>1:r['flags'].append('multiple_file_parents')
            if img_hashes.get(r.get('image_sha256'),0)>1:r['flags'].append('duplicate_image_bytes')
            r['flags']=sorted(set(r['flags']));r['clean']=not r['flags']
        runs=runs_of(rr,1,True);longest=sorted(runs,key=lambda x:(-len(x),x[0]['frame']))[0] if runs else []
        summaries.append(dict(sequence_key=seq,frames=len(rr),file_parent_count=len(parents),first=rr[0]['frame'],last=rr[-1]['frame'],frame_steps={str(k):v for k,v in steps.items()},image_id_steps={str(k):v for k,v in idsteps.items()},clean_frames=sum(r['clean'] for r in rr),longest_clean_step1=len(longest),all_step1_run_lengths=[len(x) for x in runs_of(rr,1,False)]))
        # Fixed pre-inference quality gate: one central 100-frame window of
        # longest clean consecutive run per recording. No joining across gaps.
        # Shorter 50-frame candidates are diagnostic only, not silently substituted.
        for n,dest in [(100,plans),(50,short)]:
            if len(longest)>=n:
                start=(len(longest)-n)//2;dest.append(dict(scene=scene,sequence_key=seq,frame_count=n,rows=longest[start:start+n]))
    if len(rows)!=pf.metadata.num_rows or len(rows)!=EXPECTED_ROWS[scene]:errors.append('Row total differs from pinned E2 release')
    unresolved=sum(r.get('frame') is None for r in rows)
    if unresolved:errors.append(f'{unresolved} unresolved frame filenames')
    if not plans:errors.append('No clean contiguous 100-frame candidate under step=1')
    summary=dict(scene=scene,rows=len(rows),metadata_rows=pf.metadata.num_rows,objects=object_count,categories=dict(cats),bbox_diagnostics=dict(box_counts),area_xywh_matches=area_match,area_compared=area_n,duplicate_id_frame_types=dict(dup_counts),flag_counts=dict(Counter(f for r in rows for f in r['flags'])),filename_patterns=dict(patterns),schema=str(pf.schema_arrow),hf_category_feature=hf_features.get('objects',{}),recordings=summaries,clean_rows=sum(r['clean'] for r in rows),candidate100=len(plans),candidate50=len(short),errors=errors,status='CANDIDATE_ONLY_REVIEW_REQUIRED')
    return dict(summary=summary,rows=rows,primary_candidates=plans,short_candidates=short)


def main(cfg):
    print('PRESENCEIQ FINAL-E2R | CPU | annotation reconciliation | no inference',flush=True)
    if not(cfg['accept_scut_terms'] and cfg['accept_indoorcrowd_terms']):
        print('[PERMISSION REQUIRED] Review the original dataset terms and set both accept_* flags True only if permitted. No data read.');return
    resolved=resolve_input(cfg)
    if resolved is None:return
    mode,source,selected=resolved
    if importlib.util.find_spec('pyarrow') is None:subprocess.check_call([sys.executable,'-m','pip','-q','install','pyarrow'])
    work=Path(cfg['work_dir']);work.mkdir(parents=True,exist_ok=True);out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    results={};receipts={};blocked={}
    code_sha=sha_bytes(CODE_ID.encode()) if 'CODE_ID' in globals() else VERSION
    with (zipfile.ZipFile(source) if mode=='combined' else nullcontext(None)) as z:
        if z is not None:
            m=members(z);require(locate(m)==selected,'Combined ZIP changed')
            if shutil.disk_usage(work).free<max(m[n].file_size for n in selected.values())+256*1024**2:
                print('[ACTION REQUIRED] Not enough temporary disk; upload individual files.');return
        for k,n in sorted(selected.items()):
            tmp=work/('temporary_'+k+PurePosixPath(n).suffix) if z is not None else None
            path=tmp if tmp is not None else Path(n)
            try:
                if z is not None:
                    with z.open(m[n]) as f,tmp.open('wb') as g:shutil.copyfileobj(f,g,1<<20)
                sh=digest(path)
                require(sh==PINNED_MEMBERS[k],'File differs from previous audited E2 member; restore exact original')
                print('[PIN PASS]',k,flush=True)
                token=canon([VERSION,code_sha,k,sh]);cp=work/(k+'_'+token+'.json')
                if cfg['resume'] and cp.is_file():
                    saved=read_json(cp);require(saved['receipt']==token and canon(saved['result'])==saved['payload_sha'],'Checkpoint integrity failed');res=saved['result'];print('[RESUME]',k,flush=True)
                else:
                    res=scut_reconcile(path,k) if k in ('A','B') else indoor_reconcile(path,k)
                    atomic_json(cp,dict(receipt=token,payload_sha=canon(res),result=res))
                results[k]=res;receipts[k]={'member':n if z is not None else Path(n).name,'sha256':sh,'size':path.stat().st_size};print('[RECONCILED]',k,res['summary']['status'],flush=True)
            except Exception as e:
                blocked[k]=f'{type(e).__name__}: {e}';print('[BLOCKED]',k,blocked[k],flush=True)
            finally:
                if tmp is not None and tmp.exists():tmp.unlink()
    summary={k:r['summary'] for k,r in results.items()}
    scut_ready=all(summary.get(k,{}).get('status')=='READY_COUNT_PROTOCOL_REVIEW' for k in ('A','B'))
    candidates=[p for k in SCENES for p in results.get(k,{}).get('primary_candidates',[])]
    short=[p for k in SCENES for p in results.get(k,{}).get('short_candidates',[])]
    total=sum(summary.get(k,{}).get('rows',0) for k in SCENES)
    # Keep eligibility decisions pre-prediction. Never advertise semantic confirmation
    # of IndoorCrowd automatically; official author code describes 3 fps golden clips
    # while public dataset card describes 5 fps video sampling.
    protocol=dict(version=VERSION,prior_e1_sha256=E1_SHA,prior_e2_sha256=E2_SHA,model_sha256=MODEL_SHA,git_ref=FROZEN_REF,training=False,external_tuning=False,
      scut=dict(status='READY_FOR_REVIEW' if scut_ready else 'REVIEW_REQUIRED',primary='Part A official strict test subset; Part B separately reported',sensitivity='all original person-object counts in readable image/XML pairs, flag geometry/dimension issues; never silently repair or exclude after inference',metrics=['MAE','RMSE','signed bias','exact count agreement','paired FP32/FP16 disagreement'],confidence=.25,imgsz=640,nms_iou=.70,max_det=300,class_id=0,limitations='Visible-head reference versus body detector; not body mAP or tracking. Retain exact duplicate images and report deduplicated sensitivity if consistent labels.'),
      indoor=dict(status='SEMANTIC_REVIEW_REQUIRED',observed_rows=total,published_rows=2552,selection='one central 100-frame window of longest clean consecutive filename-index run per recording; earliest tie; 50-frame plans diagnostic only',box_format_candidate='top-left XYWH per authors MOT code',category_candidate=0,frame_step_candidate=1,fps_status='Unresolved: project page 5 FPS general sampling; authors benchmark_mot.py FRAME_RATE=3 for golden_tracker clips; confirm release semantics',metrics=['HOTA','IDF1','MOTA','DetA','AssA','count MAE','FP','FN','ID switches'],methods=['FP32','FP16','PATU_V2','V21','CONFIDENCE','PERIODIC','RANDOM','INIT_PERIODIC','INIT_RANDOM'],baselines=['B0','B1'],budget_primary=20,random_seeds=[42,43,44],detector=dict(imgsz=640,confidence=.10,nms_iou=.70,max_det=300,class_id=0),constraints='offline anonymous benchmark only; no use for surveillance or re-identification; no frame concatenation or GT interpolation by us; no dropped boxes from accepted frames'))
    report=dict(version=VERSION,status='RECONCILIATION_COMPLETE_REVIEW_REQUIRED' if not blocked else 'PARTIAL_REVIEW_REQUIRED',prior_e2_sha256=E2_SHA,receipts=receipts,blocked=blocked,scut_ready_for_review=scut_ready,indoor_ready=False,indoor_rows=total,indoor_candidate100=len(candidates),indoor_candidate50=len(short),results=summary)
    payloads={'audit_summary.json':report,'proposed_protocol.json':protocol,'scut_test_plan.json':{k:{'strict':results[k]['primary_plan'],'raw_count_sensitivity':results[k]['sensitivity_plan']} for k in ('A','B') if k in results},'scut_pair_audit.json':{k:results[k]['rows'] for k in ('A','B') if k in results},'indoor_row_audit.json':{k:results[k]['rows'] for k in SCENES if k in results},'indoor_candidate_plan.json':{'primary100':candidates,'diagnostic50':short}}
    data={k:json.dumps(v,indent=2,sort_keys=True,allow_nan=False).encode() for k,v in payloads.items()}
    manifest={k:sha_bytes(v) for k,v in data.items()};data['manifest.json']=json.dumps(manifest,indent=2,sort_keys=True).encode()
    dest=out/'PresenceIQ_FINAL_E2R_AUDIT.zip';tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as zz:
        for k,v in data.items():zz.writestr(k,v)
    with zipfile.ZipFile(tmp) as zz:require(zz.testzip() is None and all(sha_bytes(zz.read(k))==v for k,v in manifest.items()),'Report integrity failed')
    os.replace(tmp,dest)
    print('\n[SCUT READY FOR REVIEW]',scut_ready,'[INDOOR]',total,'rows |',len(candidates),'100-frame candidates |',len(short),'50-frame diagnostics',flush=True)
    for k,s in summary.items():
        if k in ('A','B'):print(k,'splits',s['split_counts'],'strict',s['strict_count'],'raw',s['raw_count'],'prior match',s['prior_strict_plan_match'],'errors',s['errors'])
        else:print(k,'recordings',len(s['recordings']),'clean rows',s['clean_rows'],'patterns',s['filename_patterns'],'100-frame',s['candidate100'],'50-frame',s['candidate50'],'errors',s['errors'])
    print('[FINAL-E2R AUDIT EXPORTED]',dest,dest.stat().st_size,'bytes. No inference run.',flush=True)
    if cfg['auto_download_report']:
        try:
            from google.colab import files
            files.download(str(dest))
        except Exception:print('Download the ZIP manually using the Files sidebar.')
    return dest

if __name__=='__main__':main(CFG)
