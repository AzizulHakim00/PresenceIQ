# PresenceIQ V13.2C R3 — single-cell baseline reconstruction audit, not a sensitivity sweep.
import os, sys, io, json, hashlib, zipfile, pickle, time, inspect, subprocess, shutil
from pathlib import Path
from types import SimpleNamespace
import importlib.metadata as im
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from IPython.display import display

CFG = dict(input_zip='/content/PresenceIQ_V13_2_checkpoint.zip',
           resume_zip='/content/PresenceIQ_V13_2C_R3_checkpoint.zip',
           image_hw=(1080,1920),  # candidate: height supported by boundary values; width NOT recorded
           frame_rate=30,       # original callback default if constructor accepts frame_rate
           tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,
                        new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True),
           install_exact=True, download=True, max_new_runs=None)
VARS=('GPU_FP32','GPU_FP16')
BOX=['x1','y1','x2','y2']; RAW=BOX+['confidence','class_id']; POST=['source_frame']+RAW+['local_track_id']
EXPECTED={'GPU_FP32':(23256,19353),'GPU_FP16':(23236,19827)}
# Each run uses a fresh tracker. No change to tracker thresholds.
DESIGNS=[('D1_saved32_native','GPU_FP32','float32','native'),
         ('D1_saved32_native','GPU_FP16','float32','native'),
         ('D2_saved32_raw','GPU_FP32','float32','raw'),
         ('D2_saved32_raw','GPU_FP16','float32','raw'),
         ('D3_half_native','GPU_FP16','float16','native'),
         ('D4_half_raw','GPU_FP16','float16','raw')]
MIN_IOU=.95; MIN_MEAN_IOU=.999  # identical thresholds to R2; no relaxation

def sha(b): return hashlib.sha256(b).hexdigest()
def jb(o): return json.dumps(o,indent=2,sort_keys=True,default=str,allow_nan=False).encode()
def csv(d): return d.to_csv(index=False).encode()
def read_csv(b): return pd.read_csv(io.BytesIO(b),float_precision='round_trip')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def ver(p):
    try: return im.version(p)
    except im.PackageNotFoundError: return None

def load_input(path):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None,'ZIP CRC failed')
        names=z.namelist(); require(len(names)==len(set(names)),'Duplicate ZIP member')
        manifests=[n for n in names if n.endswith('/manifest.json')]
        require(len(manifests)==1,'Expected exactly one V13.2 manifest')
        manifest=json.loads(z.read(manifests[0])); root=manifests[0].rsplit('/',1)[0]
        protocol=manifest['protocol']; require(protocol['version']=='V13.2-prepost-v1','Unexpected input protocol')
        expected_timeline=list(range(*protocol['process'],protocol['stride']))
        # process is half-open; expected 832 rows
        data={}; hashes={}
        for v in VARS:
            folder=f'{root}/{v}/'; done=json.loads(z.read(folder+'done.json'))
            require(done['run_id']==manifest['run_id'] and done['variant']==v,'Run ID mismatch')
            require(done['half']==(v=='GPU_FP16'),'Precision metadata mismatch')
            frames,pre,post=[None]*3
            tables=[]
            for n in ('frames.csv.gz','pre_boxes.csv.gz','post_boxes.csv.gz'):
                b=z.read(folder+n); h=sha(b); require(h==done['sha256'][n],f'Hash failed: {v}/{n}')
                hashes[folder+n]=h; tables.append(pd.read_csv(io.BytesIO(b),compression='gzip',float_precision='round_trip'))
            frames,pre,post=tables
            require(frames.source_frame.tolist()==expected_timeline and len(frames)==832,'Frame order or coverage mismatch')
            core=frames.loc[frames.is_core.eq(1),'source_frame'].tolist()
            require(core==[f for f in expected_timeline if protocol['core'][0]<=f<protocol['core'][1]] and len(core)==750,'Core manifest mismatch')
            for label,d,required in [('pre',pre,['source_frame','is_core']+RAW),('post',post,POST+['is_core'])]:
                require(set(required)<=set(d.columns),f'{v} {label}: missing columns')
                require(d.source_frame.is_monotonic_increasing and d.source_frame.isin(expected_timeline).all(),'Detection frame order mismatch')
                require(d.is_core.eq(d.source_frame.isin(core).astype(int)).all(),'Core flags mismatch')
                a=d[RAW].to_numpy(float); require(np.isfinite(a).all() and (a[:,2]>a[:,0]).all() and (a[:,3]>a[:,1]).all(),'Invalid box')
                require(((a[:,4]>=0)&(a[:,4]<=1)).all() and (a[:,5]==0).all(),'Invalid score/class')
                counts=d.groupby('source_frame').size().reindex(expected_timeline,fill_value=0).to_numpy()
                require(np.array_equal(counts,frames[label+'_count'].to_numpy()),f'{v}/{label}: count mismatch')
            require(post.local_track_id.ge(0).all() and not post.duplicated(['source_frame','local_track_id']).any(),'Unexpected baseline track IDs')
            require((int(pre.is_core.sum()),int(post.is_core.sum()))==EXPECTED[v],'Core totals mismatch')
            data[v]=(frames,pre,post)
        require(data[VARS[0]][0][['source_frame','is_core']].equals(data[VARS[1]][0][['source_frame','is_core']]),'Frame manifests differ')
    return manifest,data,hashes,expected_timeline,core

def quantify(data):
    rows=[]
    for v,(_,pre,_) in data.items():
        a=pre[BOX].to_numpy(float)
        for dtype in ('float32','float16'):
            delta=np.abs(a-a.astype(dtype).astype(float))
            rows.append(dict(variant=v,dtype=dtype,boxes=len(a),changed_boxes=int(np.any(delta>0,axis=1).sum()),
                             changed_boxes_gt_1e5=int(np.any(delta>1e-5,axis=1).sum()),max_abs_coordinate_change=float(delta.max())))
    return pd.DataFrame(rows)

def iou(a,b):
    if not len(a) or not len(b): return np.zeros((len(a),len(b)))
    inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(2)
    aa=(a[:,2:]-a[:,:2]).prod(1); bb=(b[:,2:]-b[:,:2]).prod(1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)

def groups(d): return {int(f):g for f,g in d.groupby('source_frame',sort=False)}
def audit(ref,cand,timeline,core):
    ga,gb=groups(ref),groups(cand); empty=pd.DataFrame(columns=POST); rows=[]; pairs=[]
    first=None; first_detail=[]; mapping_a={}; mapping_b={}
    for f in timeline:
        x=ga.get(f,empty); y=gb.get(f,empty)
        m=iou(x[BOX].to_numpy(float),y[BOX].to_numpy(float))
        if m.size:
            r,c=linear_sum_assignment(-((m>=MIN_IOU)*(max(m.shape)+1)+m)); k=m[r,c]>=MIN_IOU; r,c=r[k],c[k]
        else: r,c=np.array([],int),np.array([],int)
        ids=list(zip(x.local_track_id.to_numpy()[r],y.local_track_id.to_numpy()[c])); pairs.extend((f,int(a),int(b)) for a,b in ids)
        bad_id=False
        for a,b in ids:
            if (a<0)!=(b<0): bad_id=True
            if a>=0 and b>=0:
                if (a in mapping_a and mapping_a[a]!=b) or (b in mapping_b and mapping_b[b]!=a): bad_id=True
                mapping_a.setdefault(a,b); mapping_b.setdefault(b,a)
        coord=np.abs(x[BOX].to_numpy(float)[r]-y[BOX].to_numpy(float)[c]); score=np.abs(x.confidence.to_numpy(float)[r]-y.confidence.to_numpy(float)[c])
        n=len(r); sm=float(m[r,c].sum()); bad=len(x)!=len(y) or n!=len(x) or n!=len(y) or (n and sm/n<MIN_MEAN_IOU) or bad_id
        rows.append(dict(source_frame=f,is_core=int(f in core),reference_count=len(x),candidate_count=len(y),delta=len(y)-len(x),matched=n,reference_only=len(x)-n,candidate_only=len(y)-n,iou_sum=sm,mean_iou=sm/n if n else None,track_mapping_conflict=bool(bad_id),max_matched_coordinate_delta=float(coord.max()) if coord.size else None,max_matched_score_delta=float(score.max()) if score.size else None,local_divergence=bool(bad)))
        if bad and first is None:
            first=f; first_detail=[x.assign(side='reference'),y.assign(side='candidate')]
    d=pd.DataFrame(rows); ids=pd.DataFrame(pairs,columns=['source_frame','reference_id','candidate_id']); summary=[]
    for scope,t in [('all',d),('core',d[d.is_core.eq(1)])]:
        p=ids[ids.source_frame.isin(t.source_frame)][['reference_id','candidate_id']].drop_duplicates()
        q=p[(p.reference_id>=0)&(p.candidate_id>=0)]
        bij=bool(((p.reference_id>=0)==(p.candidate_id>=0)).all() and not q.reference_id.duplicated().any() and not q.candidate_id.duplicated().any())
        match=int(t.matched.sum()); mi=float(t.iou_sum.sum()/max(1,match)); exact=float(t.delta.eq(0).mean()); ro=int(t.reference_only.sum()); co=int(t.candidate_only.sum())
        passed=bool(exact==1 and ro==co==0 and mi>=MIN_MEAN_IOU and bij)
        failures=t.loc[t.local_divergence,'source_frame']
        summary.append(dict(scope=scope,passed=passed,frames=len(t),reference_detections=int(t.reference_count.sum()),candidate_detections=int(t.candidate_count.sum()),bias=float(t.delta.mean()),mae=float(t.delta.abs().mean()),exact_agreement=exact,matched=match,reference_only=ro,candidate_only=co,mean_iou=mi,track_id_bijection=bij,first_local_divergence=int(failures.iloc[0]) if len(failures) else None))
    return summary,d,ids,pd.concat(first_detail,ignore_index=True) if first_detail else pd.DataFrame(columns=POST+['side'])

def locate():
    target=Path(CFG['input_zip']); out=Path(CFG['resume_zip']); out.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file(): return target
    choices=[p for p in target.parent.glob('PresenceIQ_V13_2_checkpoint*.zip') if p.is_file()]
    if len(choices)==1: return choices[0]
    from google.colab import files
    print('Upload original V13.2 ZIP and optionally R3 resume ZIP (not R2).')
    up=files.upload(); original=[]
    for n in up:
        if '13_2c_r3' in n.lower() and n.lower().endswith('.zip'):
            if Path(n).resolve()!=out.resolve(): shutil.copyfile(n,out)
        elif n.lower().endswith('.zip') and '13_2c' not in n.lower(): original.append(Path(n))
    require(len(original)==1,'Upload exactly one original V13.2 ZIP')
    return original[0]

def setup(recorded):
    packages={'ultralytics':recorded['ultralytics'],'lap':recorded['lap']}
    needed=[f'{p}=={v}' for p,v in packages.items() if ver(p)!=v]
    if needed:
        require(CFG['install_exact'],'Exact tracker packages missing')
        require(not any(p in sys.modules for p in packages if ver(p)!=packages[p]),'Restart runtime before changing loaded tracker package')
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*needed])
    import torch, cv2, ultralytics, scipy, lap
    from ultralytics.engine.results import Results, Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.track import on_predict_postprocess_end
    require(ultralytics.__version__==recorded['ultralytics'] and ver('lap')==recorded['lap'],'Tracker version mismatch')
    # No model and no video. CPU only. All other package differences explicitly recorded.
    actual=dict(ultralytics=ultralytics.__version__,lap=ver('lap'),numpy=np.__version__,scipy=scipy.__version__,opencv=cv2.__version__,torch=torch.__version__,python=sys.version.split()[0])
    versions=pd.DataFrame([dict(package=k,recorded=recorded.get(k),actual=v,match=recorded.get(k)==v) for k,v in actual.items()])
    return torch,Results,Boxes,BYTETracker,on_predict_postprocess_end,versions

def replay(v,dtype,mode,data,timeline,api):
    torch,Results,Boxes,BYTETracker,callback,_=api
    kwargs={'args':SimpleNamespace(**CFG['tracker'],device='cpu')}
    if 'frame_rate' in inspect.signature(BYTETracker).parameters: kwargs['frame_rate']=CFG['frame_rate']
    tracker=BYTETracker(**kwargs); h,w=CFG['image_hw']; dummy=np.zeros((h,w,3),np.uint8)
    predictor=SimpleNamespace(args=SimpleNamespace(task='detect',mode='track'),dataset=SimpleNamespace(mode='image',bs=1),trackers=[tracker],vid_path=[None],results=[],save_dir=Path('/content'),_feats=None,device=torch.device('cpu'))
    src=groups(data[v][1]); rows=[]; start=time.perf_counter(); source=inspect.getsource(callback)
    # Raw path is a deliberately separate diagnostic: no Results.update clipping.
    for i,f in enumerate(timeline):
        a=src[f][RAW].to_numpy(dtype) if f in src else np.empty((0,6),dtype=dtype)
        if mode=='native':
            predictor.results=[Results(orig_img=dummy,path='001.avi',names={0:'person'},boxes=torch.from_numpy(a.copy()))]
            callback(predictor,persist=True)
            box=predictor.results[0].boxes
            arr=box.data.detach().cpu().numpy() if box is not None else np.empty((0,6))
            if arr.shape[1]==7: rows.extend([f,*map(float,r[:4]),float(r[5]),float(r[6]),int(r[4])] for r in arr)
            elif arr.shape[1]==6: rows.extend([f,*map(float,r),-1] for r in arr)
            else: raise ValueError(f'Unexpected native boxes {arr.shape}')
        else:
            # Mirror empty handling of recorded callback, keep raw tracker output.
            import re
            skip=bool(re.search(r'if\s+len\(det\)\s*==\s*0\s*:\s*\n\s*continue',source))
            tr=np.empty((0,8)) if skip and not len(a) else np.asarray(tracker.update(Boxes(a.copy(),(h,w)),dummy))
            if len(tr):
                require(tr.ndim==2 and tr.shape[1]==8,f'Unexpected tracker output {tr.shape}')
                rows.extend([f,*map(float,r[:4]),float(r[5]),float(r[6]),int(r[4])] for r in tr)
            elif not ('not t.is_activated' in source and 'result[:0]' in source and any(not t.is_activated for t in tracker.tracked_stracks)):
                rows.extend([f,*map(float,r),-1] for r in a)
        if (i+1)%200==0 or i+1==len(timeline): print(f'  {v} {i+1}/{len(timeline)} | {time.perf_counter()-start:.1f}s',flush=True)
    return pd.DataFrame(rows,columns=POST)

def main():
    print('='*78+'\nPRESENCEIQ V13.2C R3 | BASELINE RECONSTRUCTION AUDIT | CPU ONLY\n'+'='*78)
    path=locate(); out=Path(CFG['resume_zip']); manifest,data,hashes,timeline,core=load_input(path)
    print('[INPUT PASS] 6/6 SHA256, 832 aligned frames, 750 core per variant')
    print('ZIP SHA256:',sha(path.read_bytes())); quant=quantify(data); display(quant)
    print('[ASSUMPTION] image_hw',CFG['image_hw'],'not explicitly stored; tracker settings from prior audit, not embedded in ZIP.')
    try:
        api=setup(manifest['protocol']['environment'])
    except Exception:
        import traceback
        report=out.with_name('PresenceIQ_V13_2C_R3_preflight.zip')
        with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('input_manifest.json',jb(manifest)); z.writestr('dtype_quantization.csv',csv(quant))
            z.writestr('setup_error.txt',traceback.format_exc())
            z.writestr('input_hashes.json',jb(hashes))
        print('[SETUP BLOCKED] Exact packages or API unavailable. No replay performed. See',report)
        if CFG['download'] and 'google.colab' in sys.modules:
            from google.colab import files
            files.download(str(report))
        return
    versions=api[-1]; display(versions)
    callback=inspect.getsource(api[4]); tracker_src=inspect.getsource(api[3]);
    protocol=dict(revision='R3.1',input_sha256=sha(path.read_bytes()),file_hashes=hashes,config={k:v for k,v in CFG.items() if k not in ('input_zip','resume_zip','download','max_new_runs','install_exact')},versions=versions.to_dict('records'),callback_sha256=sha(callback.encode()),tracker_sha256=sha(tracker_src.encode()),designs=DESIGNS,min_iou=MIN_IOU,min_mean_iou=MIN_MEAN_IOU)
    key=sha(jb(protocol)); artifacts={}; completed={}; errors={}
    if out.exists():
        with zipfile.ZipFile(out) as z:
            require(z.testzip() is None,'R3 resume CRC failed'); m=json.loads(z.read('manifest.json'))
            require(m['protocol_key']==key,'Resume environment/config differs. Rename old R3 ZIP before fresh run.')
            for n,h in m['outputs'].items():
                b=z.read(n); require(sha(b)==h,'Resume hash mismatch: '+n); artifacts[n]=b
            completed=m['completed']; errors=m.get('errors',{})
        print('[RESUME]',len(completed),'verified runs')
    artifacts.update({'input_manifest.json':jb(manifest),'protocol.json':jb(protocol),'dtype_quantization.csv':csv(quant),'dependency_audit.csv':csv(versions),'callback_source.py':callback.encode(),'tracker_source.py':tracker_src.encode()})
    def pack(status):
        rows=[r for ss in completed.values() for r in ss]
        artifacts['baseline_audit.csv']=csv(pd.DataFrame(rows)); artifacts['errors.json']=jb(errors)
        artifacts['summary.pkl']=pickle.dumps(dict(protocol=protocol,completed=completed,errors=errors))
        m=dict(status=status,protocol_key=key,completed=completed,errors=errors,outputs={n:sha(b) for n,b in artifacts.items()})
        tmp=out.with_suffix('.tmp'); out.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for n,b in artifacts.items(): z.writestr(n,b)
            z.writestr('manifest.json',jb(m))
        os.replace(tmp,out); print('[CHECKPOINT]',status,f'{out.stat().st_size/2**20:.2f} MiB')
    pack('IN_PROGRESS'); new=0
    try:
        for name,v,dtype,mode in DESIGNS:
            rid=f'{name}/{v}'
            if rid in completed: print('[SKIP VERIFIED]',rid); continue
            if CFG['max_new_runs'] is not None and new>=CFG['max_new_runs']: break
            new+=1; print('[RUN]',rid,dtype,mode)
            try:
                candidate=replay(v,dtype,mode,data,timeline,api)
                s,frames,ids,first=audit(data[v][2],candidate,timeline,set(core))
                s=[dict(design=name,variant=v,dtype=dtype,mode=mode,**r) for r in s]
                # Normalize nullable values from Python/pandas for JSON and resume.
                artifacts.update({f'runs/{rid}/replay.csv':csv(candidate),f'runs/{rid}/frame_audit.csv':csv(frames),f'runs/{rid}/id_pairs.csv':csv(ids),f'runs/{rid}/first_divergence_boxes.csv':csv(first)})
                completed[rid]=s; errors.pop(rid,None); display(pd.DataFrame(s))
            except Exception as e:
                import traceback
                errors[rid]=traceback.format_exc(); print('[DIAGNOSTIC RUN ERROR]',rid,type(e).__name__,str(e))
            pack('IN_PROGRESS')
        rows=[r for ss in completed.values() for r in ss]; display(pd.DataFrame(rows))
        # Only the corrected common native path can authorize the next research stage.
        primary=[completed.get(f'D1_saved32_native/{v}',[]) for v in VARS]
        gate=all(len(x)==2 and all(r['passed'] for r in x) for x in primary)
        status=('BASELINE_PASS' if gate else 'BASELINE_NOT_REPRODUCED') if len(completed)==len(DESIGNS) else ('DIAGNOSTIC_ERRORS' if errors else 'PARTIAL')
        if errors: print('[NOTICE] Some diagnostics raised exceptions; see errors.json; rerun retries failed runs.')
        print('[FINAL]',status,'|',len(completed),'/',len(DESIGNS),'completed | Native common baseline gate:',gate,'| No threshold sweep executed.')
        print('Empirical agreement gate only; missing original dtype/shape and dependency differences must be documented.')
        pack(status)
    finally:
        if CFG['download'] and out.exists() and 'google.colab' in sys.modules:
            from google.colab import files
            files.download(str(out))

if __name__=='__main__': main()
