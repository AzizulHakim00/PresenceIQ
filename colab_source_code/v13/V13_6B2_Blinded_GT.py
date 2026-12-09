# PresenceIQ V13.6B2 | blinded temporal annotation and accuracy evaluation
# CPU only. No YOLO inference or training. PREPARE -> human review -> EVALUATE.
from pathlib import Path
import os, sys, io, json, hashlib, zipfile, shutil, tempfile, subprocess, re, math, importlib.metadata as md
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
CFG=dict(stage='PREPARE', windows='ALL', # or ['006_W01'] for an incremental pilot
    dataset='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/downloads/part1/part1.zip',
    previous='/content/drive/MyDrive/PresenceIQ/V13_6A_frozen/PresenceIQ_V13_6A_COMPLETE.zip',
    drive_dir='/content/drive/MyDrive/PresenceIQ/V13_6B2_ground_truth',
    mount_drive=True, auto_download=False, import_reviews=True,
    require_all_windows=True, # False allows explicit partial, descriptive pilot only
    budgets=[20], # primary budget; endpoints included automatically. [10,20,30] optional
    max_new_jobs=None, trackeval='1.1.0')
VERSION='V13.6B2-blinded-GT-v1'
A_SHA='bf43f260a4f00b6d598b6f2e0435d7402fcac2506d8d6c827e2be3ce7f0419f3'
RAW_SHA='39e87e5974a0002efc364792daacb6f4f77a8becff1352b0212cd797bd9c5ed6'
DESIGN_SHA='7fa061bd8e23c340c4cfeea9ab36b202fa25a6e1e6cd96c28b34510ddd8a8152'
GUIDELINE='Tight visible-body box for each person present and visually distinguishable, including partially occluded persons. Exclude fully invisible persons and images of people. Use anonymous persistent IDs within each window; no real names or face recognition. Copy previous reviewed boxes only as drafts. Review every frame, including missing and extra boxes, and resolve IDs. Reviewer should not inspect tracker outputs. No automatic GT creation or claims of independent adjudication.'
DATASET_CENTRAL_SHA='a1a39f318bcf44065e601c4c937c4ad6657fcaa2b2cd60a3ea3c412853bb9a86'
DATASET_SIZE=9998708352
WINDOW_PLAN=[{'window': '006_W01', 'group': '006', 'split': 'test', 'start': 2856, 'end': 3156, 'stride': 3, 'fps': 25.0, 'frames': 8868, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/006.avi', 'role': 'previously_used_detector_test_group'}, {'window': '006_W02', 'group': '006', 'split': 'test', 'start': 5712, 'end': 6012, 'stride': 3, 'fps': 25.0, 'frames': 8868, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/006.avi', 'role': 'previously_used_detector_test_group'}, {'window': '012_W01', 'group': '012', 'split': 'val', 'start': 4998, 'end': 5298, 'stride': 3, 'fps': 25.0, 'frames': 15296, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/012.avi', 'role': 'additional_development_video'}, {'window': '012_W02', 'group': '012', 'split': 'val', 'start': 9997, 'end': 10297, 'stride': 3, 'fps': 25.0, 'frames': 15296, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/012.avi', 'role': 'additional_development_video'}, {'window': '013_W01', 'group': '013', 'split': 'test', 'start': 8275, 'end': 8575, 'stride': 3, 'fps': 25.0, 'frames': 25125, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/013.avi', 'role': 'previously_used_detector_test_group'}, {'window': '013_W02', 'group': '013', 'split': 'test', 'start': 16550, 'end': 16850, 'stride': 3, 'fps': 25.0, 'frames': 25125, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/013.avi', 'role': 'previously_used_detector_test_group'}, {'window': '017_W01', 'group': '017', 'split': 'test', 'start': 3723, 'end': 4023, 'stride': 3, 'fps': 25.0, 'frames': 11471, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/017.avi', 'role': 'previously_used_detector_test_group'}, {'window': '017_W02', 'group': '017', 'split': 'test', 'start': 7447, 'end': 7747, 'stride': 3, 'fps': 25.0, 'frames': 11471, 'width': 1920, 'height': 1080, 'member': 'AIRC-SMARTCLASS A Multi-Modal Classroom Dataset fo/Data/Videos/017.avi', 'role': 'previously_used_detector_test_group'}]
XY=['x1','y1','x2','y2'];RAW=XY+['confidence','class_id'];TRACK=RAW+['track_id']
XY=['x1','y1','x2','y2'];RAW=XY+['confidence','class_id'];TRACK=RAW+['track_id']
XY=['x1','y1','x2','y2'];RAW=XY+['confidence','class_id'];TRACK=RAW+['track_id']

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def jb(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def sha(x):return hashlib.sha256(x).hexdigest()

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()

def atomic(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_bytes(b);os.replace(t,p)

def dump(p,x):atomic(p,jb(x)+b'\n')

def read(p):return json.loads(Path(p).read_bytes())

def csv(p,rows,cols=None):atomic(p,pd.DataFrame(rows,columns=cols).to_csv(index=False).encode())

def version(k):
    try:return md.version(k)
    except md.PackageNotFoundError:return None

def verify_zip(p,expected=None):
    if expected:require(digest(p)==expected,'Archive fingerprint mismatch '+str(p))
    with zipfile.ZipFile(p) as z:
        names=z.namelist();m=json.loads(z.read('manifest.json'));h=m['file_hashes'];require(len(names)==len(set(names)) and set(names)==set(h)|{'manifest.json'},'Archive inventory mismatch');require(all(sha(z.read(n))==v for n,v in h.items()),'Archive member hash failure');return m

def iou(a,b):
    x=np.array([[q[k] for k in XY] for q in a],float).reshape(-1,4);y=np.array([[q[k] for k in XY] for q in b],float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(x[:,None,2:],y[None,:,2:])-np.maximum(x[:,None,:2],y[None,:,:2])).prod(2);return inter/np.maximum((x[:,2:]-x[:,:2]).prod(1)[:,None]+(y[:,2:]-y[:,:2]).prod(1)[None,:]-inter,1e-15)

def match(m):
    if not m.size:return []
    a,b=linear_sum_assignment(-((m>=.5)*(min(m.shape)+1+m)));return [(int(i),int(j)) for i,j in zip(a,b) if m[i,j]>=.5]

def fingerprint(z):
    h=hashlib.sha256()
    for i in z.infolist():h.update(json.dumps([i.filename,i.file_size,i.CRC,i.compress_size],ensure_ascii=False).encode());h.update(b'\n')
    return h.hexdigest()

def zip_payload(p,members,schema,status,signature):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        hashes={}
        for n,v in sorted(members.items()):
            if isinstance(v,Path):hashes[n]=digest(v);z.write(v,n)
            else:hashes[n]=sha(v);z.writestr(n,v)
        z.writestr('manifest.json',jb(dict(schema=schema,status=status,signature=signature,file_hashes=hashes)))
    os.replace(tmp,p)

HTML_TEMPLATE='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PresenceIQ — blinded annotation</title>\n<style>body{font:15px system-ui;background:#101820;color:#e8eef5;margin:0}header,aside,footer{padding:12px}header{background:#1c2e40;display:flex;gap:12px;align-items:center;flex-wrap:wrap}button,input{font:inherit;padding:8px;border:1px solid #74889b;border-radius:6px}button{cursor:pointer;background:#24415a;color:white}button:disabled{opacity:.4;cursor:default}input{width:110px}#wrap{display:grid;grid-template-columns:minmax(0,1fr) 240px;gap:10px;padding:10px}canvas{width:100%;height:auto;background:#071018;touch-action:none;display:block}aside{background:#1c2e40;border-radius:8px;max-height:72vh;overflow:auto}.selected{background:#3576a6}#items button{display:block;width:100%;margin:3px 0;text-align:left}#msg{color:#fbbf24}small{color:#b9c9dc}label{display:block;margin:5px 0} @media(max-width:800px){#wrap{grid-template-columns:1fr}aside{max-height:160px}}</style>\n<header><b>PresenceIQ | Blinded annotation</b><span id="pos"></span><span id="progress"></span><button id="prev">Previous</button><button id="next">Next</button><button id="copy">Copy previous reviewed boxes (draft)</button><button id="review">Mark reviewed</button><button id="save">Save JSON</button><label>Resume JSON <input type="file" id="load" accept=".json" style="width:210px"></label></header>\n<div id="wrap"><main><canvas id="c" width="1920" height="1080"></canvas><footer id="msg"></footer></main><aside><label>Anonymous reviewer code <input id="reviewer" value="" placeholder="R01" maxlength="24"></label><label>Track ID <input id="tid" type="number" min="1" max="1000000" value="1"></label><button id="apply">Apply ID</button><button id="del">Delete selected</button><button id="hide">Toggle boxes</button><p><small>Draw a rectangle in empty space, or hold Shift to draw over a box. Click a box to select, drag to move, drag its lower-right handle to resize. Use the same anonymous ID only for the same person within this window. Never assign names. Review all visible people, including partially occluded people; use tight visible-body extent, exclude fully invisible people. No interpolation or copied boxes are approved automatically. Save after each short session.</small></p><div id="items"></div></aside></div>\n<script id="task" type="application/json">__TASK__</script><script>\n\'use strict\';const T=JSON.parse(document.getElementById(\'task\').textContent), $=s=>document.getElementById(s),C=$(\'c\'),ctx=C.getContext(\'2d\');let idx=0,sel=-1,gesture=null,img=new Image(),ready=false,hidden=false,dirty=false;const W=T.width,H=T.height;C.width=W;C.height=H;let F=T.frames.map(r=>({frame:r.frame,source_frame:r.source_frame,jpeg_sha256:r.jpeg_sha256,reviewed:false,boxes:[]}));let here=()=>F[idx],say=t=>$(\'msg\').textContent=t,validID=x=>Number.isInteger(x)&&x>0&&x<=1000000,clamp=(v,l,h)=>Math.max(l,Math.min(h,v));\nfunction validBox(b){return validID(b.track_id)&&[\'x1\',\'y1\',\'x2\',\'y2\'].every(k=>Number.isFinite(b[k]))&&b.x1>=0&&b.y1>=0&&b.x2<=W&&b.y2<=H&&b.x2>b.x1&&b.y2>b.y1}\nfunction validFrame(f){return Array.isArray(f.boxes)&&f.boxes.every(validBox)&&new Set(f.boxes.map(b=>b.track_id)).size===f.boxes.length}\nfunction edit(){here().reviewed=false;dirty=true}function nextID(){let all=F.flatMap(f=>f.boxes.map(b=>b.track_id));return Math.max(0,...all)+1}function refresh(){ $(\'pos\').textContent=T.window+\' · \'+(idx+1)+\'/\'+F.length+\' · source \'+here().source_frame;$(\'progress\').textContent=F.filter(f=>f.reviewed).length+\' / \'+F.length+\' reviewed\';$(\'review\').textContent=here().reviewed?\'Reviewed ✓\':\'Mark reviewed\';$(\'prev\').disabled=idx===0;$(\'next\').disabled=idx===F.length-1;$(\'copy\').disabled=idx===0||!F[idx-1].reviewed;$(\'items\').replaceChildren();here().boxes.forEach((b,i)=>{const el=document.createElement(\'button\');el.textContent=\'ID \'+b.track_id+(i===sel?\' · selected\':\'\');if(i===sel)el.className=\'selected\';el.onclick=()=>{sel=i;$(\'tid\').value=b.track_id;refresh()};$(\'items\').append(el)});draw()}\nfunction draw(){ctx.clearRect(0,0,W,H);if(!ready)return;ctx.drawImage(img,0,0,W,H);if(hidden)return;ctx.lineWidth=2.5;ctx.font=\'17px sans-serif\';here().boxes.forEach((b,i)=>{ctx.strokeStyle=i===sel?\'#fbbf24\':\'#34d399\';ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);ctx.fillStyle=ctx.strokeStyle;ctx.fillRect(b.x1,b.y1-18,Math.max(37,String(b.track_id).length*11+9),18);ctx.fillStyle=\'#111\';ctx.fillText(b.track_id,b.x1+3,b.y1-3);if(i===sel){ctx.fillStyle=\'#fbbf24\';ctx.fillRect(b.x2-9,b.y2-9,18,18)}});if(gesture?.mode===\'draw\'){const {start,end}=gesture;ctx.strokeStyle=\'#fbbf24\';ctx.strokeRect(start.x,start.y,end.x-start.x,end.y-start.y)}}\nfunction show(i){idx=clamp(i,0,F.length-1);sel=-1;gesture=null;ready=false;let im=new Image();img=im;im.onload=()=>{if(im!==img)return;ready=im.naturalWidth===W&&im.naturalHeight===H;say(ready?\'Review every person in the frame.\':\'Image size mismatch\');refresh()};im.onerror=()=>{say(\'Image missing. Extract the whole task ZIP before opening index.html.\');refresh()};im.src=T.frames[idx].file;refresh()}\nfunction point(e){let r=C.getBoundingClientRect();return{x:clamp((e.clientX-r.left)*W/r.width,0,W),y:clamp((e.clientY-r.top)*H/r.height,0,H)}}\nC.onpointerdown=e=>{if(!ready||hidden||e.button!==0)return;let p=point(e),b=here().boxes[sel];if(!e.shiftKey&&b&&Math.abs(p.x-b.x2)<20&&Math.abs(p.y-b.y2)<20){gesture={mode:\'resize\',start:p,orig:{...b},i:sel}}else{let found=-1;if(!e.shiftKey)for(let i=here().boxes.length-1;i>=0;i--){let q=here().boxes[i];if(p.x>=q.x1&&p.x<=q.x2&&p.y>=q.y1&&p.y<=q.y2){found=i;break}}if(found>=0){sel=found;$(\'tid\').value=here().boxes[found].track_id;gesture={mode:\'move\',start:p,orig:{...here().boxes[found]},i:found}}else{sel=-1;gesture={mode:\'draw\',start:p,end:p}}}C.setPointerCapture(e.pointerId);refresh()};\nC.onpointermove=e=>{if(!gesture)return;let p=point(e),g=gesture;if(g.mode===\'draw\')g.end=p;else{let b=here().boxes[g.i],o=g.orig,dx=p.x-g.start.x,dy=p.y-g.start.y;if(g.mode===\'move\'){dx=clamp(dx,-o.x1,W-o.x2);dy=clamp(dy,-o.y1,H-o.y2);Object.assign(b,{x1:o.x1+dx,x2:o.x2+dx,y1:o.y1+dy,y2:o.y2+dy})}else{b.x2=clamp(o.x2+dx,o.x1+1,W);b.y2=clamp(o.y2+dy,o.y1+1,H)}if(dx||dy)edit()}draw()};\nC.onpointerup=e=>{if(!gesture)return;let g=gesture;gesture=null;if(g.mode===\'draw\'){let p=point(e),id=Number($(\'tid\').value),b={track_id:id,x1:Math.min(g.start.x,p.x),y1:Math.min(g.start.y,p.y),x2:Math.max(g.start.x,p.x),y2:Math.max(g.start.y,p.y)};if(!validBox(b)||b.x2-b.x1<1||b.y2-b.y1<1||here().boxes.some(q=>q.track_id===id))say(\'Choose a valid unused ID for this frame, then draw again.\');else{here().boxes.push(b);sel=here().boxes.length-1;edit();$(\'tid\').value=nextID()}}refresh()};C.onpointercancel=()=>{gesture=null;refresh()};\n$(\'prev\').onclick=()=>show(idx-1);$(\'next\').onclick=()=>show(idx+1);$(\'apply\').onclick=()=>{if(sel<0)return;let id=Number($(\'tid\').value);if(!validID(id)||here().boxes.some((q,i)=>i!==sel&&q.track_id===id)){say(\'ID already present or invalid\');return}here().boxes[sel].track_id=id;edit();refresh()};$(\'del\').onclick=()=>{if(sel>=0){here().boxes.splice(sel,1);sel=-1;edit();refresh()}};$(\'copy\').onclick=()=>{if(idx===0||!F[idx-1].reviewed)return;if(here().boxes.length&&!confirm(\'Replace current annotations with previous-frame draft?\'))return;here().boxes=structuredClone(F[idx-1].boxes);sel=-1;edit();say(\'Copied draft only. Adjust and review every box before approval.\');refresh()};$(\'hide\').onclick=()=>{hidden=!hidden;draw()};$(\'review\').onclick=()=>{if(!ready||hidden||!validFrame(here())){say(\'Load image, show boxes and resolve invalid IDs first.\');return}if(!confirm(\'I inspected the whole frame, corrected missing/extra boxes, geometry and anonymous IDs. Mark reviewed?\'))return;here().reviewed=true;dirty=true;refresh()};\nfunction reviewCode(){return $(\'reviewer\').value.trim()}$(\'save\').onclick=()=>{let reviewer=reviewCode();if(!/^[A-Za-z0-9_-]{1,24}$/.test(reviewer)){say(\'Enter an anonymous reviewer code (e.g. R01).\');return}let data={schema:\'presenceiq-136b-review-v1\',task_id:T.task_id,window:T.window,reviewer,annotation_origin:\'human_blind_no_predictions\',frames:F};let url=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:\'application/json\'})),a=document.createElement(\'a\');a.href=url;a.download=T.window+\'_\'+reviewer+\'.json\';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);dirty=false;say(\'JSON exported. Keep it private. Incomplete reviews can be resumed.\')};$(\'load\').onchange=async e=>{try{let d=JSON.parse(await e.target.files[0].text());if(d.schema!==\'presenceiq-136b-review-v1\'||d.task_id!==T.task_id||d.window!==T.window||d.annotation_origin!==\'human_blind_no_predictions\'||!Array.isArray(d.frames)||d.frames.length!==F.length||!d.frames.every((f,i)=>f.frame===F[i].frame&&f.source_frame===F[i].source_frame&&f.jpeg_sha256===F[i].jpeg_sha256&&typeof f.reviewed===\'boolean\'&&validFrame(f)))throw Error(\'Wrong task or invalid annotation\');F=d.frames;$(\'reviewer\').value=d.reviewer;dirty=false;show(Math.max(0,F.findIndex(f=>!f.reviewed)))}catch(err){say(err.message)}e.target.value=\'\'};window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=\'\'}};show(0);\n</script></html>\n'

def load_inputs(p):
    m=verify_zip(p,A_SHA);require(m['status']=='COMPLETE','V13.6A incomplete')
    with zipfile.ZipFile(p) as z:
        d=json.loads(z.read('design.json'));require(sha(jb(d))==DESIGN_SHA and d['windows']==WINDOW_PLAN and len(d['plan'])==560,'Frozen design mismatch')
        require(json.loads(z.read('completion.json'))['completed_jobs']==560,'Missing jobs')
        raw=z.read('raw/paired_raw_archive.zip');require(sha(raw)==RAW_SHA,'Raw archive mismatch');rr={}
        with zipfile.ZipFile(io.BytesIO(raw)) as r:
            h=json.loads(r.read('manifest.json'))['file_hashes'];require(set(r.namelist())==set(h)|{'manifest.json'} and all(sha(r.read(n))==v for n,v in h.items()),'Raw hash failure')
            for w in WINDOW_PLAN:
                q=json.loads(r.read('raw/'+w['window']+'.json'));o=q['payload'];require(sha(jb(o))==q['sha256'] and o['window']==w and len(o['records'])==100,'Raw shard mismatch');require(all(a['frame']==i and a['source_frame']==w['start']+(i-1)*w['stride'] for i,a in enumerate(o['records'],1)),'Frame map mismatch');rr[w['window']]=o
    print('[PASS] Frozen archive',len(m['file_hashes']),'hashes; raw',len(h),'hashes; 800 frames',flush=True);return d,rr

def task_meta(o):
    w=o['window'];t=dict(schema='presenceiq-136b-task-v1',window=w['window'],group=w['group'],width=w['width'],height=w['height'],source_video_sha256=o['video_sha256'],raw_sha256=RAW_SHA,guideline=GUIDELINE,frames=[dict(frame=r['frame'],source_frame=r['source_frame'],jpeg_sha256=r['jpeg_sha256'],decoded_bgr_sha256=r['decoded_bgr_sha256'],file=f"frames/{r['frame']:03d}.jpg") for r in o['records']]);t['task_id']=sha(jb(t));return t

def task_valid(p,t):
    m=verify_zip(p);require(m['signature']==dict(task_id=t['task_id'],raw_sha256=RAW_SHA) and m['status']=='COMPLETE','Task signature mismatch')
    with zipfile.ZipFile(p) as z:
        require(json.loads(z.read('task.json'))==t,'Task metadata mismatch');require(all(sha(z.read(r['file']))==r['jpeg_sha256'] for r in t['frames']),'Task image hash mismatch')
        require(set(z.namelist())=={'manifest.json','task.json','index.html','README.txt'}|{r['file'] for r in t['frames']},'Unexpected task members')
    return True

def selected_windows():
    allw=[w['window'] for w in WINDOW_PLAN];v=CFG['windows'];require(v=='ALL' or (isinstance(v,list) and len(v)==len(set(v)) and set(v)<=set(allw) and v),'Invalid windows setting');return allw if v=='ALL' else [w for w in allw if w in v]

def prepare(root,rr):
    import cv2
    out=root/'private_tasks';out.mkdir(parents=True,exist_ok=True);wanted=selected_windows();todo=[]
    for w in wanted:
        t=task_meta(rr[w]);p=out/(w+'_BLIND_TASK.zip')
        if p.exists():task_valid(p,t);print('[SKIP VERIFIED]',p.name,flush=True)
        else:todo.append(w)
    if todo:
        a=Path(CFG['dataset']);require(a.is_file() and a.stat().st_size==DATASET_SIZE,'Dataset archive not found or changed')
        with zipfile.ZipFile(a) as z:
            require(fingerprint(z)==DATASET_CENTRAL_SHA,'Dataset central-directory fingerprint changed')
            for group in sorted({rr[w]['window']['group'] for w in todo}):
                wins=[w for w in todo if rr[w]['window']['group']==group];p0=rr[wins[0]];member=z.getinfo(p0['window']['member'])
                require(shutil.disk_usage('/content').free>member.file_size+800*2**20,'Insufficient local disk')
                with tempfile.TemporaryDirectory(dir='/content') as tmp:
                    td=Path(tmp);vp=td/'source.avi';print('[EXTRACT]',group,flush=True)
                    with z.open(member) as src,open(vp,'wb') as dst:shutil.copyfileobj(src,dst,8<<20)
                    vh=digest(vp);require(all(rr[w]['video_sha256']==vh for w in wins),'Video hash mismatch');targets={r['source_frame']:(w,r) for w in wins for r in task_meta(rr[w])['frames']};require(len(targets)==100*len(wins),'Overlapping targets');cap=cv2.VideoCapture(str(vp));require(cap.isOpened(),'Cannot decode source video');counts={w:0 for w in wins}
                    try:
                        for n in range(max(targets)+1):
                            require(cap.grab(),f'Decode failure {group}/{n}')
                            if n not in targets:continue
                            w,r=targets[n];ok,fr=cap.retrieve();require(ok and fr.shape==(1080,1920,3),'Frame shape mismatch');require(sha(fr.tobytes())==r['decoded_bgr_sha256'],'Decoded pixel mismatch; do not substitute approximate frames')
                            ok,j=cv2.imencode('.jpg',fr,[cv2.IMWRITE_JPEG_QUALITY,95]);require(ok and sha(j.tobytes())==r['jpeg_sha256'],'JPEG differs from GPU collection; stop and use matching OpenCV environment')
                            f=td/w/r['file'];f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(j.tobytes());counts[w]+=1
                            if counts[w]%20==0:print('[FRAMES]',w,counts[w],'/100',flush=True)
                    finally:cap.release()
                    for w in wins:
                        t=task_meta(rr[w]);require(counts[w]==100,'Incomplete task');p=out/(w+'_BLIND_TASK.zip');members={r['file']:td/w/r['file'] for r in t['frames']};members.update({'task.json':jb(t),'index.html':HTML_TEMPLATE.replace('__TASK__',jb(t).decode()).encode(),'README.txt':(GUIDELINE+'\nExtract all files into a private folder. Open index.html in Chrome or Edge. Save JSON regularly. Do not share classroom frames publicly.').encode()});local=td/p.name;zip_payload(local,members,VERSION+'-task','COMPLETE',dict(task_id=t['task_id'],raw_sha256=RAW_SHA));task_valid(local,t);p.parent.mkdir(exist_ok=True,parents=True);stage=p.with_suffix('.zip.tmp');shutil.copyfile(local,stage);os.replace(stage,p);print('[TASK READY]',p,flush=True)
    print('[PREPARE COMPLETE]',len(wanted),'tasks in',out,flush=True)
    if CFG['auto_download'] and len(wanted)==1:
        from google.colab import files
        files.download(str(out/(wanted[0]+'_BLIND_TASK.zip')))
    print('Download one task from Drive, extract, open index.html, annotate and save JSON. Return the review files (not image ZIPs) to the private reviews folder. No metric results yet.',flush=True)

def validate_review(o,t,complete=True):
    require(o['schema']=='presenceiq-136b-review-v1' and o['task_id']==t['task_id'] and o['window']==t['window'] and o['annotation_origin']=='human_blind_no_predictions','Wrong review provenance')
    require(isinstance(o['reviewer'],str) and re.fullmatch('[A-Za-z0-9_-]{1,24}',o['reviewer']) is not None,'Use anonymous reviewer code');F=o['frames'];require(len(F)==100,'Expected all 100 frames')
    for f,r in zip(F,t['frames']):
        require(all(f[k]==r[k] for k in ['frame','source_frame','jpeg_sha256']) and type(f['reviewed']) is bool,'Review frame mismatch');require(f['reviewed'] or not complete,'Unreviewed frame '+str(f['frame']))
        require(isinstance(f['boxes'],list),'Invalid boxes');ids=[]
        for b in f['boxes']:
            require(set(b)=={'track_id','x1','y1','x2','y2'},'Unexpected box fields');i=b['track_id'];require(type(i) is int and 1<=i<=1000000,'Invalid ID');ids.append(i)
            require(all(type(b[k]) in (int,float) and math.isfinite(b[k]) for k in XY),'Nonfinite coordinates');require(0<=b['x1']<b['x2']<=t['width'] and 0<=b['y1']<b['y2']<=t['height'],'Invalid GT geometry')
        require(len(set(ids))==len(ids),'Duplicate within-frame GT IDs')
    require(not complete or any(f['boxes'] for f in F),'All-empty classroom window requires manual investigation')
    return F

def load_reviews(root,rr):
    reviewdir=root/'private_reviews';reviewdir.mkdir(parents=True,exist_ok=True)
    if CFG['import_reviews']:
        from google.colab import files
        print('Upload completed review JSON(s), or press Cancel if already in',reviewdir,flush=True)
        for n,buf in files.upload().items():
            if not n.lower().endswith('.json'):print('[SKIP non-JSON]',n);continue
            o=json.loads(buf);w=o['window'];require(w in rr,'Unexpected review window');validate_review(o,task_meta(rr[w]),complete=False);dest=reviewdir/(w+'_'+o['reviewer']+'.json');require(not dest.exists() or digest(dest)==sha(buf),'Review already exists with different content; manually move old copy out of reviews before importing a new revision');atomic(dest,buf)
    wanted=selected_windows();accepted={};hashes={}
    for w in wanted:
        found=sorted(reviewdir.glob(w+'_*.json'))
        if not found:print('[MISSING REVIEW]',w,flush=True);continue
        require(len(found)==1,'Multiple reviewer files: adjudicate separately and retain exactly one final accepted JSON for '+w)
        p=found[0];o=read(p);f=validate_review(o,task_meta(rr[w]),complete=False);n=sum(x['reviewed'] for x in f)
        if n<100:print('[INCOMPLETE REVIEW]',w,n,'/100',flush=True);continue
        f=validate_review(o,task_meta(rr[w]));accepted[w]=f;hashes[w]=digest(p);print('[STRUCTURAL REVIEW PASS]',w,'100/100',sum(len(x['boxes']) for x in f),'boxes; reviewer attestation, not proof of independent QA',flush=True)
    if CFG['require_all_windows']:require(set(accepted)==set(wanted)==set(rr),'Full scoring requires all eight reviewed windows. Set require_all_windows=False only for an explicitly partial pilot.')
    require(accepted,'No fully reviewed windows. Do PREPARE and human annotation first.');return accepted,hashes

def tracks_from_receipt(z,j,run):
    path=f"jobs/{j['window']}/{j['baseline']}/{j['method']}_{j['budget']:03d}_{j['seed']}.zip"
    with zipfile.ZipFile(io.BytesIO(z.read(path))) as q:
        m=json.loads(q.read('manifest.json'));h=m['file_hashes'];require(set(q.namelist())==set(h)|{'manifest.json'} and all(sha(q.read(n))==v for n,v in h.items()),'Nested hash failure');require(m['signature']==dict(job=j,run=run) and m['status']=='COMPLETE','Receipt provenance mismatch');d=pd.read_csv(io.BytesIO(q.read('tracks.csv')),float_precision='round_trip')
    require(list(d.columns)==['frame']+TRACK and d.frame.between(1,100).all() and not d.duplicated(['frame','track_id']).any(),'Invalid track data');require(np.isfinite(d.to_numpy()).all() and (d.track_id>0).all() and (d.track_id==d.track_id.astype(int)).all() and (d.frame==d.frame.astype(int)).all() and (d.class_id==0).all() and (d.x2>d.x1).all() and (d.y2>d.y1).all(),'Invalid prediction coordinates or IDs');return [d.loc[d.frame==i,TRACK].to_dict('records') for i in range(1,101)],h['tracks.csv']

def metric_data(gt,pred):
    def ids(frames):
        u=sorted({int(b['track_id']) for f in frames for b in f});m={v:i for i,v in enumerate(u)};return [np.array([m[int(b['track_id'])] for b in f],dtype=np.int64) for f in frames],len(u)
    gi,ng=ids(gt);pi,npred=ids(pred);sim=[iou(g,p) for g,p in zip(gt,pred)]
    return dict(num_timesteps=len(gt),num_gt_ids=ng,num_tracker_ids=npred,num_gt_dets=sum(map(len,gt)),num_tracker_dets=sum(map(len,pred)),gt_ids=gi,tracker_ids=pi,similarity_scores=sim)

def score_gt(gt,pred,metrics):
    d=metric_data(gt,pred);h,c,ident=[m.eval_sequence(d) for m in metrics];diff=np.array([len(p)-len(g) for g,p in zip(gt,pred)],float)
    row=dict(HOTA=float(np.mean(h['HOTA'])),DetA=float(np.mean(h['DetA'])),AssA=float(np.mean(h['AssA'])),IDF1=float(ident['IDF1']),MOTA=float(c['MOTA']),IDSW=int(c['IDSW']),FP=int(c['CLR_FP']),FN=int(c['CLR_FN']),TP=int(c['CLR_TP']),count_MAE=float(np.mean(abs(diff))),count_RMSE=float(np.sqrt(np.mean(diff**2))),count_bias=float(np.mean(diff)),GT_observations=d['num_gt_dets'],pred_observations=d['num_tracker_dets']);require(all(math.isfinite(v) for v in row.values()),'Nonfinite metric');return row

def evaluate(root,rr,design,prev):
    reviews,review_hashes=load_reviews(root,rr)
    require(CFG['budgets'] and set(CFG['budgets'])<= {10,20,30},'Invalid verification budgets')
    if version('trackeval')!=CFG['trackeval']:
        require('trackeval' not in sys.modules,'Restart runtime before installing pinned TrackEval');subprocess.check_call([sys.executable,'-m','pip','install','-q','trackeval=='+CFG['trackeval']])
    import trackeval
    require(version('trackeval')==CFG['trackeval'],'TrackEval version mismatch');metrics=[trackeval.metrics.HOTA({'PRINT_CONFIG':False}),trackeval.metrics.CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}),trackeval.metrics.Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})]
    # Smoke gate: perfect and mismatched anonymous trajectories.
    g=[[dict(track_id=8,x1=0,y1=0,x2=10,y2=10)] for _ in range(4)];p=[[dict(q,track_id=42) for q in f] for f in g];a=score_gt(g,p,metrics);require(all(abs(a[k]-1)<1e-9 for k in ['HOTA','DetA','AssA','MOTA','IDF1']) and a['count_MAE']==0,'Perfect synthetic TrackEval gate failed');p[2:]=[[dict(q,track_id=43) for q in f] for f in p[2:]];b=score_gt(g,p,metrics);require(b['IDF1']<1 and b['AssA']<1 and b['count_MAE']==0,'Identity switch smoke gate failed');print('[METRIC GATES PASS]',flush=True)
    jobs=[j for j in design['plan'] if j['window'] in reviews and (j['budget'] in CFG['budgets'] or j['method'] in ('FP16','FP32'))];sig=dict(version=VERSION,archive_sha256=A_SHA,raw_sha256=RAW_SHA,review_hashes=review_hashes,budgets=sorted(CFG['budgets']),plan=jobs,environment={k:version(k) for k in ['trackeval','numpy','scipy','pandas']},scope='full_8_windows' if len(reviews)==8 else 'partial_descriptive',annotation_status='human reviewer attestation; independent adjudication not established')
    work=root/'evaluation'/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);dump(work/'protocol.json',sig);new=0;rows=[]
    with zipfile.ZipFile(prev) as z:
        run=json.loads(z.read('manifest.json'))['signature'];require(run==json.loads(z.read('protocol.json')),'Run signature mismatch')
        for j in jobs:
            name=f"{j['window']}__{j['baseline']}__{j['method']}_{j['budget']:03d}_{j['seed']}.json";p=work/'jobs'/name;pred,ph=tracks_from_receipt(z,j,run);key=sha(jb(dict(job=j,protocol=sig,tracks_sha256=ph)))
            if p.exists():
                a=read(p);require(a['key']==key and sha(jb(a['payload']))==a['sha256'],'Invalid cached metric record');r=a['payload']
            else:
                if CFG['max_new_jobs'] is not None and new>=CFG['max_new_jobs']:break
                gt=[f['boxes'] for f in reviews[j['window']]];r=dict(**j,role=rr[j['window']]['window']['role'],group=rr[j['window']]['window']['group'],**score_gt(gt,pred,metrics));dump(p,dict(key=key,payload=r,sha256=sha(jb(r))));new+=1
            rows.append(r);print('[SCORE]',len(rows),'/',len(jobs),j['window'],j['baseline'],j['method'],j['budget'],'HOTA',round(r['HOTA'],4),'IDF1',round(r['IDF1'],4),'MAE',round(r['count_MAE'],4),flush=True)
    csv(work/'window_seed_metrics.csv',rows);status='COMPLETE' if len(rows)==len(jobs) else 'PARTIAL';dump(work/'completion.json',dict(status=status,scored_jobs=len(rows),planned_jobs=len(jobs),reviewed_windows=len(reviews),all_eight=len(reviews)==8,ground_truth_used=True,independent_adjudication_verified=False))
    if status=='COMPLETE':
        df=pd.DataFrame(rows);ms=['HOTA','DetA','AssA','IDF1','MOTA','IDSW','FP','FN','TP','count_MAE','count_RMSE','count_bias'];w=df.groupby(['role','group','window','baseline','method','budget'],as_index=False)[ms].mean();v=w.groupby(['role','group','baseline','method','budget'],as_index=False)[ms].mean();s=v.groupby(['role','baseline','method','budget'],as_index=False)[ms].mean();w.to_csv(work/'window_means.csv',index=False);v.to_csv(work/'video_means.csv',index=False);s.to_csv(work/'stratum_means.csv',index=False);print(s.to_string(index=False))
    # Only metrics and protocol, not images, GT boxes or private trajectories.
    out=root/('PresenceIQ_V13_6B2_'+('COMPLETE' if status=='COMPLETE' and len(reviews)==8 else 'PILOT_COMPLETE' if status=='COMPLETE' else 'PARTIAL')+'.zip');members={str(f.relative_to(work)):f for f in work.rglob('*') if f.is_file() and not f.name.endswith('.tmp')};zip_payload(out,members,VERSION,status,sig);verify_zip(out);print('[OUTPUT]',out,flush=True)
    if CFG['auto_download']:
        from google.colab import files
        files.download(str(out))

def main():
    require(CFG['stage'] in ('PREPARE','EVALUATE'),'Choose PREPARE or EVALUATE');require(CFG['max_new_jobs'] is None or type(CFG['max_new_jobs']) is int and CFG['max_new_jobs']>0,'Invalid max_new_jobs')
    if CFG['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    root=Path(CFG['drive_dir']);root.mkdir(parents=True,exist_ok=True);prev=Path(CFG['previous']);require(prev.is_file(),'Locate your saved V13.6A_COMPLETE.zip in Drive and edit CFG previous');design,rr=load_inputs(prev)
    print('PRESENCEIQ V13.6B2 |',CFG['stage'],'| CPU | NO NEW INFERENCE',flush=True)
    if CFG['stage']=='PREPARE':prepare(root,rr)
    else:evaluate(root,rr,design,prev)

if __name__=='__main__':main()
