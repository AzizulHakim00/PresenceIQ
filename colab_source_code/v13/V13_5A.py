# PresenceIQ V13.3D1 — single-cell Colab; annotation pilot; no training.
from pathlib import Path, PurePosixPath
import csv, json, hashlib, zipfile, shutil, os, sys, io, math, subprocess, tempfile, re, datetime, importlib.metadata as md
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

# EDIT ONLY THIS BLOCK. CPU is sufficient. Drive is read-only by default.
CFG = dict(action='prepare',  # prepare | validate_review
    root='/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS',
    archive='downloads/part1/part1.zip',
    model='training_runs/v9_yolo11n_personface/yolo11n_personface_50ep_seed42/weights/best.pt',
    prior_zip='/content/PresenceIQ_V13_3B_AUDITED_COMPLETE.zip',
    resume_package='', resume_checkpoint='', review_json='', checkpoint_every=25,
    window='001_W02', work='/content/presenceiq_v13_5a',
    output_dir='/content', mount_drive=True, auto_download=True,
    suggestions=True, device='cpu', ultralytics_version='8.4.212',
    confidence=0.25, imgsz=640, nms_iou=0.70, max_det=300,
    link_iou=0.30, jpeg_quality=95, allow_secondary=False, stage='development', frozen_policy_sha256='', allow_model_assisted_evaluation=False)
PRIOR_SHA='9d5335b7882e0e4f8d9a5470a53515dbc0f2a5d334d41cbe3ffde279935d9f9c'
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
SCHEMA='presenceiq-d1-package-v1'
# HTML template is embedded below to keep the notebook genuinely single-cell.
HTML_TEMPLATE = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PresenceIQ Annotation Studio</title>\n<style>\n*{box-sizing:border-box}body{margin:0;background:#101a27;color:#e6eef7;font:15px system-ui,sans-serif}header{display:flex;justify-content:space-between;align-items:center;padding:16px 24px;background:#17283b;border-bottom:1px solid #34465b}h1{font-size:21px;margin:0}small,.muted{color:#aabbd0}main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px;padding:16px;max-width:1700px;margin:auto}section,aside{background:#172536;border:1px solid #34465b;border-radius:12px;padding:14px}canvas{width:100%;height:auto;display:block;background:#080e17;touch-action:none;cursor:crosshair}button,input,select{font:inherit;color:inherit;background:#24394f;border:1px solid #50677f;border-radius:6px;padding:8px}button{cursor:pointer}button:hover{background:#385573}button:disabled{opacity:.45;cursor:not-allowed}button.primary{background:#167b67}button.danger{background:#863e45}button.active{outline:2px solid #fbbf24}input[type=number]{width:85px}input[type=text]{width:100%}input[type=range]{width:100%;padding:0}input[type=checkbox]{accent-color:#38bfa1}label{display:block;margin:8px 0}.toolbar{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0}.list{max-height:250px;overflow:auto}.item{display:flex;justify-content:space-between;width:100%;margin:3px 0;text-align:left}.item.sel{border-color:#fbbf24;background:#4b4333}.status{color:#fbbf24}.ok{color:#67e8b0}.alert{padding:10px;background:#3e3540;border-radius:8px;margin:8px 0}progress{width:100%;accent-color:#36c2a0}hr{border:0;border-top:1px solid #34465b;margin:14px 0}p{line-height:1.45;margin:8px 0}#msg{min-height:24px}details{margin-top:10px} @media(max-width:950px){main{grid-template-columns:1fr}aside{order:2}}\n</style><header><div><h1>PresenceIQ · Annotation Studio</h1><small>V13.5A R2 / Candidate annotation / Local only</small></div><div id="windowName"></div></header>\n<main><section><div class="toolbar"><button id="prev">← Previous</button><button id="next">Next →</button><button id="play">Play</button><button id="draw">Draw box</button><button id="hide">Hide boxes</button><button id="reset">Restore suggestions</button></div><div class="toolbar"><button id="nextPending">Next pending</button><button id="nextWarning">Next warning</button><label>Zoom <select id="zoom"><option value="1">Fit</option><option value="1.5">150%</option><option value="2">200%</option><option value="3">300%</option></select></label></div><div id="viewport" style="overflow:auto;max-height:72vh"><canvas id="canvas" width="1920" height="1080"></canvas></div><details open><summary>Adjacent frames (read-only)</summary><div style="display:grid;grid-template-columns:1fr 1fr;gap:10px"><div><small id="prevLabel"></small><canvas id="prevView"></canvas></div><div><small id="nextLabel"></small><canvas id="nextView"></canvas></div></div></details><div id="warnings" class="alert"></div><input id="seek" type="range" min="0" value="0"><div id="frameInfo"></div><p class="muted">Click to select a box. Drag it to move; drag its lower-right handle to resize. Draw mode: drag to create a new box. Arrow keys navigate; Delete removes the selected box. Review all people, not just the suggested boxes.</p><div id="msg" role="status"></div><hr><div class="toolbar"><button id="carry">Transfer safe IDs + visibility from previous reviewed frame</button><button id="copyPrev">Copy previous reviewed boxes (manual draft)</button><button id="clear" class="danger">Clear current boxes</button><button id="undo">Undo frame edit</button></div><p class="muted">Copying boxes is only a starting point. Check location and identity in every frame. Never reuse an ID for a different person in this window.</p></section>\n<aside><h3 style="margin:0">Review queue</h3><progress id="progress" value="0" max="100"></progress><p id="progressText"></p><label>Reviewer code (pseudonym, no real name)<input id="reviewer" type="text" maxlength="32" placeholder="e.g. R01"></label><div class="alert">Suggestions are not ground truth. Verify missed people, false boxes, geometry, and persistent anonymous IDs. Do not identify students by name.</div><h3>Current boxes <span id="count"></span></h3><div id="list" class="list"></div><div class="toolbar"><label>Track ID <input id="trackId" type="number" min="1" max="999999"></label><button id="setId">Set ID</button><button id="del" class="danger">Delete</button></div><label>Selected box visibility <select id="vis"><option value="">Unknown</option><option value="1">Fully visible</option><option value="0.75">Mostly visible</option><option value="0.5">Partially visible</option><option value="0.25">Heavily occluded</option></select></label><hr><label><input type="checkbox" id="chk1"> All visible people checked; missed/false boxes corrected.</label><label><input type="checkbox" id="chk2"> Geometry and window-local IDs checked against adjacent frames.</label><label><input type="checkbox" id="chk3"> Occlusion and uncertain identities explicitly considered; no unresolved cases.</label><button id="verify" class="primary">Mark frame reviewed</button><button id="unverify">Reopen frame</button><button id="uncertain">Flag unresolved</button><p id="reviewStatus" class="status"></p><hr><div class="toolbar"><button id="save">Export review JSON</button><button id="load">Merge review JSON safely</button><button id="replaceImport">Replace entire review (backup first)</button><input hidden type="file" id="importFile" accept=".json"></div><button id="mot" class="primary">Export MOT candidate GT</button><p class="muted">MOT export requires all frames reviewed. JSON is the resumable record; download regularly. Keep raw frames and labels private. Browser autosave is best effort only.</p><details><summary>Annotation rules</summary><p>Box the visible person extent consistently with the source person annotations; do not invent a box for a fully invisible person. Keep the same anonymous ID if the person can confidently be linked after occlusion. If uncertain, flag the frame and resolve it later. Review the full sequence, including people without suggestions. No face recognition, names or attendance decisions. A second reviewer is needed before publication-grade claims.</p></details></aside></main>\n<script id="data" type="application/json">__DATA__</script>\n<script>\n\'use strict\';\nconst D=JSON.parse(document.getElementById(\'data\').textContent), $=id=>document.getElementById(id), clone=x=>JSON.parse(JSON.stringify(x));\nconst cv=$(\'canvas\'),ctx=cv.getContext(\'2d\'), N=D.frames.length, W=D.width,H=D.height;cv.width=W;cv.height=H;\nconst storageKey=\'presenceiq-r2:\'+D.package_id;\nlet S={schema:\'presenceiq-d1-review-v1\',package_id:D.package_id,window:D.window,reviewer:\'\',frames:D.frames.map(f=>({index:f.index,source_frame:f.source_frame,boxes:clone(f.suggestions),status:\'unreviewed\',review:null,revision:0})),next_id:Math.max(0,...D.frames.flatMap(f=>f.suggestions.map(b=>b.id)))+1};\nlet idx=0,sel=-1,mode=\'select\',hidden=false,drag=null,undo=null,playing=null,image=null,imageReady=false,loadToken=0;\nconst say=t=>$(\'msg\').textContent=t; const f=()=>S.frames[idx];\nfunction validBox(b){return Number.isInteger(b.id)&&b.id>0&&b.id<=999999&&[b.x1,b.y1,b.x2,b.y2].every(Number.isFinite)&&b.x1>=0&&b.y1>=0&&b.x2<=W&&b.y2<=H&&b.x2>b.x1&&b.y2>b.y1&&(b.visibility===null||[.25,.5,.75,1].includes(b.visibility));}\nfunction validate(s){if(!s||s.schema!==S.schema||s.package_id!==D.package_id||s.window!==D.window||!Array.isArray(s.frames)||s.frames.length!==N||typeof s.reviewer!==\'string\'||(s.reviewer&&!/^[A-Za-z0-9_-]{1,32}$/.test(s.reviewer)))throw Error(\'Wrong package or reviewer code\');s.frames.forEach((r,i)=>{if(r.index!==i+1||r.source_frame!==D.frames[i].source_frame||!Array.isArray(r.boxes)||!r.boxes.every(validBox)||new Set(r.boxes.map(b=>b.id)).size!==r.boxes.length||![\'unreviewed\',\'reviewed\',\'unresolved\'].includes(r.status)||!Number.isInteger(r.revision)||r.revision<0)throw Error(\'Invalid frame \'+(i+1));if(r.status===\'reviewed\'&&(!r.review||!r.review.checks||r.review.checks.length!==3||!r.review.checks.every(v=>v===true)||r.review.revision!==r.revision||!/^[A-Za-z0-9_-]{1,32}$/.test(r.review.reviewer||\'\')||!Number.isFinite(Date.parse(r.review.at))))throw Error(\'Invalid review \'+(i+1));});s.next_id=Math.max(1,...s.frames.flatMap(r=>r.boxes.map(b=>b.id+1)),Number.isInteger(s.next_id)?s.next_id:1);return s;}\n\nfunction boxIoU(a,b){const w=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1)),h=Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1)),i=w*h;return i/Math.max(1e-9,(a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-i);}\nfunction transfer(prev,cur){ // Only untouched drafts; geometry, membership remain unchanged.\n const out=clone(cur), pairs=[];\n cur.forEach((b,j)=>{const ranked=prev.map((a,i)=>({i,v:boxIoU(a,b)})).sort((a,b)=>b.v-a.v);if(!ranked.length||ranked[0].v<.75||ranked[0].v-(ranked[1]?.v||0)<.15)return;const i=ranked[0].i;const back=cur.map((c,k)=>({k,v:boxIoU(prev[i],c)})).sort((a,b)=>b.v-a.v);if(back[0].k===j&&back[0].v-(back[1]?.v||0)>=.15)pairs.push({i,j});});\n for(const {i,j} of pairs){out[j].id=prev[i].id;out[j].visibility=prev[i].visibility;}\n if(new Set(out.map(b=>b.id)).size!==out.length)throw Error(\'ID collision: no transfer applied. Resolve IDs manually.\');\n return {boxes:out,matches:pairs.length};\n}\nfunction semanticBoxes(r){return JSON.stringify([...r.boxes].sort((a,b)=>a.id-b.id).map(b=>[b.id,b.x1,b.y1,b.x2,b.y2,b.visibility]));}\nfunction mergeReviews(a,b){const out=clone(a),conflicts=[];out.merge_conflicts=clone(a.merge_conflicts||[]).concat(clone(b.merge_conflicts||[]));\n for(let i=0;i<a.frames.length;i++){const x=a.frames[i],y=b.frames[i];const same=semanticBoxes(x)===semanticBoxes(y);if(JSON.stringify(x)===JSON.stringify(y))continue;\n if(x.status===\'reviewed\'&&y.status===\'reviewed\'&&same)continue;\n if(x.status===\'reviewed\'&&y.status===\'unreviewed\'&&y.revision===0)continue;\n if(y.status===\'reviewed\'&&x.status===\'unreviewed\'&&x.revision===0){out.frames[i]=clone(y);continue;}\n if(x.status===\'unreviewed\'&&x.revision===0&&y.revision>0){out.frames[i]=clone(y);continue;}\n if(y.status===\'unreviewed\'&&y.revision===0)continue;\n if(same&&x.status===\'reviewed\'&&y.status===\'unreviewed\')continue;\n if(same&&y.status===\'reviewed\'&&x.status===\'unreviewed\'){out.frames[i]=clone(y);continue;}\n if(same&&x.status===y.status)continue;\n // Both records contain meaningful edits or an unresolved decision: no silent winner.\n conflicts.push(i+1);out.merge_conflicts.push({frame:i+1,local:clone(x),incoming:clone(y)});out.frames[i]=clone(x);out.frames[i].status=\'unresolved\';out.frames[i].review=null;out.frames[i].revision=Math.max(x.revision,y.revision)+1;\n }\n out.next_id=Math.max(a.next_id,b.next_id);out.reviewer=a.reviewer||b.reviewer;return {state:out,conflicts};\n}\nfunction warningsFor(i){const r=S.frames[i],b=r.boxes,w=[];let pairs=[];for(let j=0;j<b.length;j++)for(let k=j+1;k<b.length;k++)if(boxIoU(b[j],b[k])>=.5)pairs.push(`${b[j].id}/${b[k].id}`);if(pairs.length)w.push(\'Overlap ≥ .50: \'+pairs.join(\', \'));const unknown=b.filter(x=>x.visibility===null).length;if(unknown)w.push(`${unknown} Unknown visibility (allowed if genuinely uncertain)`);if(i>0){const p=S.frames[i-1].boxes;if(p.length!==b.length)w.push(`Count change ${p.length} → ${b.length}`);const prev=new Map(p.map(x=>[x.id,x]));const jumps=b.filter(x=>prev.has(x.id)&&boxIoU(x,prev.get(x.id))<.5);if(jumps.length)w.push(\'ID geometry change: \'+jumps.map(x=>x.id).join(\', \'));}return w;}\nlet sideToken=0;function sideViews(){const token=++sideToken;for(const [offset,canvas,label] of [[-1,\'prevView\',\'prevLabel\'],[1,\'nextView\',\'nextLabel\']]){const i=idx+offset,c=$(canvas),cx=c.getContext(\'2d\');c.width=W;c.height=H;cx.clearRect(0,0,W,H);$(label).textContent=i<0||i>=N?\'No adjacent frame\':`Frame ${i+1} · ${S.frames[i].status}`;if(i<0||i>=N)continue;const im=new Image();im.onload=()=>{if(token!==sideToken)return;cx.drawImage(im,0,0,W,H);if(!hidden)for(const b of S.frames[i].boxes){cx.strokeStyle=b.id===f().boxes[sel]?.id?\'#fbbf24\':\'#36b9f2\';cx.lineWidth=5;cx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);cx.fillStyle=cx.strokeStyle;cx.font=\'bold 25px sans-serif\';cx.fillText(String(b.id),b.x1,Math.max(25,b.y1));}};im.src=D.frames[i].file;}}\nfunction refreshR2(){const w=warningsFor(idx);$(\'warnings\').textContent=w.length?w.join(\' · \'):\'No automatic warnings. Human review still required.\';$(\'carry\').disabled=idx===0||S.frames[idx-1].status!==\'reviewed\'||f().status!==\'unreviewed\'||f().revision!==0;sideViews();}\n\nfunction persist(){try{localStorage.setItem(storageKey,JSON.stringify(S));}catch(e){say(\'Autosave unavailable. Export review JSON now.\');}}\ntry{let saved=localStorage.getItem(storageKey);if(saved)S=validate(JSON.parse(saved));}catch(e){say(\'Local autosave could not be restored; import a review JSON.\');}\n$(\'reviewer\').value=S.reviewer;$(\'windowName\').textContent=D.window+\' · \'+N+\' frames\';$(\'seek\').max=N-1;\nfunction invalidate(){f().status=\'unreviewed\';f().review=null;f().revision++;[\'chk1\',\'chk2\',\'chk3\'].forEach(k=>$(k).checked=false);}\nfunction snapshot(){undo={idx,frame:clone(f())};}\nfunction edit(fn){snapshot();fn();invalidate();persist();refresh();}\nfunction draw(){ctx.clearRect(0,0,W,H);if(image&&imageReady)ctx.drawImage(image,0,0,W,H);if(hidden)return;f().boxes.forEach((b,i)=>{let color=i===sel?\'#fbbf24\':f().status===\'reviewed\'?\'#43e6a1\':\'#36b9f2\';ctx.strokeStyle=color;ctx.lineWidth=3;ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);ctx.font=\'bold 20px sans-serif\';let label=\'ID \'+b.id;ctx.fillStyle=color;ctx.fillRect(b.x1,Math.max(0,b.y1-25),ctx.measureText(label).width+12,25);ctx.fillStyle=\'#09222a\';ctx.fillText(label,b.x1+6,Math.max(20,b.y1-5));if(i===sel){ctx.fillStyle=color;ctx.fillRect(b.x2-10,b.y2-10,20,20);}});if(drag&&drag.kind===\'new\'){ctx.strokeStyle=\'#fbbf24\';ctx.lineWidth=3;ctx.strokeRect(drag.x,drag.y,drag.endX-drag.x,drag.endY-drag.y);}}\nfunction refresh(){let reviewed=S.frames.filter(r=>r.status===\'reviewed\').length;let unresolved=S.frames.filter(r=>r.status===\'unresolved\').length;$(\'progress\').max=N;$(\'progress\').value=reviewed;$(\'progressText\').textContent=`${reviewed}/${N} reviewed · ${unresolved} unresolved`;$(\'seek\').value=idx;$(\'frameInfo\').textContent=`Frame ${idx+1}/${N} · source ${f().source_frame} · ${(f().source_frame/D.fps).toFixed(2)} s`;$(\'count\').textContent=f().boxes.length;$(\'reviewStatus\').textContent=f().status.toUpperCase();$(\'reviewStatus\').className=f().status===\'reviewed\'?\'ok\':\'status\';$(\'mot\').disabled=reviewed!==N;$(\'prev\').disabled=idx===0;$(\'next\').disabled=idx===N-1;$(\'copyPrev\').disabled=idx===0||S.frames[idx-1].status!==\'reviewed\';$(\'undo\').disabled=!undo||undo.idx!==idx;let l=$(\'list\');l.replaceChildren();f().boxes.forEach((b,i)=>{let el=document.createElement(\'button\');el.className=\'item\'+(i===sel?\' sel\':\'\');el.textContent=`ID ${b.id} · ${Math.round(b.x2-b.x1)}×${Math.round(b.y2-b.y1)}`;el.onclick=()=>{sel=i;refresh()};l.append(el);});let b=f().boxes[sel];$(\'trackId\').value=b?b.id:\'\';$(\'vis\').value=b&&b.visibility!==null?String(b.visibility):\'\';[\'setId\',\'del\',\'vis\'].forEach(k=>$(k).disabled=!b);draw();refreshR2();}\nfunction go(i){if(drag)return;idx=Math.max(0,Math.min(N-1,i));sel=-1;undo=null;[\'chk1\',\'chk2\',\'chk3\'].forEach(k=>$(k).checked=false);const token=++loadToken;imageReady=false;image=new Image();image.onload=()=>{if(token===loadToken){imageReady=true;draw();}};image.onerror=()=>say(\'Image unavailable: extract the entire ZIP, then open index.html.\');image.src=D.frames[idx].file;refresh();}\nfunction stop(){if(playing){clearInterval(playing);playing=null;}$(\'play\').textContent=\'Play\';}\n$(\'prev\').onclick=()=>{stop();go(idx-1)};$(\'next\').onclick=()=>{stop();go(idx+1)};$(\'seek\').oninput=e=>{stop();go(+e.target.value)};$(\'play\').onclick=()=>{if(playing)return stop();$(\'play\').textContent=\'Pause\';playing=setInterval(()=>{if(idx===N-1)stop();else go(idx+1)},Math.max(120,1000*D.stride/D.fps));};\n$(\'draw\').onclick=()=>{stop();mode=mode===\'draw\'?\'select\':\'draw\';$(\'draw\').classList.toggle(\'active\',mode===\'draw\');say(mode===\'draw\'?\'Drag to add a new box.\':\'Select or move a box.\');};$(\'hide\').onclick=()=>{hidden=!hidden;$(\'hide\').textContent=hidden?\'Show boxes\':\'Hide boxes\';draw();sideViews();};\nfunction pt(e){let r=cv.getBoundingClientRect();return [Math.max(0,Math.min(W,(e.clientX-r.left)*W/r.width)),Math.max(0,Math.min(H,(e.clientY-r.top)*H/r.height))];}\ncv.onpointerdown=e=>{if(hidden||!imageReady||e.button!==0)return;stop();let [x,y]=pt(e);if(mode===\'draw\'){snapshot();drag={kind:\'new\',x,y,endX:x,endY:y};}else{let b=f().boxes[sel];if(b&&Math.hypot(x-b.x2,y-b.y2)<25){snapshot();drag={kind:\'resize\',x,y,b:clone(b)};}else{let hits=f().boxes.map((b,i)=>({b,i})).filter(({b})=>x>=b.x1&&x<=b.x2&&y>=b.y1&&y<=b.y2).sort((a,b)=>(a.b.x2-a.b.x1)*(a.b.y2-a.b.y1)-(b.b.x2-b.b.x1)*(b.b.y2-b.b.y1));sel=hits.length?hits[0].i:-1;if(sel>=0){snapshot();drag={kind:\'move\',x,y,b:clone(f().boxes[sel])};}refresh();}}if(drag)cv.setPointerCapture(e.pointerId);};\ncv.onpointermove=e=>{if(!drag)return;let [x,y]=pt(e);if(drag.kind===\'new\'){drag.endX=x;drag.endY=y;}else{let b=f().boxes[sel],o=drag.b;if(drag.kind===\'move\'){let dx=Math.max(-o.x1,Math.min(W-o.x2,x-drag.x)),dy=Math.max(-o.y1,Math.min(H-o.y2,y-drag.y));Object.assign(b,{x1:o.x1+dx,x2:o.x2+dx,y1:o.y1+dy,y2:o.y2+dy});}else{b.x2=Math.max(b.x1+1,Math.min(W,x));b.y2=Math.max(b.y1+1,Math.min(H,y));}}draw();};\ncv.onpointerup=e=>{if(!drag)return;let changed=false;if(drag.kind===\'new\'){let x1=Math.min(drag.x,drag.endX),x2=Math.max(drag.x,drag.endX),y1=Math.min(drag.y,drag.endY),y2=Math.max(drag.y,drag.endY);if(x2-x1>=2&&y2-y1>=2&&S.next_id<=999999){f().boxes.push({id:S.next_id++,x1,y1,x2,y2,visibility:null,origin:\'human_added\'});sel=f().boxes.length-1;changed=true;}}else{let b=f().boxes[sel];changed=[\'x1\',\'x2\',\'y1\',\'y2\'].some(k=>Math.abs(b[k]-drag.b[k])>1e-8);}drag=null;if(changed){invalidate();persist();}refresh();};\ncv.onpointercancel=()=>{if(drag&&undo&&undo.idx===idx)S.frames[idx]=undo.frame;drag=null;undo=null;refresh();};\n$(\'setId\').onclick=()=>{let id=Number($(\'trackId\').value);if(!Number.isInteger(id)||id<1||id>999999||f().boxes.some((b,i)=>i!==sel&&b.id===id))return say(\'ID must be a unique positive integer within this frame.\');edit(()=>{f().boxes[sel].id=id;S.next_id=Math.max(S.next_id,id+1)});};\n$(\'del\').onclick=()=>{if(sel>=0)edit(()=>{f().boxes.splice(sel,1);sel=-1;});};$(\'vis\').onchange=()=>{if(sel>=0){const v=$(\'vis\').value;edit(()=>{f().boxes[sel].visibility=v===\'\'?null:+v});}};\n$(\'clear\').onclick=()=>{if(confirm(\'Clear all current boxes?\'))edit(()=>{f().boxes=[];sel=-1;});};$(\'reset\').onclick=()=>{if(confirm(\'Discard current changes and restore unverified suggestions?\'))edit(()=>{f().boxes=clone(D.frames[idx].suggestions);sel=-1;});};$(\'copyPrev\').onclick=()=>{if(idx>0&&S.frames[idx-1].status===\'reviewed\'&&confirm(\'Replace current boxes with previous reviewed boxes?\'))edit(()=>{f().boxes=clone(S.frames[idx-1].boxes);sel=-1;});};$(\'undo\').onclick=()=>{if(undo&&undo.idx===idx){let rev=f().revision;S.frames[idx]=undo.frame;undo=null;f().revision=Math.max(rev,f().revision);invalidate();sel=-1;persist();refresh();}};\n$(\'reviewer\').onchange=()=>{S.reviewer=$(\'reviewer\').value.trim();persist();};$(\'verify\').onclick=()=>{stop();let r=$(\'reviewer\').value.trim();if(!/^[A-Za-z0-9_-]{1,32}$/.test(r))return say(\'Enter a reviewer code, e.g. R01.\');if(!imageReady)return say(\'Wait for frame image to load.\');if(![\'chk1\',\'chk2\',\'chk3\'].every(k=>$(k).checked))return say(\'Complete all three review checks.\');if(!f().boxes.every(validBox)||new Set(f().boxes.map(b=>b.id)).size!==f().boxes.length)return say(\'Invalid box or duplicate ID.\');S.reviewer=r;f().status=\'reviewed\';f().review={reviewer:r,at:new Date().toISOString(),revision:f().revision,checks:[true,true,true]};persist();refresh();say(\'Reviewed. Continue to next frame.\');};$(\'unverify\').onclick=()=>{invalidate();persist();refresh();};$(\'uncertain\').onclick=()=>{invalidate();f().status=\'unresolved\';persist();refresh();say(\'Flagged. Resolve before candidate ground-truth export.\');};\nfunction download(name,text,type){let u=URL.createObjectURL(new Blob([text],{type})),a=document.createElement(\'a\');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}\n$(\'save\').onclick=()=>{try{S=validate(S);persist();download(D.window+\'_cumulative_review.json\',JSON.stringify(S,null,2),\'application/json\');}catch(e){say(e.message);}};\nlet replaceMode=false;$(\'load\').onclick=()=>{replaceMode=false;$(\'importFile\').click();};$(\'replaceImport\').onclick=()=>{replaceMode=true;$(\'importFile\').click();};\n$(\'importFile\').onchange=async e=>{try{let file=e.target.files[0];if(!file)return;let s=validate(JSON.parse(await file.text()));if(replaceMode){if(!confirm(\'Replace ALL current records? A backup of your current state will be downloaded first.\'))return;download(D.window+\'_before_replace.json\',JSON.stringify(S,null,2),\'application/json\');S=s;}else{const m=mergeReviews(S,s);if(!confirm(`Merge reviewed records? Conflicting frames will be marked unresolved: ${m.conflicts.join(\', \')||\'none\'}. Both versions of conflicts are kept in exported JSON.`))return;S=validate(m.state);} $(\'reviewer\').value=S.reviewer;persist();go(idx);say(\'Imported. Resolve any conflicts before final export.\');}catch(err){say(\'Import rejected: \'+err.message);}finally{e.target.value=\'\';}};\n$(\'zoom\').onchange=()=>{cv.style.width=(100*Number($(\'zoom\').value))+\'%\';};\n$(\'nextPending\').onclick=()=>{stop();const order=Array.from({length:N},(_,k)=>(idx+1+k)%N);const i=order.find(j=>S.frames[j].status===\'unresolved\')??order.find(j=>S.frames[j].status!==\'reviewed\');if(i===undefined)say(\'All frames reviewed. Export cumulative JSON.\');else go(i);};\n$(\'nextWarning\').onclick=()=>{stop();const i=Array.from({length:N},(_,k)=>(idx+1+k)%N).find(j=>warningsFor(j).length&&S.frames[j].status!==\'reviewed\');if(i===undefined)say(\'No pending warning frames.\');else go(i);};\n$(\'carry\').onclick=()=>{try{if(idx===0||S.frames[idx-1].status!==\'reviewed\'||f().status!==\'unreviewed\'||f().revision!==0)return;const r=transfer(S.frames[idx-1].boxes,f().boxes);if(!r.matches)return say(\'No safe unique geometric matches. Inspect manually.\');if(confirm(`Transfer IDs and visibility to ${r.matches} strong mutual matches? No box geometry changes. Review all people and transferred values manually.`)){edit(()=>{f().boxes=r.boxes;S.next_id=Math.max(S.next_id,...r.boxes.map(b=>b.id+1));sel=-1;});say(\'Draft transferred. Human review required.\');}}catch(e){say(e.message);}};\n$(\'mot\').onclick=()=>{try{validate(S);if(S.frames.some(r=>r.status!==\'reviewed\'))throw Error(\'Every frame must be reviewed.\');let lines=S.frames.flatMap(r=>[...r.boxes].sort((a,b)=>a.id-b.id).map(b=>[r.index,b.id,(b.x1+1).toFixed(3),(b.y1+1).toFixed(3),(b.x2-b.x1).toFixed(3),(b.y2-b.y1).toFixed(3),1,1,b.visibility===null?-1:b.visibility].join(\',\')));download(D.window+\'_candidate_gt.txt\',lines.join(\'\\n\')+\'\\n\',\'text/plain\');say(\'Candidate GT exported. Also export review JSON for validation. Unknown visibility uses -1; review evaluator policy before scoring.\');}catch(e){say(e.message);}};\nwindow.addEventListener(\'keydown\',e=>{if([\'INPUT\',\'SELECT\',\'TEXTAREA\',\'BUTTON\'].includes(document.activeElement.tagName))return;if(e.key===\'ArrowRight\'){stop();go(idx+1)}else if(e.key===\'ArrowLeft\'){stop();go(idx-1)}else if(e.key===\'Delete\'&&sel>=0){e.preventDefault();$(\'del\').click();}});\ngo(0);\n</script></html>\n'


def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def canonical(v): return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def atomic(p,b):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.tmp'); t.write_bytes(b); t.replace(p)
def dump(p,v): atomic(p,json.dumps(v,indent=2,allow_nan=False).encode())
def readj(p): return json.loads(Path(p).read_text())
def verified(p):
    with zipfile.ZipFile(p) as z:
        m=json.loads(z.read('manifest.json')); hashes=m['file_hashes']; names=z.namelist()
        require(len(names)==len(set(names)) and set(names)==set(hashes)|{'manifest.json'},'ZIP member mismatch')
        for n,h in hashes.items():
            require(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts and '\\' not in n,'Unsafe ZIP member')
            require(sha(z.read(n))==h,'ZIP hash mismatch: '+n)
    return m

def fingerprint(z):
    h=hashlib.sha256()
    for i in z.infolist():
        h.update(json.dumps([i.filename,i.file_size,i.CRC,i.compress_size],ensure_ascii=False).encode()); h.update(b'\n')
    return h.hexdigest()

def upload(prompt):
    print(prompt,flush=True)
    from google.colab import files
    return [Path(n).resolve() for n in files.upload()]
def colab_download(p,cfg):
    print('[OUTPUT]',p, 'MiB:',round(Path(p).stat().st_size/(2**20),2),flush=True)
    if cfg['auto_download']:
        from google.colab import files
        files.download(str(p))
def find_prior(cfg):
    p=Path(cfg['prior_zip']); paths=[p]+list(Path('/content').glob('PresenceIQ_V13_3B*.zip'))
    for p in paths:
        if p.is_file() and digest(p)==PRIOR_SHA: return p
    for p in upload('Upload ONLY PresenceIQ_V13_3B_checkpoint (2).zip (6.38 MiB), or identical PresenceIQ_V13_3B_AUDITED_COMPLETE.zip.'):
        if p.is_file() and digest(p)==PRIOR_SHA: return p
    raise RuntimeError('Correct V13.3B ZIP not found. Expected SHA-256 '+PRIOR_SHA)
def load_plan(p,window):
    require(digest(p)==PRIOR_SHA,'Incorrect prior ZIP bytes'); m=verified(p); require(m['status']=='COMPLETE','Prior is incomplete')
    with zipfile.ZipFile(p) as z:
        plan=list(csv.DictReader(io.StringIO(z.read('mot_annotation_windows.csv').decode()))); src=json.loads(z.read('signature.json'))['source']; videos=list(csv.DictReader(io.StringIO(z.read('video_metadata.csv').decode())))
    selected=[r for r in plan if r['window']==window]; require(len(selected)==1,'Unknown planned window: '+window); r=selected[0]
    v=[v for v in videos if v['group']==r['group'] and v['status']=='probed']; require(len(v)==1,'Missing video metadata')
    v=v[0]; print('[PRIOR VERIFIED]',len(m['file_hashes']),'hashes;',len(plan),'planned windows')
    return dict(window=r['window'],group=r['group'],split=r['split'],start=int(r['start_frame']),end=int(r['end_frame_exclusive']),stride=int(r['annotation_stride']),fps=float(r['fps']),video=v['video'],width=int(v['width']),height=int(v['height']),video_frames=int(v['frames'])),src

def iou(a,b):
    a=np.asarray(a,float).reshape(-1,4); b=np.asarray(b,float).reshape(-1,4)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])); inter=wh.prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-15)
def link(prev,boxes,next_id,thr):
    # Simple adjacent-frame IoU suggestions, NOT ByteTrack, NOT verified identity.
    coords=['x1','y1','x2','y2']; ids={}
    if prev and boxes:
        m=iou([[b[k] for k in coords] for b in prev],[[b[k] for k in coords] for b in boxes]); ok=m>=thr
        # Prefer maximum number of eligible matches before total IoU.
        rr,cc=linear_sum_assignment(-(ok*(min(m.shape)+1+m)))
        for i,j in zip(rr,cc):
            if ok[i,j]: ids[int(j)]=prev[i]['id']
    for j,b in enumerate(boxes):
        if j not in ids: ids[j]=next_id; next_id+=1
        b['id']=ids[j]; b['visibility']=None; b['origin']='model_suggestion'
    return boxes,next_id

def check_box(b,w,h):
    require(isinstance(b,dict),'Box must be object'); ident=b.get('id'); require(type(ident) is int and 1<=ident<=999999,'Invalid ID')
    a=[b.get(k) for k in ('x1','y1','x2','y2')]; require(all(type(v) in (int,float) and math.isfinite(v) for v in a),'Invalid coordinates'); x1,y1,x2,y2=a
    require(0<=x1<x2<=w and 0<=y1<y2<=h,'Box outside frame or degenerate'); vis=b.get('visibility'); require(vis is None or (type(vis) in (int,float) and vis in (.25,.5,.75,1)),'Invalid visibility')

def check_data(d):
    require(d['schema']==SCHEMA,'Wrong package schema'); core={k:v for k,v in d.items() if k!='package_id'}; require(sha(canonical(core))==d['package_id'],'Package identity mismatch')
    require(d['width']>0 and d['height']>0 and d['stride']>0 and d['fps']>0,'Invalid video dimensions or sampling')
    require(len(d['frames'])==len(range(d['start'],d['end'],d['stride'])),'Frame count mismatch')
    for j,r in enumerate(d['frames']):
        require(r['index']==j+1 and r['source_frame']==d['start']+j*d['stride'] and r['file']==f'frames/{j+1:06d}.jpg','Frame mapping mismatch')
        for b in r['suggestions']: check_box(b,d['width'],d['height'])
        require(len(set(b['id'] for b in r['suggestions']))==len(r['suggestions']),'Duplicate suggestion ID')
    return d

def extract_frames(z,plan,work,cfg):
    frames=work/'frames'; frames.mkdir(exist_ok=True); cache=work/'frame_index.json'; saved=readj(cache) if cache.exists() else {}
    targets=list(range(plan['start'],plan['end'],plan['stride'])); targets_set=set(targets); position={n:i+1 for i,n in enumerate(targets)}
    def valid_saved(n):
        r=saved.get(str(n),{}); p=work/f'frames/{position[n]:06d}.jpg'; return p.is_file() and r.get('sha256')==digest(p) and r.get('index')==position[n] and r.get('file')==f'frames/{position[n]:06d}.jpg' and r.get('source_frame')==n and isinstance(r.get('decoded_bgr_sha256'),str) and len(r['decoded_bgr_sha256'])==64
    missing={n for n in targets if not valid_saved(n)}
    if missing:
        # Decode sequentially from source frame 0; no approximate random seek.
        member=z.getinfo(plan['video']); require(shutil.disk_usage(work).free>member.file_size+250*2**20,'Insufficient local storage for one temporary source video')
        with tempfile.TemporaryDirectory(dir=work) as td:
            vp=Path(td)/'source.avi'; print('[VIDEO] Extracting only',member.filename,flush=True)
            with z.open(member) as src, open(vp,'wb') as dst: shutil.copyfileobj(src,dst,8<<20)
            cap=cv2.VideoCapture(str(vp)); require(cap.isOpened(),'Video decoder failed')
            try:
                require(abs(cap.get(cv2.CAP_PROP_FPS)-plan['fps'])<0.01,'Video FPS differs from plan')
                require(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==plan['video_frames'],'Video length differs from plan')
                for n in range(max(missing)+1):
                    require(cap.grab(),f'Decode stopped before source frame {n}')
                    if n in targets_set and n in missing:
                        ok,a=cap.retrieve(); require(ok and a.shape[:2]==(plan['height'],plan['width']),'Frame retrieval/dimension failure')
                        # Decoded source pixels fingerprinted; JPEG is a review copy.
                        ret,enc=cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,cfg['jpeg_quality']]); require(ret,'JPEG encoding failed')
                        b=enc.tobytes(); j=position[n]; name=f'frames/{j:06d}.jpg'; atomic(work/name,b)
                        saved[str(n)]=dict(index=j,source_frame=n,file=name,sha256=sha(b),decoded_bgr_sha256=sha(a.tobytes()))
                        dump(cache,saved)
                        if j%10==0 or j==len(targets): print(f'[FRAMES] {j}/{len(targets)} source={n}',flush=True)
                    elif n and n%2000==0: print('[DECODE] sequential source frame',n,flush=True)
            finally: cap.release()
    require(all(valid_saved(n) for n in targets),'Frame cache incomplete')
    print('[FRAMES VERIFIED]',len(targets),'JPEG review copies',flush=True)
    return [saved[str(n)] for n in targets]

def suggest(frames,work,cfg,plan):
    if not cfg['suggestions']: return [dict(r,suggestions=[]) for r in frames]
    mp=Path(cfg['root'])/cfg['model']; require(mp.is_file() and digest(mp)==MODEL_SHA,'Model missing or hash differs: '+str(mp))
    cache=work/'suggestion_index.json'; rows=readj(cache) if cache.exists() else []; prev=[]; next_id=1
    require(len(rows)<=len(frames),'Suggestion cache too long')
    for i,r in enumerate(rows):
        require(r['sha256']==frames[i]['sha256'] and r['index']==frames[i]['index'],'Suggestion cache frame mismatch')
        for b in r['suggestions']: check_box(b,plan['width'],plan['height'])
        require(len(set(b['id'] for b in r['suggestions']))==len(r['suggestions']),'Duplicate cached ID')
        next_id=max(next_id,max((b['id']+1 for b in r['suggestions']),default=1)); prev=r['suggestions']
    if len(rows)==len(frames): print('[SUGGESTIONS] existing complete cache'); return rows
    try: ver=md.version('ultralytics')
    except md.PackageNotFoundError: ver=None
    if ver!=cfg['ultralytics_version']:
        subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics=='+cfg['ultralytics_version']])
    from ultralytics import YOLO
    import torch
    if str(cfg['device'])!='cpu': require(torch.cuda.is_available(),'GPU requested but unavailable; set device=cpu or enable GPU')
    model=YOLO(str(mp)); require(model.names[0].lower()=='person','Unexpected model class 0')
    # Log actual environment; a different environment is allowed for annotation proposals only.
    env=dict(ultralytics=md.version('ultralytics'),torch=torch.__version__,opencv=cv2.__version__,device=str(cfg['device']),precision='FP32')
    ep=work/'proposal_environment.json'
    if ep.exists(): require(readj(ep)==env,'Proposal environment changed; use fresh work directory or restore original environment')
    else: dump(ep,env)
    for r in frames[len(rows):]:
        a=cv2.imread(str(work/r['file'])); require(a is not None,'Cannot read review JPEG')
        res=model.predict(a,device=cfg['device'],half=False,classes=[0],conf=cfg['confidence'],imgsz=cfg['imgsz'],iou=cfg['nms_iou'],max_det=cfg['max_det'],verbose=False)[0]
        require(all(p.dtype==torch.float32 for p in model.model.parameters()),'Proposal model not FP32')
        raw=res.boxes.xyxy.cpu().numpy(); conf=res.boxes.conf.cpu().numpy(); boxes=[]
        for a,c in zip(raw,conf):
            x1,y1,x2,y2=map(float,a); x1=max(0,min(plan['width'],x1)); x2=max(0,min(plan['width'],x2)); y1=max(0,min(plan['height'],y1)); y2=max(0,min(plan['height'],y2))
            if x2>x1 and y2>y1: boxes.append(dict(x1=x1,y1=y1,x2=x2,y2=y2,confidence=float(c)))
        boxes.sort(key=lambda b:(-b['confidence'],b['x1'],b['y1'])); boxes,next_id=link(prev,boxes,next_id,cfg['link_iou']); prev=boxes
        rows.append(dict(r,suggestions=boxes)); dump(cache,rows)
        if len(rows)%10==0 or len(rows)==len(frames): print(f'[SUGGESTIONS] {len(rows)}/{len(frames)} (unverified)',flush=True)
        if cfg.get('checkpoint_every',0)>0 and len(rows)%cfg['checkpoint_every']==0: save_preparation_checkpoint(work,cfg,plan)
    return rows

def pack(path,files,status,extra=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); hashes={}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for n,p in sorted(files.items()):
            b=Path(p).read_bytes() if isinstance(p,Path) else p; z.writestr(n,b); hashes[n]=sha(b)
        z.writestr('manifest.json',json.dumps(dict(schema=SCHEMA,status=status,file_hashes=hashes,**(extra or {})),indent=2))
    verified(tmp); tmp.replace(path); return path

def make_package(d,work,out):
    check_data(d); b=json.dumps(d,separators=(',',':'),allow_nan=False).replace('<','\\u003c'); html=HTML_TEMPLATE.replace('__DATA__',b)
    files={'index.html':html.encode(),'package.json':json.dumps(d,indent=2).encode(),'README.txt':('PRIVATE ANNOTATION MATERIAL. Extract the entire ZIP locally and open index.html in Chrome or Edge. No internet needed. Review every frame. Export JSON regularly. MOT candidate GT is not automatically verified. Do not upload raw classroom imagery to chat or public websites. Use only with appropriate dataset permissions.\n').encode()}
    files['research_partition.json']=json.dumps(dict(role=window_role(d['group']),source_split=d['split'],group=d['group'],model_assisted=bool(d['provenance']['settings']['suggestions']),independent_second_review=False),indent=2).encode()
    for r in d['frames']: files[r['file']]=work/r['file']; require(digest(files[r['file']])==r['sha256'],'Frame hash changed')
    return pack(out,files,'ANNOTATION_READY_UNREVIEWED',dict(package_id=d['package_id'],window=d['window']))

def save_preparation_checkpoint(work,cfg,plan):
    # Portable local artifact, contains PRIVATE JPEG review frames. Never write to Drive.
    files={}
    for n in ('signature.json','frame_index.json','suggestion_index.json','proposal_environment.json'):
        if (work/n).is_file(): files[n]=work/n
    for p in (work/'frames').glob('*.jpg'): files['frames/'+p.name]=p
    out=Path(cfg['output_dir'])/f'PresenceIQ_V13_5A_{plan["window"]}_checkpoint.zip'
    pack(out,files,'PREPARATION_CHECKPOINT',dict(window=plan['window']))
    print('[CHECKPOINT]',out,flush=True)
    return out

def restore_preparation_checkpoint(p,work,sig):
    m=verified(p); require(m['status']=='PREPARATION_CHECKPOINT','Not a preparation checkpoint')
    with zipfile.ZipFile(p) as z:
        require(json.loads(z.read('signature.json'))==sig,'Checkpoint signature mismatch')
        for n in m['file_hashes']:
            require(n in ('signature.json','frame_index.json','suggestion_index.json','proposal_environment.json') or re.fullmatch(r'frames/[0-9]{6}\.jpg',n),'Unexpected checkpoint member')
        for n in m['file_hashes']: atomic(work/n,z.read(n))
    print('[RESUME] verified preparation checkpoint',flush=True)

def window_role(group):
    require(group in ('001','012','006','013','017'),'Unknown research group')
    return 'development' if group=='001' else 'validation' if group=='012' else 'heldout'

def prepare(cfg):
    if cfg['mount_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    prior=find_prior(cfg); plan,src=load_plan(prior,cfg['window']); role=window_role(plan['group']); require(role==cfg['stage'],'Window not in requested research partition'); require(role!='heldout' or (re.fullmatch(r'[0-9a-f]{64}',cfg['frozen_policy_sha256']) is not None and not cfg['suggestions'] and cfg['allow_secondary']),'Held-out preparation locked: freeze policy and disable model suggestions first'); require(role=='development' or not cfg['suggestions'] or cfg['allow_model_assisted_evaluation'],'Nondevelopment model-assisted annotation disabled by default'); print('[RESEARCH PARTITION]',role,flush=True)
    require(0<=plan['start']<plan['end']<=plan['video_frames'],'Invalid source window')
    path=Path(cfg['root'])/cfg['archive']; require(path.is_file() and path.stat().st_size==src['archives'][0]['size'],'Source archive missing or size differs')
    if cfg['suggestions']:
        mp=Path(cfg['root'])/cfg['model']; require(mp.is_file() and digest(mp)==MODEL_SHA,'Model hash verification failed')
    settings={k:cfg[k] for k in ('suggestions','device','ultralytics_version','confidence','imgsz','nms_iou','max_det','link_iou','jpeg_quality')}
    sig=dict(plan=plan,source_fingerprint=src['archives'][0]['central_directory_sha256'],prior_sha256=PRIOR_SHA,model_sha256=MODEL_SHA if cfg['suggestions'] else None,settings=settings,decode_opencv=cv2.__version__,research_role=role,frozen_policy_sha256=cfg['frozen_policy_sha256'] or None)
    work=Path(cfg['work'])/plan['window']/sha(canonical(sig))[:16]; work.mkdir(parents=True,exist_ok=True)
    sp=work/'signature.json'; require(not sp.exists() or readj(sp)==sig,'Local signature mismatch'); dump(sp,sig)
    out=Path(cfg['output_dir'])/f'PresenceIQ_V13_5A_{plan["window"]}_ANNOTATION_READY.zip'
    if cfg['resume_checkpoint']:
        restore_preparation_checkpoint(Path(cfg['resume_checkpoint']),work,sig)
    # Optional portable recovery of a previously completed annotation package.
    if cfg['resume_package']:
        p=Path(cfg['resume_package']); m=verified(p); require(m['status']=='ANNOTATION_READY_UNREVIEWED','Not an annotation-ready package')
        with zipfile.ZipFile(p) as z: d=check_data(json.loads(z.read('package.json'))); require(d['provenance']==sig,'Resume package settings/source mismatch'); require(all(sha(z.read(r['file']))==r['sha256'] for r in d['frames']),'Resume frame hash mismatch')
        if p.resolve()!=out.resolve(): shutil.copy2(p,out)
        colab_download(out,cfg); return
    try:
        with zipfile.ZipFile(path) as z:
            require(fingerprint(z)==sig['source_fingerprint'],'Archive central-directory fingerprint differs')
            print('[SOURCE PASS]',plan['window'],plan['start'],plan['end'], 'stride',plan['stride'],flush=True)
            frames=extract_frames(z,plan,work,cfg)
    except (Exception,KeyboardInterrupt):
        save_preparation_checkpoint(work,cfg,plan)
        raise
    if cfg.get('checkpoint_every',0)>0: save_preparation_checkpoint(work,cfg,plan)
    try:
        rows=suggest(frames,work,cfg,plan)
    except (Exception,KeyboardInterrupt):
        save_preparation_checkpoint(work,cfg,plan)
        raise
    d=dict(schema=SCHEMA,window=plan['window'],group=plan['group'],split=plan['split'],start=plan['start'],end=plan['end'],stride=plan['stride'],fps=plan['fps'],width=plan['width'],height=plan['height'],frames=rows,provenance=sig,proposal_environment=readj(work/'proposal_environment.json') if cfg['suggestions'] else None,identity_scope='window-local anonymous; no cross-window identity',review_status='unreviewed',decode_policy='sequential OpenCV grab/retrieve from source zero; review JPEG copies; no random seek')
    d['package_id']=sha(canonical(d)); make_package(d,work,out)
    print('[ANNOTATION READY]',len(rows),'frames;',sum(len(r['suggestions']) for r in rows),'unverified boxes; zero human-reviewed frames',flush=True)
    colab_download(out,cfg)

def validate_review(d,s):
    check_data(d); require(s['schema']=='presenceiq-d1-review-v1' and s['package_id']==d['package_id'] and s['window']==d['window'],'Review belongs to another package')
    require(isinstance(s['frames'],list) and len(s['frames'])==len(d['frames']),'Review frame count mismatch')
    reviewer_re=r'[A-Za-z0-9_-]{1,32}'; require(isinstance(s.get('reviewer'),str) and (not s['reviewer'] or re.fullmatch(reviewer_re,s['reviewer'])),'Invalid reviewer code')
    rows=[]; audits=[]; states={}; review_ids=set()
    for r,p in zip(s['frames'],d['frames']):
        require(type(r['index']) is int and type(r['source_frame']) is int and r['index']==p['index'] and r['source_frame']==p['source_frame'],'Frame order/source mismatch')
        st=r['status']; require(st in ('reviewed','unreviewed','unresolved'),'Unknown review status'); require(type(r['revision']) is int and r['revision']>=0,'Invalid revision'); states[st]=states.get(st,0)+1
        require(isinstance(r['boxes'],list),'Boxes must be list'); ids=set()
        for b in r['boxes']:
            check_box(b,d['width'],d['height']); require(b['id'] not in ids,'Repeated ID in frame '+str(r['index'])); ids.add(b['id'])
        if st=='reviewed':
            v=r['review']; require(isinstance(v,dict) and v.get('revision')==r['revision'] and v.get('checks')==[True,True,True] and all(type(x) is bool for x in v['checks']),'Missing review attestation')
            require(isinstance(v.get('reviewer'),str) and re.fullmatch(reviewer_re,v['reviewer']),'Invalid review code'); review_ids.add(v['reviewer']); dt=datetime.datetime.fromisoformat(v['at'].replace('Z','+00:00')); require(dt.tzinfo is not None,'Missing timestamp timezone')
            for b in sorted(r['boxes'],key=lambda b:b['id']):
                # MOT uses 1-based frame, ID, left, top; original width and height.
                rows.append([r['index'],b['id'],b['x1']+1,b['y1']+1,b['x2']-b['x1'],b['y2']-b['y1'],1,1,-1 if b['visibility'] is None else b['visibility']])
        else: require(r.get('review') is None,'Non-reviewed frame has attestation')
        audits.append(dict(frame=r['index'],source_frame=r['source_frame'],status=st,revision=r['revision'],suggested=len(p['suggestions']),current=len(r['boxes']),reviewer=r['review']['reviewer'] if st=='reviewed' else ''))
    complete=states.get('reviewed',0)==len(d['frames']); require(not complete or review_ids,'Missing reviewer')
    return rows,audits,dict(window=d['window'],package_id=d['package_id'],frames=len(d['frames']),states=states,reviewer_codes=sorted(review_ids),candidate_boxes=len(rows),candidate_gt_ready=complete,second_review='NOT_ESTABLISHED',identity_correctness='HUMAN_ATTESTATION_ONLY',note='Structural validation only; does not prove box completeness, correct identities, or independent review.')

def review_export(package,review,outdir):
    m=verified(package); require(m['status']=='ANNOTATION_READY_UNREVIEWED','Expected annotation package')
    with zipfile.ZipFile(package) as z:
        d=check_data(json.loads(z.read('package.json'))); require(m['package_id']==d['package_id'],'Manifest package mismatch'); require(all(sha(z.read(r['file']))==r['sha256'] for r in d['frames']),'Review image hash mismatch')
    s=readj(review); rows,audits,summary=validate_review(d,s)
    buf=io.StringIO(); wr=csv.DictWriter(buf,fieldnames=list(audits[0])); wr.writeheader(); wr.writerows(audits)
    # No raw frames or proposal confidence/coordinates included in validation export, except reviewer-edited box coordinates in review JSON.
    files={'review.json':json.dumps(s,indent=2).encode(),'review_audit.csv':buf.getvalue().encode(),'summary.json':json.dumps(summary,indent=2).encode(),'frame_mapping.csv':('frame,source_frame,review_jpeg_sha256,decoded_bgr_sha256\n'+'\n'.join(f"{r['index']},{r['source_frame']},{r['sha256']},{r['decoded_bgr_sha256']}" for r in d['frames'])+'\n').encode(),'provenance.json':json.dumps(d['provenance'],indent=2).encode()}
    status='REVIEW_DRAFT' if not summary['candidate_gt_ready'] else 'HUMAN_REVIEWED_CANDIDATE_GT'
    if summary['candidate_gt_ready']:
        lines=[','.join([str(r[0]),str(r[1]),*[f'{v:.6f}' for v in r[2:6]],str(r[6]),str(r[7]),str(r[8])]) for r in rows]; files['gt/gt.txt']=('\n'.join(lines)+('\n' if lines else '')).encode()
        files['seqinfo.ini']=f"[Sequence]\nname={d['window']}\nimDir=img1\nframeRate={d['fps']/d['stride']:.9f}\nseqLength={len(d['frames'])}\nimWidth={d['width']}\nimHeight={d['height']}\nimExt=.jpg\n".encode()
    out=Path(outdir)/f"PresenceIQ_V13_5A_{d['window']}_{status}.zip"; pack(out,files,status,dict(package_id=d['package_id'],annotation_package_sha256=digest(package))); print(json.dumps(summary,indent=2)); return out

def validate_action(cfg):
    package=Path(cfg['resume_package']) if cfg['resume_package'] else None; review=Path(cfg['review_json']) if cfg['review_json'] else None
    if not package or not package.is_file() or not review or not review.is_file():
        paths=upload('Upload one annotation-ready ZIP and its matching cumulative review JSON.')
        for p in paths:
            if p.suffix.lower()=='.zip': package=p
            elif p.suffix.lower()=='.json': review=p
    require(package and review and package.is_file() and review.is_file(),'Both annotation package ZIP and review JSON are required')
    colab_download(review_export(package,review,cfg['output_dir']),cfg)

def main(cfg=CFG):
    print('='*78+'\nPRESENCEIQ V13.5A | ANNOTATION STUDIO R2 | PRIVATE | NO TRAINING\n'+'='*78,flush=True)
    if cfg['action']=='prepare': prepare(cfg)
    elif cfg['action']=='validate_review': validate_action(cfg)
    else: raise RuntimeError('Unknown action; use prepare or validate_review')
if __name__=='__main__': main()
