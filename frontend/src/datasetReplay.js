import { unzipSync, strFromU8 } from 'fflate';
import Papa from 'papaparse';

const NAMES = {
  summary: ['v11_3_full_video_tracking_summary.json'],
  frames: ['v11_3_all_chunk_frame_summary.csv','v11_3_all_frame_summary.csv'],
  detections: ['v11_3_all_chunk_detections.csv','v11_3_all_detections.csv']
};
const MAX_BYTES = 256 * 1024 * 1024;
function fail(message) { throw new Error('Dataset validation: ' + message); }
function csv(text, columns) {
  const result = Papa.parse(text, {header:true, skipEmptyLines:'greedy', transformHeader:h=>h.trim().replace(/^\uFEFF/,'')});
  if (result.errors.length) fail('CSV parsing error: ' + result.errors[0].message);
  for (const c of columns) if (!result.meta.fields?.includes(c)) fail('Missing CSV column: '+c);
  return result.data;
}
function number(value, name, min, max, integer=false) {
  if (value === undefined || value === null || String(value).trim()==='') fail('Missing '+name);
  const v=Number(value);
  if (!Number.isFinite(v)||v<min||v>max||(integer&&!Number.isInteger(v))) fail('Invalid '+name+': '+value);
  return v;
}
function core(row) {
  if (row.is_core===undefined) return true;
  const v=String(row.is_core).trim().toLowerCase();
  if (['1','1.0','true'].includes(v)) return true;
  if (['0','0.0','false'].includes(v)) return false;
  fail('Invalid is_core value: '+v);
}
export function parseOriginalArchive(bytes) {
  if (bytes.length>MAX_BYTES) fail('ZIP exceeds 256 MB; use the desktop importer for larger exports.');
  let expanded=0;
  const wanted=Object.values(NAMES).flat();
  const files=unzipSync(bytes,{filter:entry=>{
    if (!wanted.includes(entry.name.split('/').pop())) return false;
    expanded+=entry.originalSize;
    if (expanded>MAX_BYTES) fail('Selected ZIP entries exceed 256 MB uncompressed.');
    return true;
  }});
  function entry(kind) {
    for (const filename of NAMES[kind]) {
      const found=Object.keys(files).filter(n=>n.split('/').pop()===filename);
      if (found.length>1) fail('Duplicate ZIP entry: '+filename);
      if (found.length===1) return strFromU8(files[found[0]]);
    }
    fail('Missing '+kind+' file. Select the original V11.3 tracking-results ZIP, not the raw dataset ZIP.');
  }
  const summary=JSON.parse(entry('summary').replace(/^\uFEFF/,''));
  if (summary.coverage?.all_chunks_complete!==true) fail('The tracking run is not marked complete.');
  const expected=number(summary.coverage.expected_core_sampled_frames,'expected core frames',1,1000000,true);
  const duration=number(summary.video?.duration_seconds,'video duration',1,86400);
  const detections=csv(entry('detections'),['source_frame','confidence']);
  const counts=new Map();
  for(const row of detections) {
    if (!core(row)) continue;
    const sf=number(row.source_frame,'source frame',0,100000000,true);
    const confidence=number(row.confidence,'confidence',0,1);
    const v=counts.get(sf)||[0,0]; v[0]+=confidence; v[1]++; counts.set(sf,v);
  }
  const frames=csv(entry('frames'),['source_frame','detections','tracked_detections','timestamp_sec']);
  const seen=new Set(); const records=[];
  for (const row of frames) {
    if (!core(row)) continue;
    const sf=number(row.source_frame,'source frame',0,100000000,true);
    if (seen.has(sf)) fail('Duplicate core frame '+sf);
    seen.add(sf);
    const count=number(row.detections,'detections',0,1000,true);
    const tracked=number(row.tracked_detections,'tracked detections',0,count,true);
    const timestamp=number(row.timestamp_sec,'frame timestamp',0,duration);
    const [sum,n]=counts.get(sf)||[0,0];
    if (n!==count) fail('Detection count mismatch at frame '+sf);
    records.push({sf,count,trackedCount:tracked,meanConfidence:n?sum/n:0,elapsedSeconds:timestamp,externalRef:'v11_3_video001_frame_'+String(sf).padStart(8,'0')});
  }
  if (records.length!==expected) fail('Expected '+expected+' unique core frames, found '+records.length);
  for(const sf of counts.keys()) if(!seen.has(sf)) fail('Detection without corresponding core frame '+sf);
  records.sort((a,b)=>a.sf-b.sf);
  for(let i=1;i<records.length;i++) if(records[i].elapsedSeconds<records[i-1].elapsedSeconds) fail('Frame timestamps out of order.');
  return {records:records.map(({sf,...row})=>row),expected,durationSeconds:duration,plannedMinutes:Math.ceil(duration/60),totalDetections:records.reduce((n,r)=>n+r.count,0)};
}
export async function importOriginalArchive(file,http,onProgress) {
  if(file.size>MAX_BYTES) fail('ZIP exceeds 256 MB.');
  onProgress('Validating original archive…');
  const bytes=new Uint8Array(await file.arrayBuffer());
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  const dataset=parseOriginalArchive(bytes);
  const key='presenceiq-replay-v2:'+digest;
  let state=JSON.parse(localStorage.getItem(key)||'null');
  let session=null;
  if(state?.sessionId) {
    try { session=await http('/api/sessions/'+state.sessionId); }
    catch(e){ if(!String(e.message).includes('HTTP 404')) throw e; state=null; }
  }
  if (!session) {
    session=await http('/api/sessions',{method:'POST',body:JSON.stringify({title:'AIRC-SMARTCLASS · V11.3 exact replay V2 · '+digest.slice(0,8),environment:'CLASSROOM',plannedMinutes:dataset.plannedMinutes,sourceDurationSeconds:dataset.durationSeconds,sourceMode:'AIRC_V11_3_REPLAY'})});
    state={sessionId:session._id,nextOffset:0};
    localStorage.setItem(key,JSON.stringify(state));
  }
  const sid=session._id;
  if(session.sourceMode!=='AIRC_V11_3_REPLAY'||session.windowSchema!=='EXACT_V2'||session.durationSeconds!==dataset.durationSeconds) fail('Saved checkpoint is not a dataset replay session.');
  if(session.status==='CLOSED'&&state.nextOffset===dataset.expected) return {...dataset,sessionId:sid,records:undefined};
  if(session.status==='CLOSED') fail('Incomplete replay session was closed. Do not mix replay data with another session.');
  if(session.status==='DRAFT') await http('/api/sessions/'+sid+'/start',{method:'POST'});
  if(!Number.isInteger(state.nextOffset)||state.nextOffset<0||state.nextOffset>dataset.expected) fail('Invalid local replay checkpoint.');
  for(let offset=state.nextOffset;offset<dataset.expected;offset+=100) {
    const batch=dataset.records.slice(offset,offset+100);
    const result=await http('/api/internal/sessions/'+sid+'/replay/batch',{method:'POST',body:JSON.stringify(batch)});
    if(result.processed!==batch.length) fail('Backend did not acknowledge all observations.');
    state.nextOffset=offset+batch.length;
    localStorage.setItem(key,JSON.stringify(state));
    onProgress('Imported '+state.nextOffset.toLocaleString()+' / '+dataset.expected.toLocaleString()+' original frames');
  }
  await http('/api/sessions/'+sid+'/close',{method:'POST'});
  return {sessionId:sid,expected:dataset.expected,totalDetections:dataset.totalDetections,plannedMinutes:dataset.plannedMinutes};
}
