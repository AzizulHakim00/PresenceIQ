import { test } from 'node:test';
import assert from 'node:assert/strict';
import { zipSync, strToU8 } from 'fflate';
import { parseOriginalArchive } from '../src/datasetReplay.js';

// Tiny in-memory unit-test fixtures only. They are never shipped as application data.
function archive(frames, detections) {
  return zipSync({
    'run/v11_3_full_video_tracking_summary.json':strToU8(JSON.stringify({coverage:{all_chunks_complete:true,expected_core_sampled_frames:2},video:{duration_seconds:60}})),
    'run/v11_3_all_frame_summary.csv':strToU8('source_frame,detections,tracked_detections,timestamp_sec,is_core\n'+frames),
    'run/v11_3_all_detections.csv':strToU8('source_frame,confidence,is_core\n'+detections)
  });
}
test('imports only core observations with matching actual detections',()=>{
  const result=parseOriginalArchive(archive('0,1,1,0,1\n3,0,0,0.12,1\n0,1,1,0,0\n','0,0.8,1\n0,0.2,0\n'));
  assert.equal(result.expected,2);
  assert.equal(result.totalDetections,1);
  assert.equal(result.records[0].meanConfidence,0.8);
  assert.equal(result.durationSeconds,60);
  assert.equal(result.records[1].elapsedSeconds,0.12);
  assert.equal(result.records[1].count,0);
  assert.equal(result.records[1].meanConfidence,0);
});
test('rejects frame/detection mismatch before import',()=>{
  assert.throws(()=>parseOriginalArchive(archive('0,2,1,0,1\n3,0,0,0.12,1\n','0,0.8,1\n')),/Detection count mismatch/);
});
test('rejects duplicate core source frames',()=>{
  assert.throws(()=>parseOriginalArchive(archive('0,1,1,0,1\n0,1,1,0,1\n','0,0.8,1\n')),/Duplicate core frame/);
});
