"""Offline verification of a privately held FINAL-E5 archive. Requires numpy and pandas."""
import hashlib
import json
import sys
import zipfile
import numpy as np
import pandas as pd

def check(condition, message):
    if not condition:
        raise ValueError(message)

with zipfile.ZipFile(sys.argv[1]) as z:
    check(z.testzip() is None, "ZIP CRC")
    manifest = json.load(z.open("manifest.json"))
    check(len(manifest["file_hashes"]) == 10, "manifest size")
    for name, digest in manifest["file_hashes"].items():
        check(hashlib.sha256(z.read(name)).hexdigest() == digest, name)
    frames = pd.read_csv(z.open("frame_timings.csv"))
    jobs = pd.read_csv(z.open("job_metrics.csv"))
    blocks = pd.read_csv(z.open("matched_blocks.csv"))
    macro = pd.read_csv(z.open("macro_metrics.csv"))
    plan = pd.DataFrame(json.load(z.open("job_plan.json")))
    gates = pd.read_csv(z.open("development_gates.csv"))
check(len(gates) == 20 and gates.passed.all(), "development gates")
check(len(jobs) == 96 and len(frames) == 9600, "population")
check(jobs[plan.columns].sort_values("key").reset_index(drop=True).equals(plan.sort_values("key").reset_index(drop=True)), "plan")
check(not frames.duplicated(["key", "frame"]).any(), "duplicate")
check(set(frames.key) == set(jobs.key), "frame keys")
for key, group in frames.groupby("key"):
    row = jobs.set_index("key").loc[key]
    check(set(group.frame) == set(range(1, 101)), key)
    check(group.fp32_calls.sum() == row.fp32_calls == row.budget, key + " FP32")
    check(group.fp16_calls.sum() == row.fp16_calls == (0 if row.method == "FP32" else 100), key + " FP16")
    check(group.verified.sum() == row.budget, key + " quota")
    expected = [group.total_ms.mean(), *group.total_ms.quantile([.5, .95, .99]), 1000 / group.total_ms.mean()]
    observed = row[["mean_ms", "p50_ms", "p95_ms", "p99_ms", "service_fps"]].astype(float)
    check(np.allclose(expected, observed), key + " timing")
    check(np.allclose(group.total_ms, group[["primary_ms", "selection_ms", "extra_fp32_ms", "dispatch_ms", "tracker_ms"]].sum(axis=1)), key + " components")
check(frames.fp16_calls.sum() == 8400 and frames.fp32_calls.sum() == 2640, "call totals")
cols = list(blocks.columns[4:])
keys = ["window", "baseline", "repeat", "method"]
recomputed = jobs.groupby(keys)[cols].mean().reset_index()
check(np.allclose(recomputed[cols], blocks.sort_values(keys)[cols]), "block aggregates")
check(np.allclose(recomputed.groupby("method")[cols].mean(), macro.set_index("method").sort_index()[cols]), "macro aggregates")
stability = jobs.groupby(["window", "baseline", "method", "seed"])[["output_sha256", "schedule_sha256"]].nunique()
check(len(stability) == 32 and (stability == 1).all().all(), "repeat hash consistency")
print("PASS: 96 jobs, 9600 frame records, 11040 timed calls, 72 blocks, six macro rows.")
print(macro.to_string(index=False))
