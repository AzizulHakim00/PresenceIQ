"""Static archive checks. No inference, external dependencies or writes."""
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def git_hash(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    manifest = json.loads((ROOT / "source_manifest.json").read_text())
    for item in manifest["sources"]:
        py = (ROOT / item["python"]).read_bytes()
        nb = (ROOT / item["notebook"]).read_bytes()
        require(git_hash(py) == item["python_git_blob_sha1"], item["python"])
        require(git_hash(nb) == item["notebook_git_blob_sha1"], item["notebook"])
        ast.parse(py.decode("utf-8"), filename=item["python"])
        cells = json.loads(nb)["cells"]
        require(len(cells) == 1 and cells[0]["cell_type"] == "code", item["notebook"])
        require(cells[0]["outputs"] == [] and cells[0]["execution_count"] is None, "Notebook outputs")
        require("".join(cells[0]["source"]).encode() == py, "Source mismatch")
    require(len(manifest["sources"]) == manifest["source_pairs"] == 60, "Source count")
    raw = (ROOT / "annotations/001_W01/PresenceIQ_001_W01_complete_candidate_1-100.json").read_bytes()
    summary = json.loads((ROOT / "annotations/audit_summary.json").read_text())["windows"][0]
    require(hashlib.sha256(raw).hexdigest() == summary["review_sha256"], "Review SHA-256")
    review = json.loads(raw)
    require(review["schema"] == "presenceiq-d1-review-v1" and review["package_id"] == summary["package_id"], "Package identity")
    require(len(review["frames"]) == 100, "Frame count")
    vis = Counter()
    ids = set()
    unknown = []
    for i, frame in enumerate(review["frames"], 1):
        require(frame["index"] == i and frame["source_frame"] == 10821 + 3*(i-1), "Frame mapping")
        require(frame["status"] == "reviewed" and frame["review"]["checks"] == [True]*3 and frame["revision"] == frame["review"]["revision"], "Review record")
        require(re.fullmatch(r"[A-Za-z0-9_-]{1,32}", frame["review"]["reviewer"]), "Reviewer code")
        require(len({b["id"] for b in frame["boxes"]}) == len(frame["boxes"]), "Duplicate ID")
        for b in frame["boxes"]:
            require(type(b["id"]) is int and b["id"] > 0, "Invalid ID")
            require(0 <= b["x1"] < b["x2"] <= 1920 and 0 <= b["y1"] < b["y2"] <= 1080, "Box geometry")
            require(b["visibility"] in (None, .25, .5, .75, 1), "Visibility")
            ids.add(b["id"])
            vis[b["visibility"]] += 1
            if b["visibility"] is None:
                unknown.append([i, b["id"]])
    require(vis == Counter({.25: 1400, .5: 704, .75: 215, None: 3}), "Visibility counts")
    require(len(ids) == 24 and unknown == summary["unknown_visibility"], "IDs or unknown visibility")
    print(f"PASS: {len(manifest['sources'])} source pairs; 100 reviewed frames; {sum(vis.values())} candidate boxes; 3 unknown visibility labels.")

if __name__ == "__main__":
    main()
