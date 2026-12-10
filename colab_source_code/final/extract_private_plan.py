"""Extract a pinned evaluation plan from an authorized original E3 script, without executing it.
Run privately. Do not publish the output.
"""
import argparse
import ast
import base64
import hashlib
import zlib
from pathlib import Path

SPECS = {
    "E3A": ("PLAN_B64", "b6fd462f53ea4b88b5eeab6da13d988ce6b07f32df57ce8505bef1bab4c28c00"),
    "E3B": ("PACKED_PLAN", "981222b5ad52187dc336cae18c7f7e374a8c11c8ebbd10138a4491db1ec5cb03"),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SPECS)
    parser.add_argument("original", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    name, digest = SPECS[args.stage]
    tree = ast.parse(args.original.read_text(encoding="utf-8"))
    matches = [node.value for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
    if len(matches) != 1:
        raise ValueError("Expected exactly one original plan constant")
    encoded = ast.literal_eval(matches[0])
    if not isinstance(encoded, str):
        raise ValueError("Original plan must be a string")
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Pinned plan hash mismatch")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dest = args.output_dir / f"PresenceIQ_FINAL_{args.stage}_private_plan.b64"
    with dest.open("x", encoding="ascii") as out:
        out.write(encoded)
    print("Verified pinned plan saved privately:", dest)

if __name__ == "__main__":
    main()
