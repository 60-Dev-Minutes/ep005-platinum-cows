"""Mac side: checks ep005-results.zip from the other computer and puts its files in place. Never replaces a file that is already here and different.

    .venv/bin/python windows/take_back.py ~/ep005-results.zip          look first
    .venv/bin/python windows/take_back.py ~/ep005-results.zip put      then copy
"""
from __future__ import annotations
import hashlib, json, os, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; NAMES = {"runs/gpu_ledger.jsonl": "runs/gpu_ledger_pc.jsonl", "windows/log.txt": "runs/v2/pc_log.txt", "windows/times.json": "runs/v2/pc_times.json", "windows/check.json": "reports/pc_check.json"}


def main(f, put=False):
    with zipfile.ZipFile(f) as z:
        R = json.loads(z.read("results.json")); S = R["files"]; there = set(z.namelist()) - {"results.json"}; assert there == set(S), f"list and contents differ: {sorted(there ^ set(S))[:5]}"
        assert not [n for n in S if n.startswith(("/", "\\")) or ".." in n or ":" in n or not n.startswith(("runs/", "reports/v2_", "windows/"))], "unexpected paths"
        new, same, clash = [], [], []
        for n, h in S.items():
            b = z.read(n); assert hashlib.sha256(b).hexdigest() == h, f"damaged on the way: {n}"; p = ROOT / NAMES.get(n, n)
            if p.exists(): (same if hashlib.sha256(p.read_bytes()).hexdigest() == h else clash).append(n); continue
            new.append(n)
            if put: p.parent.mkdir(parents=True, exist_ok=True); q = p.with_name(p.name + ".part"); q.write_bytes(b); os.replace(q, p)
    print(f"made {R['made']}; {len(S)} files, all checksums right; {len(new)} new{' and now in place' if put else ''}, {len(same)} already here, {len(clash)} here but different: {clash[:5]}"); print("finished there:", len(R["finished"]), "steps; missing:", R["missing"]); return 1 if clash else 0


if __name__ == "__main__": sys.exit(main(sys.argv[1], sys.argv[2:] == ["put"]))
