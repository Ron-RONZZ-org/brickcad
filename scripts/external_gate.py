"""Robustness gate for non-official models (MOCs, community files): load, check and round trip without
crashing; unresolved names; time. Not a false-positive gate (MOCs have real errors).

usage: python -I scripts/external_gate.py 'corpus/external/datsville/**/*.ldr' [max_parts_for_check]
"""
import collections, glob, json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
from roundtrip import check as roundtrip

lib = Library(); an = Analyzer(lib)
files = sorted(set(glob.glob(sys.argv[1], recursive=True)))
cap = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
st = collections.Counter(); missing = collections.Counter(); crashes = []; slow = []; rt = []
t0 = time.time()
for f in files:
    try:
        t = time.time()
        d = Document.load(lib, f)
        inst = d.instances()
        for k, v in d.missing.items():
            missing[k] += v
        st["files"] += 1
        st["instances"] += len(inst)
        if not inst:
            st["empty"] += 1
            continue
        if len(inst) <= cap:
            r = an.check(inst, d.scope, depth=False)
            st["checked"] += 1
            st["collisions"] += sum(1 for c in r.collisions if c.kind == "collision")
            st["isolated"] += len(r.isolated)
            st["parts_checked"] += len(inst)
        dt = time.time() - t
        slow.append((round(dt, 1), len(inst), f))
        p = roundtrip(f, lib, an)
        if p:
            rt.append(f"{f}: {p[0]}")
    except Exception as e:
        crashes.append(f"{f}: {traceback.format_exc().splitlines()[-1][:200]}")
print(json.dumps(dict(stats=st, secs=round(time.time() - t0), crashes=len(crashes), roundtrip_problems=len(rt),
                      missing_names=len(missing)), indent=1))
print("crashes:", *crashes[:15], sep="\n  ")
print("roundtrip:", *rt[:10], sep="\n  ")
print("missing:", missing.most_common(20))
print("slowest:", sorted(slow, reverse=True)[:5])
