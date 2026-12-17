"""Gate 2b: on official models, how much of each model is joined into one piece by connectors alone."""
import collections, pathlib, sys, time, json
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.snap import Connectors
from brickcad.connect import find_joints, components

lib = Library(); C = Connectors(lib)
pat = sys.argv[1] if len(sys.argv) > 1 else "*.*"
files = sorted(pathlib.Path("corpus/omr").glob(pat))
iso = collections.Counter(); titles = {}
kinds = collections.Counter()
rows = []
t0 = time.time()
for p in files:
    t = time.time()
    d = Document.load(lib, p)
    inst = d.instances()
    parts = [k for k, i in enumerate(inst) if i.role == "part"]
    joints, w = find_joints(inst, C, d.scope, skip=lambda i: i.role != "part")
    good = [(j.a, j.b) for j in joints if j.kind not in ("clash", "align")]
    for j in joints:
        kinds[j.kind] += 1
    comps = components(len(inst), good, parts)
    deg = collections.Counter()
    for a, b in good:
        deg[a] += 1; deg[b] += 1
    for k in parts:
        if deg[k] == 0:
            iso[inst[k].part] += 1
            f = d.scope.file(inst[k].part); titles[inst[k].part] = f.title if f else "?"
    n = len(parts)
    big = len(comps[0]) if comps else 0
    rows.append(dict(file=p.name, parts=n, comps=len(comps), largest=big / max(n, 1),
                     isolated=sum(1 for k in parts if deg[k] == 0), clash=sum(1 for j in joints if j.kind == "clash"),
                     secs=round(time.time() - t, 2)))
tot = sum(r["parts"] for r in rows)
print(f"{len(rows)} models, {tot} parts, {time.time()-t0:.0f}s; joint kinds {dict(kinds)}")
print("isolated parts:", sum(r["isolated"] for r in rows), f"({100*sum(r['isolated'] for r in rows)/tot:.1f}%)")
print("median largest component share:", sorted(r["largest"] for r in rows)[len(rows)//2])
print("models with clash joints:", sum(1 for r in rows if r["clash"]), "total", sum(r["clash"] for r in rows))
slow = sorted(rows, key=lambda r: -r["secs"])[:3]
print("slowest:", [(r["file"], r["parts"], r["secs"]) for r in slow])
print("most isolated parts:")
for k, v in iso.most_common(45):
    print(f"{v:6d} {k:28s} {titles[k][:60]}")
json.dump(rows, open("corpus/connect_rows.json", "w"), indent=0)
