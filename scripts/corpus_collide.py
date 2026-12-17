"""Gate 3: collisions reported on official models (each should be explainable)."""
import collections, glob, json, sys, time
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
lib = Library(); an = Analyzer(lib)
pairs = collections.Counter(); ex = {}; rows = []
t0 = time.time()
for path in sorted(glob.glob(sys.argv[1])):
    t = time.time()
    d = Document.load(lib, path); inst = d.instances()
    r = an.check(inst, d.scope)
    for c in r.collisions:
        a, b = sorted([inst[c.a].part, inst[c.b].part])
        pairs[(a, b)] += 1
        ex.setdefault((a, b), []).append((path.split("/")[-1], inst[c.a].line, inst[c.b].line, c.depth, c.contacts, c.excused))
    rows.append((path.split("/")[-1], len(inst), len(r.collisions), round(time.time() - t, 1), r.timings))
print(f"{len(rows)} models {time.time()-t0:.0f}s; with collisions {sum(1 for r in rows if r[2])}; total {sum(r[2] for r in rows)}")
print("slowest", sorted(rows, key=lambda r: -r[3])[:3])
depths = collections.Counter(x[3] for v in ex.values() for x in v)
print("depth histogram", sorted(depths.items()))
for k, v in pairs.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 40):
    t = [lib.file(p).title[:28] if lib.file(p) else p for p in k]
    print(v, k, t, ex[k][0])
