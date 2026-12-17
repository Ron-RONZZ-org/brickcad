"""Gate 1: every corpus model loads; list parts we cannot resolve."""
import collections, sys, time, pathlib, json
from brickcad.ldraw import Library
from brickcad.document import Document

lib = Library()
files = sorted(pathlib.Path("corpus/omr").glob("*.*"))
miss_total = collections.Counter()
rows = []
t0 = time.time()
for p in files:
    t = time.time()
    try:
        d = Document.load(lib, p)
        inst = d.instances()
        nflat = 0
        for i in inst:
            if d.scope.flat(i.part) is None:
                d.missing[i.part] = d.missing.get(i.part, 0) + 1
        rows.append((p.name, len(inst), len(d.missing), round(time.time() - t, 2)))
        for k, v in d.missing.items():
            miss_total[k] += v
    except Exception as e:
        rows.append((p.name, -1, repr(e), 0))
print("files", len(files), "time", round(time.time() - t0, 1))
bad = [r for r in rows if r[1] <= 0 or r[2]]
print("with problems", len(bad))
for r in bad[:30]:
    print(" ", r)
print("missing names", miss_total.most_common(30))
print("parts total", sum(r[1] for r in rows if r[1] > 0), "max", max(rows, key=lambda r: r[1]))
