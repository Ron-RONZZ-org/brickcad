"""Gate 3 (other direction): perturb parts of official models; each perturbation should be flagged.

Flagged = a new collision involving the moved part, or the part loses joints / becomes isolated.
"""
import copy, glob, json, random, sys, time, collections
import numpy as np
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer

MUT = {"plate_up": (0, -8, 0), "sink1": (0, 1, 0), "half_x": (10, 0, 0), "half_z": (0, 0, 10),
       "hole_x": (20, 0, 0), "sink_half": (0, 0.5, 0)}
lib = Library(); an = Analyzer(lib)
files = sorted(glob.glob(sys.argv[1])); random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
per_model = int(sys.argv[2]) if len(sys.argv) > 2 else 10
res = collections.defaultdict(lambda: [0, 0]); missed = []
t0 = time.time()
for path in files:
    d = Document.load(lib, path); inst = d.instances()
    base = an.check(inst, d.scope, depth=False)
    jcount = collections.Counter()
    for j in base.joints:
        jcount[j.a] += 1; jcount[j.b] += 1
    cands = [k for k, i in enumerate(inst) if i.role == "part" and jcount[k] > 0]
    for k in random.sample(cands, min(per_model, len(cands))):
        before = {(c.a, c.b) for c in base.collisions if k in (c.a, c.b)}
        for name, off in MUT.items():
            mi = list(inst)
            ii = copy.copy(inst[k]); ii.m = inst[k].m.copy()
            ii.m[:3, 3] = inst[k].m[:3, 3] + inst[k].m[:3, :3] @ np.array(off, float)
            mi[k] = ii
            r = an.check(mi, d.scope, depth=True, subset={k})
            newc = [c for c in r.collisions if (c.a, c.b) not in before and k in (c.a, c.b)]
            jk = sum(1 for j in r.joints if k in (j.a, j.b))
            flagged = bool(newc) or jk < jcount[k]
            res[name][0] += flagged; res[name][1] += 1
            if not flagged:
                missed.append((path.split("/")[-1], name, inst[k].part, inst[k].line, jcount[k], jk))
print(f"{time.time()-t0:.0f}s")
for name, (f, n) in res.items():
    print(f"{name:10s} flagged {f}/{n} ({100*f/max(n,1):.0f}%)")
for m in missed[:40]:
    print("  missed", m)
json.dump(missed, open("corpus/mutations_missed.json", "w"))
