"""Show connectors of one part, and for one model the near connectors of its isolated instances."""
import sys, collections, numpy as np
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.snap import Connectors
from brickcad.connect import world_connectors, candidate_pairs, test_pair
lib = Library(); C = Connectors(lib)
part = sys.argv[1]
for c in C.of(part):
    print("  ", c.describe(), np.round(c.origin, 2), np.round(c.axis, 2), "caps", c.capA, c.capB, "center", c.center, "slide", c.slide, "src", c.src)
if len(sys.argv) > 2:
    d = Document.load(lib, sys.argv[2]); inst = d.instances()
    w = world_connectors(inst, C, d.scope, skip=lambda i: i.role != "part")
    targets = [k for k, i in enumerate(inst) if i.part == part][:3]
    from scipy.spatial import cKDTree
    tree = cKDTree(w.O)
    for t in targets:
        mine = np.where(w.inst == t)[0]
        print("instance", t, "line", inst[t].line, inst[t].model)
        for i in mine:
            near = tree.query_ball_point(w.O[i], 12)
            for j in near:
                if w.inst[j] == t: continue
                jt = test_pair(w, i, j)
                ci, cj = w.conns[i], w.conns[j]
                d_ = w.O[j]-w.O[i]; lat = np.linalg.norm(d_ - w.A[i]*(d_@w.A[i]))
                print(f"   c{w.idx[i]} {ci.describe():34s} vs {inst[w.inst[j]].part:12s} c{w.idx[j]} {cj.describe():34s} dot={w.A[i]@w.A[j]:+.2f} lat={lat:.2f} ax={d_@w.A[i]:+.1f} -> {jt.kind if jt else None} {round(jt.engage,1) if jt else ''} {round(jt.clash,1) if jt else ''}")
