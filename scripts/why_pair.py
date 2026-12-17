"""Why does a pair collide? python scripts/why_pair.py FILE LINE_A LINE_B"""
import sys, numpy as np
sys.path.insert(0, "src")
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
from brickcad.collide import Collider
from brickcad.connect import find_joints, world_connectors, test_pair, LOOSE
lib = Library(); an = Analyzer(lib)
d = Document.load(lib, sys.argv[1]); inst = d.instances()
la, lb = int(sys.argv[2]), int(sys.argv[3])
A = [k for k, i in enumerate(inst) if i.line == la]; B = [k for k, i in enumerate(inst) if i.line == lb]
joints, w = find_joints(inst, an.cdb, d.scope, skip=lambda i: i.role not in ("part", "chain"))
col = Collider(lambda ins: d.scope.flat(ins.part), an.cache)
for a in A:
    for b in B:
        if np.linalg.norm(inst[a].m[:3, 3] - inst[b].m[:3, 3]) > 200: continue
        js = [j for j in joints if {j.a, j.b} == {a, b}]
        print(f"#{a} {inst[a].part} #{b} {inst[b].part}: joints", [(j.kind, round(j.engage, 1), round(j.err, 2), j.exact) for j in js])
        hit = col.test(inst[a], inst[b], an._key(d.scope, inst[a].part), an._key(d.scope, inst[b].part), max_contacts=4000)
        if not hit: print("   no contact"); continue
        regs = [j.region() for j in js if j.exact]
        out = [p for p in hit if not any(r.contains(p) for r in regs)]
        print(f"   contacts {len(hit)}, outside exact regions {len(out)}")
        for p in out[:3]:
            for j in js:
                v = p - j.point; s = v @ j.axis; rad = np.linalg.norm(v - s * j.axis)
                print(f"     pt s={s:.1f} rad={rad:.1f} vs region [{j.lo:.1f},{j.hi:.1f}] r{j.r:.1f}")
        # near connector pairs that did not join
        ia = np.where(w.inst == a)[0]; ib = np.where(w.inst == b)[0]
        for i in ia:
            for k in ib:
                dd = w.O[k] - w.O[i]
                if np.linalg.norm(dd) > 30: continue
                lat = np.linalg.norm(dd - w.A[i] * (dd @ w.A[i]))
                print(f"     c{w.idx[i]} {w.conns[i].describe()} ~ c{w.idx[k]} {w.conns[k].describe()} dot={w.A[i]@w.A[k]:+.2f} lat={lat:.2f} ax={dd@w.A[i]:+.1f} -> {test_pair(w, i, k, tol=LOOSE)}"[:260])
