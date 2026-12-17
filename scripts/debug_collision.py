import sys, numpy as np
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
from brickcad.collide import Collider
from brickcad.connect import find_joints
lib = Library(); an = Analyzer(lib)
path, la, lb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = Document.load(lib, path); inst = d.instances()
A = [k for k, i in enumerate(inst) if i.line == la]; B = [k for k, i in enumerate(inst) if i.line == lb]
joints, _ = find_joints(inst, an.cdb, d.scope, skip=lambda i: i.role != "part")
col = Collider(lambda ins: d.scope.flat(ins.part), an.cache)
for a in A:
    for b in B:
        js = [j for j in joints if {j.a, j.b} == {a, b}]
        hit = col.test(inst[a], inst[b], inst[a].part, inst[b].part, max_contacts=4000)
        print(inst[a].part, inst[b].part, "joints", [(j.kind, round(j.lo,1), round(j.hi,1), round(j.r,1)) for j in js], "contacts", hit and len(hit))
        if not hit: continue
        regs = [j.region() for j in js]
        for pa in hit:
            if any(r.contains(pa) for r in regs): continue
            for r in regs:
                for p in (pa,):
                    v = p - r.p; s = v @ r.d; rad = np.linalg.norm(v - s * r.d)
                    print(f"   outside: s={s:.2f} rad={rad:.2f} region s[{r.lo:.1f},{r.hi:.1f}] r{r.r:.1f}")
