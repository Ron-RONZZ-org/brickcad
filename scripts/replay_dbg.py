"""Debug one replay item through the Session: replay_dbg.py FILE MODEL ITEMNAME [nth]"""
import copy, sys, time, numpy as np
sys.path.insert(0, "scripts")
from gates import _cloud, _same  # noqa
from brickcad.ldraw import Library, norm_name
from brickcad.analysis import Analyzer
from brickcad.session import Session
from brickcad.connect import find_joints, STRICT
lib = Library(); an = Analyzer(lib)
f, mname, item = sys.argv[1], norm_name(sys.argv[2]), norm_name(sys.argv[3]); nth = int(sys.argv[4]) if len(sys.argv) > 4 else 0
s = Session.open(f, lib=lib, analyzer=an)
mdl = s.models[mname]; truth = list(mdl.refs); mdl.refs = []; s._doc_cache = None
seen = 0
for r in truth:
    if r.name == item:
        if seen == nth:
            asm, owners = s._instances_of(mname)
            it = s._item(r.name, r.color); placed = []
            for ins in it:
                c = copy.copy(ins); c.m = r.m @ ins.m; placed.append(c)
            allinst = asm + placed; nA = len(asm)
            js, _ = find_joints(allinst, an.cdb, s.doc().scope, skip=lambda i: i.role not in ("part", "chain"), tol=STRICT)
            js = [j for j in js if (j.a < nA) != (j.b < nA)]
            print("true joints:", [(owners[j.a if j.a < nA else j.b], allinst[j.b if j.a < nA else j.a].part, j.kind, round(j.engage, 1)) for j in js])
            nb = sorted({owners[j.a if j.a < nA else j.b].split(".")[0] for j in js})
            t = time.time()
            ss = s.seats(r.name, onto=nb, color=r.color, model=mname, limit=10 ** 6, collisions=False)
            print(f"{len(ss)} seats {time.time()-t:.1f}s; members total {sum(len(q.members) for q in ss)}")
            tc = _cloud(s, r.name, r.color, r.m)
            best = (1e9, None)
            for k, q in enumerate(ss):
                cands = [m_ for _, _, m_ in (q.members or [(0, 0, q)])]
                if getattr(q, "free_spin", False) or getattr(q, "free_slide", False) or getattr(q, "ball", None) is not None:
                    cands.append(q.closest_to(r.m))
                for m_ in cands:
                    c = _cloud(s, r.name, r.color, m_.m)
                    if len(c) == len(tc):
                        dd = np.linalg.norm(c[:, None] - tc[None], axis=2).min(1).max()
                        if dd < best[0]: best = (dd, k, m_)
            print("closest:", round(best[0], 2), "seat", best[1], best[2].joints[:6] if best[2] else None)
            if best[2] is not None:
                print("truth t", np.round(r.m[:3, 3], 2), "R", np.round(r.m[:3, :3], 3).tolist())
                print("best  t", np.round(best[2].m[:3, 3], 2), "R", np.round(best[2].m[:3, :3], 3).tolist())
            break
        seen += 1
    s.add(r.name, r.color, m=r.m, model=mname, step=r.step)
