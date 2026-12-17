"""Replay the quick-tier models (as gates.py replay) and, where the official pose is in the top 20 but makes
fewer joints than seat 0, show what seat 0 joins in addition. Read-only."""
import sys, copy, collections
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np
from brickcad.ldraw import Library
from brickcad.analysis import Analyzer
from brickcad.session import Session
from brickcad.connect import find_joints, STRICT
from gates import _cloud, _same, REPLAY_QUICK

lib = Library(); an = Analyzer(lib)
extra = collections.Counter(); rows = []
for name in REPLAY_QUICK:
    f = f"corpus/omr/{name}.mpd"
    base = Session.open(f, lib=lib, analyzer=an)
    n_items = 0
    for mname in [base.main] + [m for m in base.models if m != base.main]:
        if n_items >= 30:
            break
        s = Session.open(f, lib=lib, analyzer=an)
        mdl = s.models[mname]; truth = list(mdl.refs); mdl.refs = []; s._doc_cache = None
        for r in truth:
            if n_items >= 30:
                break
            if mdl.refs and (s.doc().is_part(r.name) or r.name in s.models):
                asm, owners = s._instances_of(mname)
                item = s._item(r.name, r.color)
                placed = []
                for ins in item:
                    c = copy.copy(ins); c.m = r.m @ ins.m; placed.append(c)
                js, _ = find_joints(asm + placed, an.cdb, s.doc().scope, skip=lambda i: i.role not in ("part", "chain"), tol=STRICT)
                nA = len(asm)
                nb = sorted({owners[j.a if j.a < nA else j.b].split(".")[0] for j in js if (j.a < nA) != (j.b < nA)})
                if nb:
                    n_items += 1
                    top = s.seats(r.name, onto=nb, color=r.color, model=mname, limit=20)
                    tc = _cloud(s, r.name, r.color, r.m)
                    k = None
                    for i, q in enumerate(top):
                        cands = [m_ for _, _, m_ in q.members] or [q]
                        if getattr(q, "free_spin", False) or getattr(q, "free_slide", False):
                            cands = cands + [q.closest_to(r.m)]
                        if any(_same(_cloud(s, r.name, r.color, m_.m), tc, 2.0) for m_ in cands):
                            k = i; break
                    if k is not None and len(top[k].joints) < len(top[0].joints):
                        a = collections.Counter((j["to"], j["kind"]) for j in top[0].joints)
                        b = collections.Counter((j["to"], j["kind"]) for j in top[k].joints)
                        diff = a - b
                        kinds = collections.Counter(kd for (_, kd) in diff.elements())
                        newparts = {t for (t, _) in diff} - {t for (t, _) in b}
                        extra.update(kinds)
                        rows.append((Path(f).name, r.name, k, len(top[0].joints), len(top[k].joints), dict(kinds),
                                     "extra parts" if newparts else "same parts"))
            s.add(r.name, r.color, m=r.m, model=mname, step=r.step)
for x in rows:
    print(*x, sep="\t")
print("extra joint kinds in seat 0:", dict(extra), "cases", len(rows),
      "with extra parts", sum(1 for x in rows if x[-1] == "extra parts"))
