"""Debug one replay item: python scripts/replay_one.py FILE MODELNAME LINE"""
import copy, sys, time, numpy as np
sys.path.insert(0, "scripts")
from replay import item_instances, cloud, same_pose
from brickcad.ldraw import Library, norm_name
from brickcad.document import Document
from brickcad.analysis import Analyzer
from brickcad.connect import find_joints, STRICT
from brickcad.place import Placer
lib = Library(); an = Analyzer(lib)
doc = Document.load(lib, sys.argv[1]); mname = norm_name(sys.argv[2]); line = int(sys.argv[3])
pl = Placer(an, doc.scope)
f = doc.scope.file(mname); assembly = []
for ref in f.refs:
    items = item_instances(doc, ref, mname)
    placed = []
    for ins in items:
        c = copy.copy(ins); c.m = ref.m @ ins.m; placed.append(c)
    if ref.line == line:
        allinst = assembly + placed; nA = len(assembly)
        js, _ = find_joints(allinst, an.cdb, doc.scope, skip=lambda i: i.role not in ("part", "chain"), tol=STRICT)
        js = [j for j in js if (j.a < nA) != (j.b < nA)]
        print("true joints:", [(allinst[j.a].part, allinst[j.b].part, j.kind, j.engage) for j in js])
        nbrs = {j.a if j.a < nA else j.b for j in js}
        t = time.time()
        seats = pl.seats(items, assembly, targets=nbrs, limit=500, check_collisions=False)
        print(f"{len(seats)} seats (no collision check) {time.time()-t:.2f}s")
        truth = cloud(items, ref.m, an, doc.scope)
        best = None
        for k, st in enumerate(seats):
            c = cloud(items, st.m, an, doc.scope)
            d = np.linalg.norm(c[:, None] - truth[None], axis=2).min(1).max()
            if best is None or d < best[0]: best = (d, k, st)
        print("closest candidate: dist", round(best[0], 2), "rank", best[1], "joints", best[2].joints[:6])
        print("truth R", np.round(ref.m[:3, :3], 3).tolist(), "t", np.round(ref.m[:3, 3], 2))
        print("best  R", np.round(best[2].m[:3, :3], 3).tolist(), "t", np.round(best[2].m[:3, 3], 2))
        pl._collide(items, assembly, best[2]); print("best collisions", best[2].collisions)
        ts = __import__("brickcad.place", fromlist=["Seat"]).Seat(ref.m, [], 0, [], ())
        pl._collide(items, assembly, ts); print("truth collisions", ts.collisions)
        ev = pl._evaluate(items, pl._wc(items), pl._wc(assembly), None, ref.m, ()) if False else None
        break
    assembly += placed
