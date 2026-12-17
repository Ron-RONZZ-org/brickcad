"""Gate 4: replay official models in build order using only the placer.

Every model file of a document (main model and each submodel) is rebuilt in its own frame: each
reference in it (a part, or a submodel attached as one rigid item) is an item; the assembly is what
came before it in that file. For items that join the assembly in the official model, we ask the placer
for seats on the parts the item really touches, and record whether the official pose is among them,
its rank, and the time taken.

usage: replay.py GLOB [max_items_per_model] [--free]   (--free: no target hint, only a 60 LDU region)
"""
import collections, copy, glob, json, sys, time
import numpy as np
from brickcad.ldraw import Library, MAIN
from brickcad.document import Document, Instance
from brickcad.analysis import Analyzer
from brickcad.connect import find_joints, STRICT, LOOSE
from brickcad.place import Placer


def item_instances(doc, ref, model_name):
    if doc.is_part(ref.name):
        f = doc.scope.file(ref.name)
        from brickcad.ldraw import role
        ro = role(ref.name, f, doc.lib)
        return [Instance(ref.name, ref.color, np.eye(4), ((model_name, 0),), 0, ref.line, ro in ("flex", "decor"), ro)]
    out = doc.instances(ref.name)
    for i in out:
        if i.color == MAIN:
            i.color = ref.color
    return out


def cloud(insts, M, an, scope):
    pts = []
    for ins in insts:
        f = scope.flat(ins.part)
        if f is None or not len(f.tris):
            continue
        p = f.tris.reshape(-1, 3)
        lo, hi = p.min(0), p.max(0)
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        mm = M @ ins.m
        pts.append(c @ mm[:3, :3].T + mm[:3, 3])
        for cc in an.cdb.of(ins.part, scope):
            for q in (cc.origin, cc.origin + cc.axis * 4):
                pts.append((mm[:3, :3] @ q + mm[:3, 3])[None])
    return np.vstack(pts) if pts else np.zeros((0, 3))


def same_pose(a, b, tol):
    if len(a) != len(b) or not len(a):
        return False
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return d.min(1).max() <= tol and d.min(0).max() <= tol


TOPK = 50


def main():
    pat = sys.argv[1]
    cap = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 10 ** 9
    free = "--free" in sys.argv
    lib = Library(); an = Analyzer(lib)
    stats = collections.Counter(); ranks = []; times = []; fails = []; ties = []
    t00 = time.time()
    for path in sorted(glob.glob(pat)):
        doc = Document.load(lib, path)
        pl = Placer(an, doc.scope)
        n_model = 0
        for mname in [doc.main] + [s for s in doc.submodels() if s != doc.main]:
            f = doc.scope.file(mname)
            if f is None:
                continue
            assembly = []
            for ref in f.refs:
                if n_model >= cap:
                    break
                items = item_instances(doc, ref, mname)
                placed = []
                for ins in items:
                    c = copy.copy(ins); c.m = ref.m @ ins.m; placed.append(c)
                solid = [i for i in items if i.role in ("part", "chain")]
                if not solid or not assembly:
                    assembly += placed
                    continue
                # which assembly parts does it really join?
                allinst = assembly + placed
                js, _ = find_joints(allinst, an.cdb, doc.scope, skip=lambda i: i.role not in ("part", "chain"), tol=STRICT)
                nA = len(assembly)
                nbrs = {j.a if j.a < nA else j.b for j in js if (j.a < nA) != (j.b < nA)}
                if not nbrs:
                    js2, _ = find_joints(allinst, an.cdb, doc.scope, skip=lambda i: i.role not in ("part", "chain"), tol=LOOSE)
                    stats["loose_only" if any((j.a < nA) != (j.b < nA) for j in js2) else "no_joint"] += 1
                    assembly += placed
                    continue
                n_model += 1
                stats["items"] += 1
                t = time.time()
                kw = dict(near=ref.m[:3, 3], within=60) if free else dict(targets=nbrs)
                allseats = pl.seats(items, assembly, check_collisions=False, limit=10 ** 6, max_poses=20000, **kw)
                seats = pl.filter_collisions(items, assembly, allseats, TOPK)
                dt = time.time() - t
                times.append(dt)
                truth = cloud(items, ref.m, an, doc.scope)
                rank = None
                in_all = None
                for tol in (0.6, 2.0):
                    for k, st in enumerate(allseats):
                        if same_pose(cloud(items, st.m, an, doc.scope), truth, tol):
                            in_all = k
                            break
                    if in_all is not None:
                        if tol > 1:
                            stats["near"] += 1
                        break
                if in_all is not None:
                    stats["enumerated"] += 1
                    for k, st in enumerate(seats):
                        if st is allseats[in_all]:
                            rank = k + 1
                            break
                    if rank is None:
                        stats["beyond_top"] += 1
                        if allseats[in_all].collisions:
                            stats["truth_collides"] += 1
                if rank is None:
                    stats["miss"] += 1
                    fails.append((path.split("/")[-1], mname, ref.line, ref.name, len(seats), round(dt, 2)))
                else:
                    stats["found"] += 1
                    sc = seats[rank - 1].score
                    ranks.append(rank)
                    ties.append(sum(1 for q in seats if q.score >= sc))
                assembly += placed
        print(f"{path.split('/')[-1]}: {dict(stats)}", flush=True)
    r = np.array(ranks) if ranks else np.zeros(1)
    print(f"enumerated (official pose among all candidates): {stats['enumerated']}/{stats['items']}; "
          f"not in top {TOPK} collision-free: {stats['beyond_top']} (official pose itself collides: {stats['truth_collides']})")
    print(f"\n{time.time()-t00:.0f}s items {stats['items']} found {stats['found']} "
          f"({100*stats['found']/max(stats['items'],1):.1f}%), near-only {stats['near']}, miss {stats['miss']}, "
          f"no joint {stats['no_joint']}, loose-only {stats['loose_only']}")
    print(f"rank: top1 {np.mean(r==1):.2f} top3 {np.mean(r<=3):.2f} top10 {np.mean(r<=10):.2f} median {np.median(r)}")
    tq = np.array(ties) if ties else np.zeros(1)
    print(f"seats scoring >= the official one: median {np.median(tq)}, 1 (unique best) in {np.mean(tq==1):.2f}")
    tt = np.array(times)
    print(f"time per query: median {np.median(tt):.2f}s p90 {np.percentile(tt,90):.2f}s max {tt.max():.2f}s")
    json.dump(fails, open("corpus/replay_fails.json", "w"), indent=0)
    for f_ in fails[:25]:
        print("  miss", f_)


if __name__ == "__main__":
    main()
