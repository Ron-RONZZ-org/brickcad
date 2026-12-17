"""One runner for every gate; writes a JSON scoreboard and prints the change against the previous run.

    python -I scripts/gates.py quick          # fixed ~15 models, a few minutes
    python -I scripts/gates.py full           # the whole corpus (long)
    python -I scripts/gates.py quick --only replay,mutations

Gates
  load        every file loads; unresolved part names
  coverage    part instances with at least one connector
  joints      parts joined to nothing; approximate (non-exact) joints
  collisions  reported pairs, split into tight (< 0.5 LDU) and real; and on a fixed list of 20 models
  mutations   perturbed parts must be flagged (new collision or lost joint)
  replay      rebuild models through the Session API: is the official pose among the seats, how many
              distinct seats (seat groups) the agent must choose from, time per query
  roundtrip   open -> save -> reopen identical
  timing      open a 4000+ part model, seats, add, check
"""
from __future__ import annotations

import collections
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from brickcad.analysis import Analyzer  # noqa: E402
from brickcad.connect import STRICT, find_joints  # noqa: E402
from brickcad.document import Document  # noqa: E402
from brickcad.ldraw import Library  # noqa: E402
from brickcad.session import Session  # noqa: E402

QUICK = ["42004-1", "42021-1", "42034-1", "42102-1", "42116-1", "21303-1", "21307-1", "10124-1",
         "10036-1", "10013-1", "21034-1", "8865-1", "6020-1", "42043-1_Flatbed-Trailer", "10197-1"]
REPLAY_QUICK = ["42004-1", "21307-1", "10124-1", "42021-1"]
OFFICIAL_20 = json.loads((ROOT / "scripts" / "official_20.json").read_text())


def heldout(n=12, seed=2026):
    """A fixed sample of official models never used for tuning (not in the quick lists)."""
    omr = sorted(str(p) for p in (ROOT / "corpus" / "omr").glob("*.mpd"))
    skip = set(QUICK) | set(REPLAY_QUICK)
    pool = [f for f in omr if Path(f).stem not in skip]
    return random.Random(seed).sample(pool, n)


def files_for(tier):
    omr = ROOT / "corpus" / "omr"
    if tier == "quick":
        return [str(omr / f"{n}.mpd") for n in QUICK if (omr / f"{n}.mpd").exists()]
    if tier == "heldout":
        return heldout()
    return sorted(str(p) for p in omr.glob("*.*") if p.suffix.lower() in (".mpd", ".ldr"))


# ------------------------------------------------------------------ gates

def g_load_cov_joints_collisions(files, lib, an):
    out = collections.Counter()
    pair_types = collections.Counter()
    t0 = time.time()
    for f in files:
        try:
            d = Document.load(lib, f)
            inst = d.instances()
        except Exception:
            out["load_fail"] += 1
            continue
        out["files"] += 1
        out["missing"] += sum(d.missing.values())
        solid = [k for k, i in enumerate(inst) if i.role in ("part", "chain")]
        out["parts"] += len(solid)
        out["with_conn"] += sum(1 for k in solid if an.cdb.of(inst[k].part, d.scope))
        r = an.check(inst, d.scope)
        out["isolated"] += len(r.isolated)
        out["approx_joints"] += sum(1 for j in r.joints if not j.exact)
        out["joints"] += len(r.joints)
        for c in r.collisions:
            cls = {"collision": "real"}.get(c.kind, c.kind)
            out[f"coll_{cls}"] += 1
            if Path(f).name in OFFICIAL_20:
                out[f"official_20_{cls}"] += 1
            if c.kind == "collision":
                pair_types[tuple(sorted((inst[c.a].part, inst[c.b].part)))] += 1
                if c.note == "moved part turned":
                    out["coll_real_moved_turned"] += 1     # file made for a part's old orientation
        if Path(f).name in OFFICIAL_20:
            out["official_20_models"] += 1
    res = dict(out)
    res["coverage_pct"] = round(100 * out["with_conn"] / max(out["parts"], 1), 2)
    res["isolated_pct"] = round(100 * out["isolated"] / max(out["parts"], 1), 2)
    res["secs"] = round(time.time() - t0, 1)
    res["top_pairs"] = [f"{a}+{b}:{n}" for (a, b), n in pair_types.most_common(15)]
    return res


MUT = ["perp1", "perp1.5", "perp10", "perp20", "tilt5", "axial1", "axial8", "slide_into", "spin_into"]


def _perp(v):
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 0, 1.0])
    p = a - v * (a @ v)
    return p / np.linalg.norm(p)


def _mutate(m, kind, axis, point, slide):
    """Move a part relative to its main joint: across the joint axis, tilted, or along it (fixed joints)."""
    m = m.copy()
    q = _perp(axis)
    if kind.startswith("perp"):
        m[:3, 3] += q * float(kind[4:])
    elif kind == "tilt5":
        k = q
        th = np.radians(5)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        m[:3, :3] = R @ m[:3, :3]
        m[:3, 3] = R @ (m[:3, 3] - point) + point
    elif kind in ("slide_into", "spin_into"):
        return "search"
    elif kind.startswith("axial"):
        if slide:
            return None               # sliding along an axle or pin is a legal move
        m[:3, 3] += axis * float(kind[5:])
    return m


def g_mutations(files, lib, an, per_model=4, seed=7):
    rnd = random.Random(seed)
    res = collections.defaultdict(lambda: [0, 0])
    by_coll = collections.defaultdict(lambda: [0, 0])
    missed, coll_missed = [], []
    t0 = time.time()
    for f in files:
        d = Document.load(lib, f)
        inst = d.instances()
        if len(inst) > 2500:
            continue
        base = an.check(inst, d.scope, depth=False)
        jc = collections.Counter()
        first = {}
        for j in base.joints:
            if j.exact:
                jc[j.a] += 1; jc[j.b] += 1
                if j.axis is not None:
                    first.setdefault(j.a, j); first.setdefault(j.b, j)
        cands = [k for k, i in enumerate(inst) if i.role == "part" and k in first]
        for k in rnd.sample(cands, min(per_model, len(cands))):
            before = {(c.a, c.b) for c in base.collisions if k in (c.a, c.b)}
            j0 = first[k]
            ax = j0.axis / np.linalg.norm(j0.axis)

            def run(mm):
                mi = list(inst)
                ii = copy.copy(inst[k]); ii.m = mm
                mi[k] = ii
                r = an.check(mi, d.scope, depth=True, subset={k}, local=True)
                newc = [c for c in r.collisions if (c.a, c.b) not in before and k in (c.a, c.b)
                        and c.kind != "tight"]
                return r, newc

            for name in MUT:
                mm = _mutate(inst[k].m, name, ax, j0.point, j0.slide)
                if mm is None:
                    continue
                if isinstance(mm, str):
                    # keep the joint exact: slide along / turn about it until it meets something, then go on
                    mm = None
                    if name == "slide_into" and j0.slide:
                        for sgn in (1, -1):
                            for dist in range(2, 42, 2):
                                cand = inst[k].m.copy(); cand[:3, 3] += ax * sgn * dist
                                if run(cand)[1]:
                                    cand[:3, 3] += ax * sgn * 2.0
                                    mm = cand
                                    break
                            if mm is not None:
                                break
                    elif name == "spin_into" and j0.dof() == "revolute":
                        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                        for deg in range(10, 360, 10):
                            th = np.radians(deg)
                            R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
                            cand = inst[k].m.copy()
                            cand[:3, :3] = R @ cand[:3, :3]
                            cand[:3, 3] = R @ (cand[:3, 3] - j0.point) + j0.point
                            if run(cand)[1]:
                                th = np.radians(deg + 10)
                                R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
                                mm = inst[k].m.copy()
                                mm[:3, :3] = R @ mm[:3, :3]
                                mm[:3, 3] = R @ (mm[:3, 3] - j0.point) + j0.point
                                break
                    if mm is None:
                        continue          # it moves freely: nothing to detect
                r, newc = run(mm)
                jk = sum(1 for j in r.joints if k in (j.a, j.b) and j.exact)
                flagged = bool(newc) or jk < jc[k]
                res[name][0] += flagged; res[name][1] += 1
                by_coll[name][0] += bool(newc); by_coll[name][1] += 1
                if not flagged:
                    missed.append(f"{Path(f).name}:{inst[k].line}:{inst[k].part}:{name}")
                elif not newc:
                    coll_missed.append(f"{Path(f).name}:{inst[k].line}:{inst[k].part}:{name}")
    tot_f = sum(v[0] for v in res.values()); tot_n = sum(v[1] for v in res.values())
    cf = sum(v[0] for v in by_coll.values())
    return dict(flagged_pct=round(100 * tot_f / max(tot_n, 1), 1), n=tot_n,
                by_collision_pct=round(100 * cf / max(tot_n, 1), 1),
                by_kind={k: f"{v[0]}/{v[1]}" for k, v in res.items()},
                by_kind_collision={k: f"{v[0]}/{v[1]}" for k, v in by_coll.items()},
                missed=missed[:40], collision_missed=coll_missed[:20], secs=round(time.time() - t0, 1))


def _cloud(sess, name, color, M):
    pts = []
    for ins in sess._item(name, color):
        f = sess.doc().scope.flat(ins.part)
        if f is None or not len(f.tris):
            continue
        lo, hi = f.bbox()
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        mm = M @ ins.m
        pts.append(c @ mm[:3, :3].T + mm[:3, 3])
        for cc in sess.an.cdb.of(ins.part, sess.doc().scope):
            # a centred connector looks the same either way round (as the placer's signature)
            from brickcad.place import _palindrome
            for q in ((cc.origin,) if cc.center and _palindrome(cc) else (cc.origin, cc.origin + cc.axis * 4)):
                pts.append((mm[:3, :3] @ q + mm[:3, 3])[None])
    return np.vstack(pts) if pts else np.zeros((0, 3))


def _mesh_find(s, r, seats, tol=0.6):
    from scipy.spatial import cKDTree
    f = s.doc().scope.flat(r.name)
    if f is None or not len(f.tris):
        return None
    P = np.unique(np.round(f.tris.reshape(-1, 3), 1), axis=0)
    if len(P) > 20000:
        return None
    B = cKDTree(P @ r.m[:3, :3].T + r.m[:3, 3])
    for k, q in enumerate(seats):
        cands = [m_ for _, _, m_ in q.members] or [q]
        if getattr(q, "free_spin", False) or getattr(q, "free_slide", False):
            cands = cands + [q.closest_to(r.m)]
        for m_ in cands:
            if B.query(P @ m_.m[:3, :3].T + m_.m[:3, 3])[0].max() <= tol:
                return k
    return None


def _same(a, b, tol):
    if len(a) != len(b) or not len(a):
        return False
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return d.min(1).max() <= tol and d.min(0).max() <= tol


ONTO1 = "--onto1" in sys.argv
if "--onto-first" in sys.argv:             # experiment: seats joining only the onto parts first
    import brickcad.session as _bs
    _bs.RANK_ONTO_FIRST = True


def g_replay(files, lib, an, cap=30):
    """Rebuild each model file of a document part by part through Session.seats/add."""
    st = collections.Counter()
    times, groups, misses, ranks, slow, incons, rank_rows = [], [], [], [], [], [], []
    t0 = time.time()
    for f in files:
        base = Session.open(f, lib=lib, analyzer=an)
        n_items = 0
        for mname in [base.main] + [m for m in base.models if m != base.main]:
            if n_items >= cap:
                break
            s = Session.open(f, lib=lib, analyzer=an)
            mdl = s.models[mname]
            truth = list(mdl.refs)
            mdl.refs = []
            s._doc_cache = None
            for r in truth:
                if n_items >= cap:
                    break
                if mdl.refs and s.doc().is_part(r.name) or mdl.refs and r.name in s.models:
                    # which parts does it join at its official pose?
                    asm, owners = s._instances_of(mname)
                    item = s._item(r.name, r.color)
                    placed = []
                    for ins in item:
                        c = copy.copy(ins); c.m = r.m @ ins.m; placed.append(c)
                    if any(i.role in ("part", "chain") for i in item):
                        allinst = asm + placed
                        js, _ = find_joints(allinst, an.cdb, s.doc().scope,
                                            skip=lambda i: i.role not in ("part", "chain"), tol=STRICT)
                        nA = len(asm)
                        nb = sorted({owners[j.a if j.a < nA else j.b].split(".")[0] for j in js
                                     if (j.a < nA) != (j.b < nA)})
                        if ONTO1 and nb:
                            # as an agent would ask: only the neighbour it joins most
                            cnt = collections.Counter(owners[j.a if j.a < nA else j.b].split(".")[0] for j in js
                                                      if (j.a < nA) != (j.b < nA))
                            nb = [cnt.most_common(1)[0][0]]
                        if nb:
                            n_items += 1
                            st["items"] += 1
                            is_sub = r.name in s.models
                            st["sub_items" if is_sub else "part_items"] += 1
                            t = time.time()
                            allseats = s.seats(r.name, onto=nb, color=r.color, model=mname, limit=10 ** 6,
                                               collisions=False)
                            top = s.seats(r.name, onto=nb, color=r.color, model=mname, limit=20)
                            times.append(time.time() - t)
                            if times[-1] > 5:
                                slow.append(f"{Path(f).name}:{r.name}:{times[-1]:.0f}s")
                            tc = _cloud(s, r.name, r.color, r.m)
                            def members(q):
                                return [m_ for _, _, m_ in q.members] or [q]
                            def find(seats, tol):
                                for k, q in enumerate(seats):
                                    cands = members(q)
                                    if getattr(q, "free_spin", False) or getattr(q, "free_slide", False) or getattr(q, "ball", None) is not None:
                                        cands = cands + [q.closest_to(r.m)]
                                    for m_ in cands:
                                        if _same(_cloud(s, r.name, r.color, m_.m), tc, tol):
                                            return k
                                return None
                            hit = find(allseats, 0.6)
                            if hit is None:
                                hit = find(allseats, 2.0)
                            if hit is None and s.doc().is_part(r.name):
                                # same shape as the official pose, even if its connector data points the other
                                # way (a symmetric gear turned over): compare the meshes
                                hit = _mesh_find(s, r, allseats)
                                if hit is not None:
                                    st["near"] += 1
                            if hit is None:
                                st["miss"] += 1
                                misses.append(f"{Path(f).name}:{mname}:{r.name}")
                            else:
                                st["enumerated"] += 1
                                st["sub_enumerated" if is_sub else "part_enumerated"] += 1
                                k2 = find(top, 2.0)
                                if k2 is None and s.doc().is_part(r.name):
                                    k2 = _mesh_find(s, r, top)
                                if k2 is not None:
                                    st["in_top20"] += 1
                                    ranks.append(k2 + 1)
                                    rank_rows.append(f"{Path(f).name}:{mname}:{r.name}:{r.id}:{k2 + 1}")
                                    # among the seats tied for best (as many joints as seat 0): ranking by
                                    # joints was right; which of the tied ones needs prefer/to from the agent
                                    if len(top[k2].joints) == len(top[0].joints):
                                        st["in_best_tie"] += 1
                            groups.append(len(top))
                            if top:
                                # the top seat placed for real must give what the listing promised
                                q = top[0]
                                nid = s.add(r.name, r.color, m=q.m, model=mname)
                                v = s.verdict(nid, mname)
                                promised = {j["to"] for j in q.joints}
                                got = set(v.get("joined", {}))
                                if v.get("ok") and promised == got:
                                    st["consistent"] += 1
                                else:
                                    incons.append(f"{Path(f).name}:{r.name}: listed {sorted(promised)[:4]} got "
                                                  f"{sorted(got)[:4]} ok={v.get('ok')} coll={len(v.get('collisions', []))}")
                                st["checked_top"] += 1
                                s.undo()
                        else:
                            st["no_joint"] += 1
                s.add(r.name, r.color, m=r.m, model=mname, step=r.step)
    tt = np.array(times) if times else np.zeros(1)
    n = max(st["items"], 1)
    return dict(items=st["items"], enumerated_pct=round(100 * st["enumerated"] / n, 1),
                in_top20_pct=round(100 * st["in_top20"] / n, 1), near=st["near"], no_joint=st["no_joint"],
                seats_offered_median=float(np.median(groups)) if groups else 0,
                rank_median=float(np.median(ranks)) if ranks else 0,
                rank1_pct=round(100 * float(np.mean(np.array(ranks) == 1)), 1) if ranks else 0,
                in_best_tie_pct=round(100 * st["in_best_tie"] / n, 1),
                enumerated_parts_pct=round(100 * st["part_enumerated"] / max(st["part_items"], 1), 1),
                enumerated_submodels=f'{st["sub_enumerated"]}/{st["sub_items"]}',
                t_median=round(float(np.median(tt)), 2), t_p90=round(float(np.percentile(tt, 90)), 2),
                t_max=round(float(tt.max()), 2), misses=misses[:30], slow=slow[:20],
                top_seat_consistent_pct=round(100 * st["consistent"] / max(st["checked_top"], 1), 1),
                inconsistent=incons[:15], secs=round(time.time() - t0, 1), rank_rows=rank_rows)


def g_roundtrip(files, lib, an):
    from roundtrip import check
    bad = []
    for f in files:
        try:
            p = check(f, lib, an)
        except Exception as e:
            p = [repr(e)[:120]]
        if p:
            bad.append(f"{Path(f).name}: {p[0]}")
    return dict(files=len(files), problems=len(bad), examples=bad[:10])


def g_edit_roundtrip(files, lib, an, seed=11):
    """Remove one part and add it back (same pose, colour, step): saving and reopening must give the
    original instances (roles included: meta lines next to a removed part must not be lost)."""
    import random as _r
    from roundtrip import sig
    rnd = _r.Random(seed)
    bad, n = [], 0
    for f in files:
        try:
            s = Session.open(f, lib=lib, analyzer=an)
            a = sorted(sig(s.doc()))
            cands = [(m, r) for m, mdl in s.models.items() for r in mdl.refs]
            if not cands:
                continue
            m, r = rnd.choice(cands)
            s.remove(r.id, m)
            s.add(r.name, r.color, m=r.m, step=r.step, model=m)
            t = s.to_text()
            s2 = Session.from_text(t, Path(f).name, dirs=s.dirs, lib=lib, analyzer=an)
            b = sorted(sig(s2.doc()))
            n += 1
            if a != b:
                bad.append(f"{Path(f).name}: {len(a)} -> {len(b)}")
        except Exception as e:
            bad.append(f"{Path(f).name}: {type(e).__name__}: {str(e)[:80]}")
    return dict(files=n, problems=len(bad), examples=bad[:10])


def g_timing(lib, an):
    f = str(ROOT / "corpus" / "omr" / "42082-1.mpd")
    out = {}
    t = time.time(); s = Session.open(f, lib=lib, analyzer=an); out["open"] = round(time.time() - t, 2)
    beams = [r for r in s.model().refs if r.name in ("64179.dat", "32524.dat", "32525.dat")]
    t = time.time(); ss = s.seats("2780", color="black", onto=beams[0].id); out["seats"] = round(time.time() - t, 2)
    t = time.time(); s.add("2780", "black", m=ss[0].m); s.doc(); out["add"] = round(time.time() - t, 2)
    t = time.time(); s.check(); out["check"] = round(time.time() - t, 2)
    return out


def flatten(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{pre}{k}."))
        elif isinstance(v, (int, float)):
            out[f"{pre}{k}"] = v
    return out


def main():
    tier = sys.argv[1] if len(sys.argv) > 1 else "quick"
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    lib = Library(); an = Analyzer(lib)
    files = files_for(tier)
    board = dict(tier=tier, when=time.strftime("%Y-%m-%d %H:%M"), files=len(files))
    want = lambda g: only is None or g in only
    if want("checks"):
        board["checks"] = g_load_cov_joints_collisions(files, lib, an)
        ev = [str(ROOT / "corpus" / "omr" / n) for n in OFFICIAL_20]
        if tier == "quick":
            board["official_20"] = {k: v for k, v in g_load_cov_joints_collisions(ev, lib, an).items()
                               if k.startswith(("coll_", "isolated", "parts", "secs", "top_pairs"))}
    if want("mutations"):
        board["mutations"] = g_mutations(files if tier == "quick" else files[::10], lib, an)
    if want("replay"):
        if tier == "quick":
            rf = [str(ROOT / "corpus" / "omr" / f"{n}.mpd") for n in REPLAY_QUICK]
        elif tier == "heldout":
            rf = heldout()
        else:
            rf = files[::25]
        board["replay"] = g_replay(rf, lib, an, cap=30 if tier == "quick" else 40)
    if want("roundtrip"):
        board["roundtrip"] = g_roundtrip(files, lib, an)
    if want("editrt"):
        board["editrt"] = g_edit_roundtrip(files if tier == "quick" else files[::3], lib, an)
    if want("timing"):
        board["timing"] = g_timing(lib, an)
    out = ROOT / "corpus" / "scoreboard"
    out.mkdir(exist_ok=True)
    if ONTO1 or "--onto-first" in sys.argv:      # experiments keep their own boards
        tier = tier + ("-onto1" if ONTO1 else "") + ("-ontofirst" if "--onto-first" in sys.argv else "")
    prev = sorted(out.glob(f"{tier}-2*.json"))          # dated boards of this tier only
    path = out / f"{tier}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(board, indent=1, default=str))
    cur = flatten(board)
    old = flatten(json.loads(prev[-1].read_text())) if prev else {}
    print(f"scoreboard: {path}")
    for k, v in cur.items():
        o = old.get(k)
        d = "" if o is None or o == v else f"   (was {o})"
        print(f"  {k}: {v}{d}")
    for g in ("checks", "mutations", "replay", "roundtrip", "editrt"):
        if g in board:
            for key in ("top_pairs", "missed", "misses", "examples", "slow", "inconsistent", "collision_missed"):
                if key in board[g] and board[g][key]:
                    print(f"  {g}.{key}: {board[g][key][:12]}")


if __name__ == "__main__":
    main()
