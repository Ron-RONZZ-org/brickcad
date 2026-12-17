"""Strings. A string is no part in the file: it is noted in the model as a line of text - what it is wound on, what
it runs over, what hangs on it - and followed when the model moves. A winch's drum winds it in by the drum's
circumference a turn; what hangs on it hangs plumb under the last thing the string runs over, as far down as
there is string; a boom that rises takes the string's way with it, and the hook comes up or goes down by what
that way gains or loses. (Three cranes agents designed ended "the hook is decorative: no winch or rope".)

What is modelled: one string from a drum (or a fixed point) over any number of guides to a load that is joined to
nothing else - a hook, a bucket, a platform: a piece of its own. The string runs straight from point to point
(a pulley's own radius is not counted), does not stretch, and is slack when the load stands on the table."""
from __future__ import annotations

import math

import numpy as np

STRING_TAG = "0 !BRICKCAD STRING "      # <name> <length in LDU | auto> <+ | -> [falls=<n>] <drum> [<over> ...] <load>
MIN_FREE = 4.0                          # LDU of string left between the last guide and the load when it is right up
TAUT = 0.05                             # LDU: a string this much too short still counts as reaching
SHARE = 2.5                             # LDU two strings on one load may disagree by (what real string gives)

_HUB: dict = {}


def parse(line: str):
    w = line.strip()[len(STRING_TAG):].split()
    path = [x for x in w[3:] if "=" not in x]
    opts = dict(x.split("=", 1) for x in w[3:] if "=" in x)
    if len(w) < 5 or len(path) < 2:
        raise ValueError("a string line names a length, a winding sense, what it is wound on and what hangs on it")
    # (the winding sense: "+d" / "-d" by the sense of drive() on the drum's own part - what add_string() writes;
    # a bare "+" / "-" by the axis of the drum part's hole, as the first strings were kept)
    return w[0], dict(length=None if w[1] == "auto" else float(w[1]), winds=-1 if w[2].startswith("-") else 1, path=path,
                      falls=max(1, int(float(opts.get("falls", 1)))), by_drive=w[2].endswith("d"),
                      r=float(opts["r"]) if "r" in opts else None)


def line_of(name: str, st: dict) -> str:
    ln = "auto" if st.get("length") is None else f"{float(st['length']):g}"
    falls = f"falls={int(st['falls'])} " if int(st.get("falls", 1)) > 1 else ""
    rad = f"r={float(st['r']):g} " if st.get("r") else ""
    sense = ("-" if st.get("winds", 1) < 0 else "+") + ("d" if st.get("by_drive") else "")
    return STRING_TAG + f"{name} {ln} {sense} {falls}{rad}" + " ".join(st["path"])


def hub_radius(s, part_name: str, scope=None) -> float:
    """The radius a string winds on: for a reel the hub between its flanges, read off the part's shape about the
    hole its shaft goes through; for a bare axle the axle's own."""
    key = (id(s.lib), part_name)
    if key in _HUB:
        return _HUB[key]
    r_hub = 6.0
    try:
        flat = (scope.flat(part_name) if scope is not None else None) or s.lib.flat(part_name)
        cs = [c for c in s.connectors(part_name) if not isinstance(c["i"], str)
              and c["what"] in ("axle hole", "pin hole", "axle", "pin + axle")]
        if flat is not None and len(flat.tris) and cs:
            # (the hole through its middle: a pulley has six more round it)
            lo_b, hi_b = flat.bbox()
            mid_b = (np.asarray(lo_b, float) + np.asarray(hi_b, float)) / 2

            def off_axis(c_):
                u_ = np.asarray(c_["axis"], float)
                u_ = u_ / float(np.linalg.norm(u_))
                d_ = mid_b - np.asarray(c_["at"], float)
                return float(np.linalg.norm(d_ - u_ * float(d_ @ u_)))
            c = min(cs, key=off_axis)
            if c["what"] in ("axle hole", "pin hole"):
                u = np.asarray(c["axis"], float)
                u = u / float(np.linalg.norm(u))
                # how far out the part reaches at each place along its axis - cut across there - and of the
                # middle part of its length the least of that: a reel's hub between its flanges, the bottom
                # of a pulley's groove (the hub round a wheel's axle hole is not where a string lies: 10.8
                # was given for a wedge-belt wheel whose groove is at 19)
                T3 = flat.tris.reshape(-1, 3, 3) - np.asarray(c["at"], float)
                S = T3 @ u                                           # (n, 3): along the axis
                Rr = np.linalg.norm(T3 - S[..., None] * u, axis=2)   # (n, 3): from the axis
                lo, hi = float(S.min()), float(S.max())
                outs = []
                for s_cut in np.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 13):
                    far = 0.0
                    for i_, j_ in ((0, 1), (1, 2), (2, 0)):
                        a_, b_ = S[:, i_] - s_cut, S[:, j_] - s_cut
                        cross = (a_ * b_ < 0) | ((a_ == 0) & (b_ != 0))
                        if cross.any():
                            t_ = a_[cross] / (a_[cross] - b_[cross])
                            far = max(far, float((Rr[cross, i_] + t_ * (Rr[cross, j_] - Rr[cross, i_])).max()))
                    if far > 0:
                        outs.append(far)
                if outs:
                    r_hub = max(float(min(outs)), 6.0)
    except Exception:
        pass
    _HUB[key] = r_hub
    return r_hub


def _signed_angle(dR, u) -> float:
    """The turn a small rotation makes about the unit axis u (radians, right-handed)."""
    w = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    n = float(np.linalg.norm(w))
    ang = math.atan2(n, (float(np.trace(dR)) - 1.0) / 2.0)
    return ang if float(w @ u) >= 0 else -ang


def _load_ids(owners, load) -> list:
    """What hangs, by id: whole placed submodels by theirs - but where the string is tied to a part inside a
    placed submodel, the parts themselves (in an official file everything is "p1....": "the load is p1" said
    the whole car hung on its own winch)."""
    if "." in str(load.get("part", "")):
        return sorted({owners[k] for k in load["parts"]})[:8]
    return sorted({owners[k].split(".")[0] for k in load["parts"]})[:8]


def geometry(s, mech, insts, owners, name: str, st: dict, model=None) -> dict:
    """Where a string runs in the model as built: its drum (axis, radius, the body it turns on), the points it
    runs over, and its load with the bodies that hang with it."""
    scope = mech.scope

    def index(pid):
        ks = [k for k, o in enumerate(owners) if o == pid or o.split(".")[0] == pid]
        if not ks:
            raise KeyError(f"string {name!r}: no part {pid!r}")
        return ks

    def box(k):
        f = scope.flat(insts[k].part)
        lo, hi = f.bbox()
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return c @ insts[k].m[:3, :3].T + insts[k].m[:3, 3]

    def conns(pid):
        """A placed part's connectors - also of a part inside a placed submodel ("p1.p919": in an official
        file every part is, the whole set being one submodel of the file's first model)."""
        if "." not in pid:
            return s.connectors(pid, model)
        m_ = insts[index(pid)[0]].m
        out = []
        for row in s.connectors(insts[index(pid)[0]].part):
            row = dict(row)
            row["at"] = [round(float(v), 2) for v in m_[:3, :3] @ np.asarray(row["at"], float) + m_[:3, 3]]
            row["axis"] = [round(float(v), 3) for v in m_[:3, :3] @ np.asarray(row["axis"], float)]
            out.append(row)
        return out

    def point(ref, top=False):
        pid, _, cn = ref.partition(":")
        ks = index(pid)
        if cn:
            want = int(cn.lstrip("c"))
            row = next((c for c in conns(pid) if c["i"] == want), None)
            if row is None:
                raise KeyError(f"string {name!r}: {pid} has no connector {cn}")
            return ks[0], np.asarray(row["at"], float)
        B = np.vstack([box(k) for k in ks])
        lo, hi = B.min(0), B.max(0)
        c = (lo + hi) / 2
        if top:
            c = np.array([c[0], lo[1], c[2]])                # what it hangs by: the top of it (+y is down)
        return ks[0], c
    path = st["path"]
    kd, pd = point(path[0])
    bd = mech.body_of(kd)
    drum = dict(part=path[0].split(":")[0], k=kd, body=bd, p=pd, u=None, r=0.0, carrier=None)
    rows = [c for c in conns(path[0].split(":")[0]) if not isinstance(c["i"], str)
            and c["what"] in ("axle hole", "pin hole", "axle", "pin + axle")]
    if rows and bd is not None:
        u = np.asarray(rows[0]["axis"], float)
        u = u / float(np.linalg.norm(u))
        from .kinematics import _AXIAL
        rels = [r for r in mech.rels if bd in (r.a, r.b) and r.kind in _AXIAL and r.u is not None
                and abs(abs(float(r.u @ u) / float(np.linalg.norm(r.u))) - 1) < 1e-3]
        turns = bool(rels) or bd not in mech.grounds
        if turns and bd not in mech.grounds:
            others = [r.b if r.a == bd else r.a for r in rels]
            # what it turns against: the frame, or of the bodies on its axle the one nothing moves (a bracket
            # that swings on the same shaft is no measure of how far the drum has turned)
            try:
                from .actuate import _still
                still = _still(mech)
            except Exception:
                still = set(mech.grounds)
            if st.get("by_drive"):
                # which turn of the drum is "positive": the one a positive `by` of drive() on the drum's own
                # part gives (a reel put on turned round had "+" let the string out: its hole's axis points
                # the other way)
                try:
                    g_ = mech.group_of(bd)
                    cs_ = sorted([d_ for d_ in g_.drivers() if bd in (d_["a"], d_["b"]) and d_["mode"] == "turn"],
                                 key=lambda d_: (d_["b"] if d_["a"] == bd else d_["a"]) not in mech.grounds)
                    if cs_ and float(np.asarray(cs_[0]["u"], float) @ u) < 0:
                        u = -u
                except Exception:
                    pass
            drum.update(u=u, r=float(st["r"]) if st.get("r") else hub_radius(s, insts[kd].part, scope),
                        carrier=next((o for o in others if o in mech.grounds),
                                     next((o for o in others if o in still), others[0] if others else None)))
            a0 = np.asarray(rows[0]["at"], float)
            drum["p"] = a0 + u * float((pd - a0) @ u)        # on its axis, level with its middle
    guides = []
    for ref in path[1:-1]:
        k, p = point(ref)
        guides.append(dict(part=ref.split(":")[0], k=k, body=mech.body_of(k), p=p))
    kl, pl = point(path[-1], top=True)
    if drum["u"] is not None and ":" not in path[0]:
        # where along the drum the string lies: level with where it goes next (a bare axle a stud long or ten:
        # the string winds where it comes onto it, not at the axle's middle - drawn slanting, it once had a
        # designer add reels just to say where), kept between the ends of the part
        try:
            a0 = np.asarray(rows[0]["at"], float)
            B = np.vstack([box(k_) for k_ in index(drum["part"])])
            sv = (B - a0) @ drum["u"]
            lo_, hi_ = float(sv.min()), float(sv.max())
            pad = 2.0 if hi_ - lo_ > 6.0 else 0.0
            nxt = guides[0]["p"] if guides else pl
            drum["p"] = a0 + drum["u"] * min(max(float((nxt - a0) @ drum["u"]), lo_ + pad), hi_ - pad)
        except Exception:
            pass
    # a long guide - an axle the string runs over - is met where the string comes to it, level between where it
    # comes from and where it goes, not at its middle: two chains over one shared axle both ran to its middle and
    # crossed (a castle's drawbridge; round 31). A guide no longer than a stud and a bit along its axis (a bush, a
    # pulley, a brick's hole) stays where it was
    for i_, g in enumerate(guides):
        if ":" in path[1 + i_]:
            continue
        try:
            rows_g = [c for c in conns(g["part"]) if not isinstance(c["i"], str)
                      and c["what"] in ("axle", "axle hole", "pin hole", "pin + axle")]
            if not rows_g:
                continue
            u_ = np.asarray(rows_g[0]["axis"], float)
            u_ = u_ / float(np.linalg.norm(u_))
            a0 = np.asarray(rows_g[0]["at"], float)
            B = np.vstack([box(k_) for k_ in index(g["part"])])
            sv = (B - a0) @ u_
            lo_, hi_ = float(sv.min()), float(sv.max())
            if hi_ - lo_ <= 24.0:
                continue
            prev = drum["p"] if i_ == 0 else guides[i_ - 1]["p"]
            nxt = guides[i_ + 1]["p"] if i_ + 1 < len(guides) else pl
            want = float(((np.asarray(prev, float) + np.asarray(nxt, float)) / 2 - a0) @ u_)
            t_ = min(max(want, lo_ + 2.0), hi_ - 2.0)
            g["p"] = np.asarray(g["p"], float) + u_ * (t_ - float((np.asarray(g["p"], float) - a0) @ u_))
        except Exception:
            pass
    bl = mech.body_of(kl)
    asm = mech.ground_of.get(bl, bl)
    free_piece = asm != mech.ground
    bodies = [b for b in mech.body_parts if mech.ground_of.get(b, b) == asm] if free_piece else []
    if free_piece and asm not in bodies and asm in mech.body_parts:
        bodies.append(asm)
    parts = sorted({k for b in bodies for k in mech.body_parts.get(b, [])})
    low = max((float(box(k)[:, 1].max()) for k in parts), default=float(pl[1]))
    load = dict(part=path[-1].split(":")[0], k=kl, body=bl, tie=pl, bodies=bodies, parts=parts, low=low,
                free_piece=free_piece)
    inside = set(parts)
    lows = _lows(mech, insts, box)
    floor = max((lows[k] for k in range(len(insts)) if k not in inside and lows[k] is not None), default=None)
    return dict(name=name, drum=drum, guides=guides, load=load, floor=floor, winds=st.get("winds", 1),
                length=st.get("length"), falls=max(1, int(st.get("falls", 1))))


def _lows(mech, insts, box) -> list:
    """Each solid part's lowest point as built (None for one that is not solid: a decor, a flexible segment, a
    part with no faces) - kept on the mechanism for these instances: geometry() asks it of every part for each
    string at each pose looked at (a castle's 3,057 parts, two chains: 189,000 boxes, 3 s of a travel's 8).
    Told by the instances' parts and matrices, so instances changed in place are worked out again."""
    import hashlib
    scope = mech.scope
    sig = hashlib.blake2b(digest_size=16)
    sig.update("|".join(i.part + ":" + i.role for i in insts).encode())
    sig.update(b"".join(np.ascontiguousarray(i.m, dtype=float).tobytes() for i in insts))
    sig = sig.digest()
    memo = mech.__dict__.setdefault("_string_lows", {})
    hit = memo.get(id(insts))
    if hit is not None and hit[0] is insts and hit[1] == sig:
        return hit[2]
    lows = [float(box(k)[:, 1].max()) if insts[k].role in ("part", "chain") and scope.flat(insts[k].part) is not None
            and len(scope.flat(insts[k].part).tris) else None for k in range(len(insts))]
    memo[id(insts)] = (insts, sig, lows)
    return lows


def _at(T, b, p):
    if b is None or b not in T:
        return np.asarray(p, float)
    R, t = T[b]
    return R @ np.asarray(p, float) + t


def _way(G, T) -> tuple:
    """The string's way from its drum to the last thing it runs over at pose T: (length, that last point)."""
    pts = [_at(T, G["drum"]["body"], G["drum"]["p"])] + [_at(T, g["body"], g["p"]) for g in G["guides"]]
    return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1))), pts[-1]


def geometries(s, mech, insts, owners, model=None) -> list:
    """Every string of the model with where it runs as built: [(name, geometry or None, error or None)]."""
    mdl = s.model(model)
    s._poses(mdl)
    out = []
    for name, st in getattr(mdl, "strings", {}).items():
        try:
            out.append((name, geometry(s, mech, insts, owners, name, st, model), None))
        except KeyError as e:
            out.append((name, None, str(e).strip("'\"")))
    # (a drum with a string on it does not "hang" by its crank's weight: what turns it is the string's load
    # or a hand - read where the hangers are found)
    mech.string_drums = {G["drum"]["body"] for _, G, _ in out if G is not None and G["drum"]["u"] is not None}
    return out


def winding(G, frames, g=None) -> dict:
    """How far the drum has turned on its shaft's bearing at each frame {driver value: radians}: from pose to
    pose, each step's turn read off the two poses and - a drum geared up may turn most of the way round in one
    step - set on the right turn by what its speed says it should be."""
    D = G["drum"]
    if D["u"] is None:
        return {f[0]: 0.0 for f in frames}
    from .kinematics import LC
    I3 = np.eye(3)
    u = D["u"]

    def om(V, b):
        if g is None or V is None or b is None or b not in g.col:
            return np.zeros(3)
        k = g.col[b]
        return np.asarray(V[k:k + 3], float) / LC
    turned, th, prev = {}, 0.0, None
    for q, T, V in frames:
        Rd = T[D["body"]][0] if D["body"] in T else I3
        Rc = T[D["carrier"]][0] if D["carrier"] is not None and D["carrier"] in T else I3
        rel = Rc.T @ Rd
        w = float((Rc.T @ (om(V, D["body"]) - om(V, D["carrier"]))) @ u) if (V is not None and g is not None) else None
        if prev is not None:
            m = _signed_angle(prev[0].T @ rel, u)
            if w is not None and prev[2] is not None:
                want = 0.5 * (w + prev[2]) * (q - prev[1])
                m += 2 * math.pi * round((want - m) / (2 * math.pi))
            th += m
        turned[q] = th
        prev = (rel, q, w)
    return turned


def slider(mech, b, g=None, hold=()):
    """Does body b slide on rails - every joint it has a shaft in a round hole, all of them parallel, on two
    lines or more (one rail alone lets it swing round), none that grips? A lift's car on two axles, a castle
    gate between its posts. Returns what following it on a string needs: the way it slides (pointing down
    where it can), what carries the rails, the bodies and parts that go with it - or None."""
    if b is None or b in mech.grounds or b in hold or (g is not None and b in g.col):
        return None
    rs = [r for r in mech.rels if b in (r.a, r.b)]
    if not rs or any(r.kind not in ("cyl", "pri") or r.u is None or r.fric for r in rs):
        return None
    u = np.asarray(rs[0].u, float)
    u = u / float(np.linalg.norm(u))
    for r in rs:
        v = np.asarray(r.u, float)
        if abs(abs(float(v @ u)) / float(np.linalg.norm(v)) - 1.0) > 1e-3:
            return None
    if not any(r.kind == "pri" for r in rs):
        p0 = np.asarray(rs[0].p, float)
        if all(float(np.linalg.norm(np.cross(np.asarray(r.p, float) - p0, u))) < 0.5 for r in rs):
            return None
    if any(b in (mech.body_of(m.a), mech.body_of(m.b)) for m in getattr(mech, "meshes", [])):
        return None
    if u[1] < 0:
        u = -u                                               # (+y is down)
    return dict(u=u, down=float(u[1]), carrier=rs[0].b if rs[0].a == b else rs[0].a, bodies=[b],
                parts=sorted(mech.body_parts.get(b, [])), rails=sorted({r.pb if r.a == b else r.pa for r in rs}))


def prepare(geoms, frames, g=None, mech=None, hold=()) -> list:
    """What following the strings along a sweep needs: for each, where it runs as built, how much of it hangs
    free as drawn, and how far its drum has turned at each frame."""
    recs = []
    for name, G, err in geoms:
        if G is None:
            recs.append(dict(name=name, G=None, error=err))
            continue
        way0, tip0 = _way(G, {})
        free0 = G["falls"] * float(np.linalg.norm(G["load"]["tie"] - tip0))
        rec = dict(name=name, G=G, error=None, way0=way0, free0=free0, turned=winding(G, frames, g),
                   on0=None if G["length"] is None else float(G["length"]) - way0 - free0)
        if mech is not None and not G["load"]["free_piece"]:
            try:
                rec["slider"] = slider(mech, G["load"]["body"], g, hold)
            except Exception:
                rec["slider"] = None
        recs.append(rec)
    return recs


def avail(rec, q, T) -> tuple:
    """At driver value q and pose T: where the string leaves the last thing it runs over, and how much of it is
    there beyond that point (all its falls together)."""
    G = rec["G"]
    way, tip = _way(G, T)
    th = rec["turned"].get(q)
    if th is None:
        th = rec["turned"][min(rec["turned"], key=lambda x: abs(x - q))] if rec["turned"] else 0.0
    return tip, rec["free0"] - G["winds"] * G["drum"]["r"] * th - (way - rec["way0"])


def _hung_on(mech, hangers, b):
    """The hanger (its body) that body b hangs as, or with."""
    for h, _, _, _ in hangers:
        if b == h or b in getattr(mech, "hang_with", {}).get(h, ((), ()))[0]:
            return h
    return None


def describe(s, model=None) -> list:
    """The model's strings as they stand: for mechanism()."""
    from . import motion
    mdl = s.model(model)
    s._poses(mdl)
    if not getattr(mdl, "strings", {}):
        return []
    mech, insts, owners, rep, mname = motion.build(s, model)
    out = []
    hangers = None
    for name, G, err in geometries(s, mech, insts, owners, model):
        if G is None:
            out.append(dict(name=name, error=err))
            continue
        way, tip = _way(G, {})
        tie = G["load"]["tie"]
        free = float(np.linalg.norm(tie - tip))
        off = float(np.linalg.norm((tie - tip)[[0, 2]]))
        row = dict(name=name, wound_on=G["drum"]["part"], runs_over=[g["part"] for g in G["guides"]])
        row["carries" if G["load"]["free_piece"] else "holds"] = G["load"]["part"]
        row.update(hangs_free_ldu=round(free, 1), from_drum_to_the_last_guide_ldu=round(way, 1))
        if G["falls"] > 1:
            row["falls"] = G["falls"]
            row["load_moves_per_ldu_of_string"] = round(1.0 / G["falls"], 3)
        if G["drum"]["u"] is not None:
            row["drum_radius_ldu"] = round(G["drum"]["r"], 1)
            row["per_turn_of_the_drum_ldu"] = round(2 * math.pi * G["drum"]["r"], 1)
            row["a_positive_turn_of_the_drum"] = "winds it in (the load rises)" if G["winds"] > 0 else "lets it out (the load goes down)"
        else:
            row["fixed_end"] = f"{G['drum']['part']} does not turn: the string is tied there (nothing winds it)"
        if G["length"] is not None:
            row["length_ldu"] = round(float(G["length"]), 1)
            on = float(G["length"]) - way - G["falls"] * free
            row["on_the_drum_ldu"] = round(on, 1)
            if on < -0.5:
                row["too_short"] = (f"as drawn it runs {way + G['falls'] * free:.0f} LDU: {-on:.0f} more than the "
                                    f"{G['length']:g} given")
        if G["load"]["free_piece"]:
            row["load"] = _load_ids(owners, G["load"])
            if off > 2.0:
                row["off_plumb_ldu"] = round(off, 1)
                row["note"] = (f"as drawn the load hangs {off:.0f} LDU to the side of what the string runs over: a "
                               f"drive puts it plumb under it")
        else:
            if hangers is None:
                hangers = motion._all_hangers(mech)
            h = _hung_on(mech, hangers, G["load"]["body"])
            if h is not None:
                hg = next(x for x in hangers if x[0] == h)
                on_ = hg[2].pb if mech.body_of(hg[2].pb) == hg[1] else hg[2].pa
                row["hinged_on"] = owners[on_]
                row["how"] = (f"{G['load']['part']} swings on {owners[on_]} and its weight keeps the string taut: wound "
                              f"in, the string lifts it; let out, it goes down until it rests on something or hangs "
                              f"plumb (drive() and let_hang() follow it)")
            else:
                sl = None
                try:
                    sl = slider(mech, G["load"]["body"])
                except Exception:
                    pass
                if sl is not None:
                    row["slides_on"] = [owners[k_] for k_ in sl["rails"]][:4]
                    row["how"] = (f"{G['load']['part']} slides on its rails and the string holds it up: wound in, the "
                                  f"string lifts it; let out, it goes down until it rests on something (drive() "
                                  f"follows it)" if sl["down"] > 0.2 else
                                  f"{G['load']['part']} slides on level rails: the string pulls it along when it is "
                                  f"wound in; let out, nothing brings it back")
                else:
                    row["note"] = (f"{G['load']['part']} neither hangs free, nor swings on one free hinge line, nor "
                                   f"slides on rails: a string cannot move it here. When it is driven some other way, "
                                   f"the string stops it where it is taut - that is all that is followed")
        out.append(row)
    # ... and what each runs through as it is drawn (a rope through a brick: nothing else would say)
    try:
        hits = runs_into(s, mech, insts, owners, [("as drawn", {}, insts)], model)
        for row in out:
            if hits.get(row.get("name")):
                row["runs_through"] = [pid for pid, _ in hits[row["name"]]][:8]
                row["runs_through_what"] = ("the string's straight way passes through these parts: move what it "
                                            "runs over, or let it run over something more (over=[...])")
    except Exception:
        pass
    return out


def follow(s, mech, insts, owners, frames, shown, model=None, recs=None, g=None, tethered=(), clasher=None,
           most: int = 90) -> tuple:
    """Frames with every load on a string put where the string leaves it: plumb under the last guide, as far
    down as there is string - the string's free length being what the drum has not wound in and the way from
    the drum has not taken up. Returns (frames, rows(done), parts that were moved, stop): stop is (index of the
    last frame that stands, why) when a string ends the motion - its load right up against what it runs over,
    the last of it off the drum, or a part it is tied to pulled as far as it lets it go.
    tethered: names of the strings that hold a hanging part - those were followed where the hangers were.
    most: a long sweep with something sliding on a string is thinned to about that many frames (each costs
    a contact search)."""
    if recs is None:
        recs = prepare(geometries(s, mech, insts, owners, model), frames, g, mech)
    if not recs or not frames:
        return frames, (lambda done=None: []), set(), None
    rows, moved, stop = [], set(), None
    made = []                                    # (rows as far as a point of the way: the motion may stop earlier)
    sliding = [r for r in recs if r.get("G") and r.get("slider") and r["name"] not in tethered and clasher is not None]
    if sliding and len(frames) > most + 10:
        # (what slides on a string is set against everything round it at every frame looked at: ninety of them)
        # (the first thirty as they come: a car an LDU above its floor lands within the first turn of a long sweep)
        n_ = len(frames) - 1
        frames = [frames[i_] for i_ in sorted(set(range(0, min(n_, 30) + 1)) |
                                              set(int(round(x)) for x in np.linspace(0, n_, max(2, most - 29))))]
    out = [(q, dict(T), V) for q, T, V in frames]
    I3 = np.eye(3)
    clash = of_body = None
    slid_done = set()
    # what slides by its strings first: a hook that hangs from a trolley hangs from where the trolley has got
    # to (hung first, it stayed behind until the next drive - and its string was left out of the reply)
    recs = [r for r in recs if any(r is x for x in sliding)] + [r for r in recs if not any(r is x for x in sliding)]
    if sliding:
        try:
            clash, of_body = clasher()
        except Exception:
            sliding = []
    for rec in recs:
        name, G = rec["name"], rec["G"]
        if G is None:
            rows.append(dict(name=name, error=rec["error"]))
            continue
        if name in tethered:
            continue
        L, D = G["load"], G["drum"]
        log, n_ok = [], len(out)
        if any(rec is r_ for r_ in sliding):
            if name in slid_done:
                continue
            # (every string tied to this load at once: two that haul a trolley out and back)
            group = [r_ for r_ in sliding if r_["G"]["load"]["body"] == L["body"]]
            logs_ = {r_["name"]: [] for r_ in group}
            n_ok, why_ = _slide(group, out, clash, owners, mech, logs_)
            slid_done.update(logs_)
            if why_ is not None:
                if stop is None or n_ok - 1 < stop[0]:
                    stop = (n_ok - 1, why_)
            for r_ in group:
                if logs_[r_["name"]]:
                    moved |= set(r_["slider"]["parts"])
                    made.append((r_["name"], r_["G"], logs_[r_["name"]]))
            if n_ok < len(out):
                out = out[:n_ok]
            continue
        for i, (q, T, V) in enumerate(out):
            tip, free = avail(rec, q, T)
            th = rec["turned"].get(q, 0.0)
            why = None
            if not L["free_piece"]:
                # tied to a part of the model that is moved some other way: all a string does is stop it
                short = G["falls"] * float(np.linalg.norm(_at(T, L["body"], L["tie"]) - tip)) - free
                if short > 0.5 and i > 0:
                    # what holds the string's other end: a worm behind its drum, or nothing but a hand
                    worm_ = None
                    try:
                        from .motion import _behind_a_worm
                        gd_ = mech.group_of(D["body"])
                        back_ = _behind_a_worm(mech.whole_of(D["body"]) or gd_, gd_, D["body"]) if gd_ is not None else None
                        worm_ = owners[back_.a] if back_ is not None else None
                    except Exception:
                        pass
                    why = (f"the string {name} is taut and holds {L['part']} there: the worm {worm_} holds its drum, "
                           f"whatever pulls on it (turn the winch to let it out)" if worm_ else
                           f"the string {name} is taut: it holds {L['part']} there for as long as its drum "
                           f"({D['part']}) is held - nothing but a hand does that here (drive what it is wound on "
                           f"to let it out)")
                log.append((q, free, 0.0, short < -0.5, 0.0, th, short))
            else:
                if free < MIN_FREE * G["falls"]:
                    why = (f"the string {name} is wound right up: its load ({L['part']}) is against what it runs "
                           f"over - nothing more to take in")
                elif rec["on0"] is not None and D["u"] is not None and rec["on0"] + G["winds"] * D["r"] * th < -0.5:
                    why = f"the last of the string {name} is off its drum: {G['length']:g} LDU is all of it"
            if why is not None and i > 0:
                n_ok = i
                if stop is None or i - 1 < stop[0]:
                    stop = (i - 1, why)
                break
            if not L["free_piece"]:
                continue
            free = max(free, MIN_FREE * G["falls"])
            d = tip + np.array([0.0, free / G["falls"], 0.0]) - L["tie"]
            slack = False
            if G["floor"] is not None and L["low"] + d[1] > G["floor"]:
                d = d.copy()
                d[1] = G["floor"] - L["low"]                     # it stands on the table: the string goes slack
                slack = True
            for b in L["bodies"]:
                T[b] = (I3, d.copy())
            log.append((q, free, float(-d[1]), slack, float(np.linalg.norm(d[[0, 2]])), th, 0.0))
        if not log:
            continue
        if L["free_piece"]:
            moved |= set(L["parts"])
        made.append((name, G, log))
        if n_ok < len(out):
            out = out[:n_ok]
    if stop is not None:
        out = out[:stop[0] + 1]

    def rows_upto(done=None):
        res = list(rows)
        for name_, G_, log_ in made:
            lg = [x for x in log_ if done is None or abs(x[0]) <= abs(done) + 1e-9] or log_[:1]
            D_, L_ = G_["drum"], G_["load"]
            if not L_["free_piece"] and len(lg[0]) > 7:
                # what slides on its rails, held up by the string
                ups = [x[2] for x in lg]
                if len(lg[0]) > 9 and not lg[0][9]:
                    # (on level rails: hauled along them - nothing brings it back but another string)
                    row = dict(name=name_, wound_on=D_["part"], hauls=L_["part"], on_rails=[owners[k_] for k_ in lg[0][7]][:4],
                               it_moves_ldu=round(ups[-1] - ups[0], 1), between_ldu=[round(min(ups) - ups[0], 1), round(max(ups) - ups[0], 1)])
                else:
                    row = dict(name=name_, wound_on=D_["part"], lifts=L_["part"], on_rails=[owners[k_] for k_ in lg[0][7]][:4],
                               it_rises_ldu=round(ups[-1] - ups[0], 1), highest_ldu=round(max(ups) - ups[0], 1),
                               lowest_ldu=round(min(ups) - ups[0], 1))
                if D_["u"] is not None:
                    row["drum_turned_deg"] = round(math.degrees(lg[-1][5]), 1)
                    row["per_turn_of_the_drum_ldu"] = round(2 * math.pi * D_["r"], 1)
                taut = [x[0] for x in lg if not x[3]]
                if len(taut) == len(lg):
                    row["taut"] = "all the way"
                elif taut:
                    row["taut"] = f"from {shown(taut[0])} to {shown(taut[-1])}"
                    row["slack"] = "the rest of the way it rests on something: the string is slack there"
                    row["slack_from"] = shown(next(x[0] for x in lg if x[3]))
                else:
                    row["slack"] = "all the way: it rests on something without the string"
                rest_ = lg[-1][8]
                if rest_:
                    row["rests_on"] = rest_
                res.append(row)
                continue
            if not L_["free_piece"]:
                row = dict(name=name_, wound_on=D_["part"], holds=L_["part"],
                           slack_ldu=[round(max(0.0, -lg[0][6]), 1), round(max(0.0, -lg[-1][6]), 1)],
                           note="what it is tied to is moved some other way here: the string only stops it where "
                                "it is taut")
                res.append(row)
                continue
            ups = [x[2] for x in lg]
            row = dict(name=name_, wound_on=D_["part"], load=_load_ids(owners, L_),
                       load_rises_ldu=round(ups[-1] - ups[0], 1), highest_ldu=round(max(ups) - ups[0], 1),
                       lowest_ldu=round(min(ups) - ups[0], 1),
                       hangs_free_ldu=[round(lg[0][1] / G_["falls"], 1), round(lg[-1][1] / G_["falls"], 1)])
            if G_["falls"] > 1:
                row["falls"] = G_["falls"]
            if D_["u"] is not None:
                row["drum_turned_deg"] = round(math.degrees(lg[-1][5]), 1)
                row["per_turn_of_the_drum_ldu"] = round(2 * math.pi * D_["r"], 1)
            if abs(ups[0]) > 2.0 or lg[0][4] > 2.0:
                row["at_the_start"] = (f"as drawn the load was {lg[0][4]:.0f} LDU to the side of where it hangs and "
                                       f"{abs(ups[0]):.0f} LDU {'below' if ups[0] > 0 else 'above'}: it is put plumb "
                                       f"under what the string runs over before anything turns")
            sl = [x[0] for x in lg if x[3]]
            if sl:
                row["slack"] = (f"its load stands on the table from {shown(sl[0])} on: the string is slack there"
                                if len(sl) < len(lg) else "its load stands on the table all the way: the string is slack")
                row["slack_from"] = shown(sl[0])
            if abs(ups[-1] - ups[0]) < 0.05 and max(ups) - min(ups) < 0.05 and abs(lg[-1][5]) < 1e-6 \
                    and "at_the_start" not in row and len(lg) > 1:
                continue                                    # (this motion leaves the string and its load alone)
            res.append(row)
        return res
    return out, rows_upto, moved, stop


def _slide(recs, out, clash, owners, mech, logs) -> tuple:
    """A load that slides on rails, along the frames `out` (posed in place): the string pulls it up to where
    it just reaches; let out, its weight takes it down the rails as far as the string and what lies under it
    allow. recs: the strings tied to this one load - one, or two that pull it opposite ways along level rails
    (a trolley hauled out and back): it stands where the tighter one leaves it. logs: {string: [...]}.
    Returns (how many frames stand, why the motion ends there or None)."""
    G, SL = recs[0]["G"], recs[0]["slider"]
    L = G["load"]
    I3, Z3 = np.eye(3), np.zeros(3)
    a = 0.0                                                  # LDU slid down the rails since as built
    STEP = 2.0
    for i, (q, T, V) in enumerate(out):
        tf = [(r_,) + tuple(avail(r_, q, T)) for r_ in recs]
        Rc = T[SL["carrier"]][0] if SL["carrier"] in T else I3
        uw = Rc @ SL["u"]
        base = {b: (T[b] if b in T else (I3, Z3)) for b in SL["bodies"]}
        pose = lambda x: {b: (R_, t_ + uw * x) for b, (R_, t_) in base.items()}

        def short_of(x, r_, tip_, free_):
            R_, t_ = base[L["body"]]
            return r_["G"]["falls"] * float(np.linalg.norm(R_ @ r_["G"]["load"]["tie"] + t_ + uw * x - tip_)) - free_

        def short(x):
            return max(short_of(x, r_, tip_, free_) for r_, tip_, free_ in tf)
        name = max(tf, key=lambda z: short_of(a, *z))[0]["name"]     # (the tighter of them: named when it stops things)
        there = clash.posed(T)
        # (a finer measure than for what swings: it comes to rest clear of what it lies on, by every check)
        blocked = lambda x: clash(pose(x), SL["parts"], on=there, delta=0.25, inner=False)
        rest = []
        if len(tf) > 1 and short(a) > TAUT:
            # two strings on it (hauled out and back): it stands where they balance - the place at which the
            # tighter of them is as easy as it can be. Wound on one drum they never agree to the tenth of an
            # LDU (one runs steeper than the other): a few LDU of give is what real string has
            xs = a + np.arange(-60.0, 60.01, 1.0)
            vals = np.array([short(x) for x in xs])
            j_ = int(np.argmin(vals))
            lo_x, hi_x = xs[max(j_ - 1, 0)], xs[min(j_ + 1, len(xs) - 1)]
            for _ in range(24):
                m1, m2 = lo_x + (hi_x - lo_x) / 3, hi_x - (hi_x - lo_x) / 3
                if short(m1) < short(m2):
                    hi_x = m2
                else:
                    lo_x = m1
            x_bal = (lo_x + hi_x) / 2
            if short(x_bal) > SHARE and i > 0:
                names_ = " and ".join(r_["name"] for r_, _, _ in tf)
                return i, (f"the strings {names_} pull {L['part']} against each other: one takes in more than the "
                           f"other lets out here ({short(x_bal):.1f} LDU short) - let them run level with what "
                           f"they pull, or give one of them slack")
            hit = blocked(x_bal)
            if hit and i > 0:
                x_, y_ = hit[0]
                other = owners[y_ if x_ in SL["parts"] else x_]
                return i, f"the string {name} has pulled {L['part']} up against {other}: it cannot be wound in further"
            if not hit:
                a = float(x_bal)
        elif short(a) > TAUT:
            best, nearest = None, None
            for sg in (1.0, -1.0):
                s_prev, a_prev = short(a), a
                for k in range(1, 301):
                    cand = a + sg * STEP * k
                    sc = short(cand)
                    if sc <= TAUT:
                        bad, good = a_prev, cand
                        for _ in range(26):
                            mid = (bad + good) / 2
                            if short(mid) > TAUT:
                                bad = mid
                            else:
                                good = mid
                        if best is None or abs(good - a) < abs(best - a):
                            best = good
                        break
                    if sc > s_prev + 1e-6:
                        if k > 1:
                            nearest = a_prev                 # (as near what the string runs over as its rails take it)
                        break
                    s_prev, a_prev = sc, cand
            if best is None:
                if i > 0:
                    hit = blocked(nearest) if nearest is not None else []
                    if hit:
                        x_, y_ = hit[0]
                        other = owners[y_ if x_ in SL["parts"] else x_]
                        return i, (f"the string {name} has pulled {L['part']} up against {other}: it cannot be wound "
                                   f"in further")
                    return i, (f"the string {name} is wound in as far as {L['part']} can follow on its rails: there "
                               f"is less string left than its way to what the string runs over")
            else:
                hit = blocked(best)
                if hit and i > 0:
                    x_, y_ = hit[0]
                    other = owners[y_ if x_ in SL["parts"] else x_]
                    return i, f"the string {name} has pulled {L['part']} up against {other}: it cannot be wound in further"
                a = best
        if SL["down"] > 0.2:
            # its weight takes it down the rails: as far as the string lets it, or onto what lies under it
            for _ in range(400):
                cand = a + STEP
                on_string = short(cand) > TAUT
                if on_string:
                    bad, good = cand, a
                    for _ in range(24):
                        mid = (bad + good) / 2
                        if short(mid) > TAUT:
                            bad = mid
                        else:
                            good = mid
                    cand = good
                    if cand - a < 1e-6:
                        break
                hit = blocked(cand)
                if hit:
                    # it lies on something before the string is run out: down to where it just rests clear
                    clear, into = a, cand
                    for _ in range(5):
                        mid = (clear + into) / 2
                        if blocked(mid):
                            into = mid
                        else:
                            clear = mid
                    a = clear
                    rest = sorted({owners[y_ if x_ in SL["parts"] else x_] for x_, y_ in hit})[:4]
                    break
                a = cand
                if on_string:
                    break
        for b, pr in pose(a).items():
            T[b] = pr
        for r_, tip_, free_ in tf:
            # (how far it has gone: up, for what hangs on its rails; along them, for a trolley on level ones)
            moved_ = float(-(uw * a)[1]) if SL["down"] > 0.2 else float(a)
            logs[r_["name"]].append((q, free_, moved_, short_of(a, r_, tip_, free_) < -0.3, 0.0,
                                     r_["turned"].get(q, 0.0), 0.0, SL["rails"], rest, SL["down"] > 0.2))
    return len(out), None


def tether_rows(tethers, state, recs, shown, done, owners) -> list:
    """A row for each string that holds a hanging part: how far its drum turned, how far what it holds swung,
    and where along the way it was taut."""
    rows = []
    by = {r["name"]: r for r in recs}
    for h, ts in tethers.items():
        lg = [x for x in state["log"].get(h, []) if done is None or abs(x[0]) <= abs(done) + 1e-9]
        held = {x[0]: x[1] for x in state.get("held", {}).get(h, [])}
        shorts = {x[0]: (x[2] if len(x) > 2 else {}) for x in state.get("held", {}).get(h, [])}
        if not lg:
            continue
        for t in ts:
            G, rec = t["G"], by.get(t["name"])
            row = dict(name=t["name"], wound_on=G["drum"]["part"], holds=G["load"]["part"],
                       it_swings_deg=round(math.degrees(lg[-1][1] - lg[0][1]), 1))
            if G["drum"]["u"] is not None and rec is not None and rec.get("turned"):
                row["drum_turned_deg"] = round(math.degrees(rec["turned"].get(lg[-1][0], 0.0)), 1)
                row["per_turn_of_the_drum_ldu"] = round(2 * math.pi * G["drum"]["r"], 1)
            taut = [x[0] for x in lg if t["name"] in held.get(x[0], ())]
            give = max((-shorts.get(x[0], {}).get(t["name"], 0.0) for x in lg if t["name"] in held.get(x[0], ())), default=0.0)
            if give > 0.3:
                # two strings on one part: the shorter one sets where it stands, the other follows within this
                row["within_ldu"] = round(give, 1)
            if len(taut) == len(lg):
                row["taut"] = "all the way"
            elif taut:
                row["taut"] = f"from {shown(taut[0])} to {shown(taut[-1])}"
                row["slack"] = ("the rest of the way what it holds rests on something or hangs plumb: the string "
                                "is slack there")
            else:
                row["slack"] = "all the way: what it holds rests on something or hangs plumb without it"
            rows.append(row)
    return rows


def rod(a, b, colour: int = 0, radius: float = 1.2):
    """A thin straight rod from a to b as something to draw (an LDraw cylinder primitive, scaled): no part."""
    from .document import Instance
    v = np.asarray(b, float) - np.asarray(a, float)
    ln = float(np.linalg.norm(v))
    if ln < 0.5:
        return None
    y = v / ln
    x = np.cross(y, [1.0, 0, 0] if abs(y[0]) < 0.9 else [0, 0, 1.0])
    x = x / float(np.linalg.norm(x))
    z = np.cross(x, y)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x * radius, v, z * radius, np.asarray(a, float)
    return Instance("4-4cylc.dat", colour, M, (), 0, 0, True, "decor")


def segments(s, mech, insts, owners, T=None, model=None, colour: int = 0, radius: float = 1.2, named=None,
             trim: float = 12.0) -> list:
    """The strings as things to draw at pose T: each straight stretch a thin closed cylinder (an LDraw
    primitive, scaled), from the drum over the guides to the load. Not parts: role "decor"."""
    from .document import Instance
    mdl = s.model(model)
    s._poses(mdl)
    sts = getattr(mdl, "strings", {})
    T = T or {}
    out = []
    for name, st in sts.items():
        try:
            G = geometry(s, mech, insts, owners, name, st, model)
        except KeyError:
            continue
        pts = [_at(T, G["drum"]["body"], G["drum"]["p"])] + [_at(T, g["body"], g["p"]) for g in G["guides"]]
        L = G["load"]
        tie = _at(T, L["body"], L["tie"]) if not L["free_piece"] else \
            (L["tie"] + T[L["bodies"][0]][1] if L["bodies"] and L["bodies"][0] in T else L["tie"])
        pts.append(np.asarray(tie, float))
        if G["drum"]["u"] is not None and len(pts) >= 2:
            # it leaves the drum at the hub's rim, on the side towards where it goes
            d = pts[1] - pts[0]
            d = d - G["drum"]["u"] * float(d @ G["drum"]["u"])
            n = float(np.linalg.norm(d))
            if n > 1e-6:
                side = np.cross(G["drum"]["u"], d / n) * (1.0 if G["winds"] > 0 else -1.0)
                pts[0] = pts[0] + side * G["drum"]["r"]
        for a, b in zip(pts[:-1], pts[1:]):
            v = b - a
            ln = float(np.linalg.norm(v))
            if ln < 0.5:
                continue
            y = v / ln
            x = np.cross(y, [1.0, 0, 0] if abs(y[0]) < 0.9 else [0, 0, 1.0])
            x = x / float(np.linalg.norm(x))
            z = np.cross(x, y)
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x * radius, v, z * radius, a
            out.append(Instance("4-4cylc.dat", colour, M, (), 0, 0, True, "decor"))
            if named is not None and ln > 2 * trim + 4.0:
                # (for the look at what it runs through: without the ends - the string is drawn to the middle
                # of what it runs over and is tied to, through the axle a bush sits on, the tile beside a pin)
                M2 = M.copy()
                M2[:3, 1], M2[:3, 3] = v * (1 - 2 * trim / ln), a + y * trim
                named.append((name, G, a + y * trim, b - y * trim, Instance("4-4cylc.dat", colour, M2, (), 0, 0, True, "decor")))
    return out


def runs_into(s, mech, insts, owners, poses, model=None) -> dict:
    """The parts a string's straight stretches pass through - a string is no part, and nothing else notices
    a rope drawn through a brick. poses: [(label, T, the instances at that pose)]. Returns
    {string: [(part id, label of the first pose it is in the way at)]}: not what the string is wound on, runs
    over or is tied to, nor what is joined rigidly to those at the place."""
    from .collide import Collider
    scope = mech.scope
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    key = lambda ins: s.an._key(scope, ins.part)
    solid = [k for k, i in enumerate(insts) if i.role in ("part", "chain") and scope.flat(i.part) is not None
             and len(scope.flat(i.part).tris)]
    box0 = {}
    for k in solid:
        lo, hi = scope.flat(insts[k].part).bbox()
        box0[k] = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    out = {}
    for label, T, P in poses:
        named = []
        # (a thin thread, tested unshrunk: the test's own margin would be taken off the ends of each stretch)
        segments(s, mech, insts, owners, T, model, radius=0.6, named=named)
        for name, G, a, b, seg in named:
            mine = {G["drum"]["k"], G["load"]["k"]} | {g["k"] for g in G["guides"]}
            own = {owners[k].split(".")[0] for k in mine}
            lo_s, hi_s = np.minimum(a, b) - 2.0, np.maximum(a, b) + 2.0
            for k in solid:
                if k in mine or owners[k].split(".")[0] in own:
                    continue
                c = box0[k] @ P[k].m[:3, :3].T + P[k].m[:3, 3]
                if (c.min(0) > hi_s).any() or (c.max(0) < lo_s).any():
                    continue
                try:
                    hit = col.test(seg, P[k], key(seg), key(insts[k]), delta=0.0) is not None
                except Exception:
                    hit = False
                if hit and not any(pid == owners[k] for pid, _ in out.get(name, [])):
                    out.setdefault(name, []).append((owners[k], label))
    return out
