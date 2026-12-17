"""Gear changing: a driving ring on its shaft between gears that turn free on that shaft. Which of them the ring
holds to the shaft as the model stands, and what the train does with the rings in each of their positions.

A ring turns with its shaft and slides along it, half a stud either way from the middle: its teeth go into the
clutch of the gear on that side, and the gear then turns with the shaft. In the middle it holds neither. The
official files draw a ring where their author left it - in the middle mostly, in one of its gears now and then;
shift() notes another position without moving anything in the drawing."""
from __future__ import annotations

import itertools
import re

import numpy as np

from .ldraw import base_name

# a driving ring: its axis in the part's own frame (0 x, 1 y, 2 z), half its length along it
RINGS = {"18947": (2, 28.0), "6539": (2, 20.0)}
# gears a ring's teeth go into: axis, the faces along it, which of the faces have the clutch
CLUTCH = {"18946": (2, -10.0, 10.0, "both"), "35185": (2, -10.0, 10.0, "both"), "81346": (2, -10.0, 10.0, "both"),
          "2471": (2, -10.0, 10.0, "both"), "6542a": (2, -10.0, 10.0, "hi"), "6542b": (2, -10.0, 10.0, "hi")}
# a sleeve between a ring and a gear further off, its teeth in that gear's clutch: the two turn as one
EXTENSIONS = {"32187": (2, -20.0, 9.0), "35186": (2, -18.0, 10.0)}
# what moves a ring (looked for near it, to say whether anything does)
CATCHES = {"6641", "51149", "35188", "4159"}
# ... and a gear lever whose own foot goes between two rings (the four-speed lever in its gate, 8880): which ring
# it moves depends on the lane it stands in
LEVERS = {"6549"}
# LDU between a ring's end and a clutch face with the ring in the middle, and how far it goes either way from
# there (107 rings in 46 official files: 18947 stands 2 off each gear, 6539 against them; drawn in a gear it
# is 10 further on - 8 and 10 LDU in)
MIDDLE = {"18947": 2.0, "6539": 0.0}
TRAVEL = 10.0
NOTCH = 2.5         # pushed to within this of a notch, the ring clicks into it
# what a ring slides on
JOINERS = {"18948", "26287", "6538", "6538a", "6538b", "6538c"}
NOTCHED = {"18948", "26287"}        # the joiners of the ring 18947: its notches take the ring home (26287's title
#                                     does not say "ridges": 42107's ring was left 0.2 LDU short of its gear's end)
IN_GEAR = 3.0       # LDU the ring's teeth are in a gear's clutch at least: it holds the gear
REACH = 13.0        # a clutch face this far from the ring's end at most can be reached (a ring goes 10 either
#                     way, and may be drawn in the gear on its other side)
DEEP = 12.0         # ... and one the ring is drawn further into than this is no clutch it sits in
NEAR_CATCH = 61.0   # a changeover catch within this of the ring's middle is taken for the one that moves it
#                     (three studs and a little: the catches of 42043 and 42110 stand 60.008 from their rings,
#                     and each ring "had no changeover catch near it")
MOST = 4000         # positions gone through for one table
SCREW_DRIVEN = 0.005        # turns of an actuator's screw for one of the input from which the input drives it


def stem(ins) -> str:
    return base_name(ins.part).removesuffix(".dat").lower()


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _on_axis(ins, tab, o, d):
    """A part of table `tab` on the line through o along d: (where its middle is along d, its two faces along
    d, whether its own axis points along d or against it) - or None."""
    ax, lo, hi = tab[:3]
    e = _unit(ins.m[:3, ax])
    c = float(e @ d)
    if abs(c) < 0.999:
        return None
    v = ins.m[:3, 3] - o
    a = float(v @ d)
    if float(np.linalg.norm(v - a * d)) > 1.5:
        return None
    sg = 1.0 if c > 0 else -1.0
    f = sorted((a + sg * lo, a + sg * hi))
    return a, f[0], f[1], sg


def sites(insts) -> list:
    """The driving rings of a model and what each can hold: a list of
    dict(ring, axis, at, sides={"+": side, "-": side}, drawn) - a side: dict(first: the part the ring's teeth go
    into, unit: the parts that turn as one with it (a sleeve and the gear behind it), gear: the toothed one,
    gap: LDU between the ring's end and that part's face as drawn (negative: in it), wrong_way: its clutch is on
    its other face as drawn - said, and no more: half the old one-faced gears of the official files are drawn
    with their smooth face to the ring). drawn: the side the ring is drawn in, or None for the middle."""
    rings = [k for k, i in enumerate(insts) if i.role == "part" and stem(i) in RINGS]
    if not rings:
        return []
    cand = [(k, stem(i)) for k, i in enumerate(insts) if i.role == "part" and (stem(i) in CLUTCH or stem(i) in EXTENSIONS)]
    catches = [k for k, i in enumerate(insts) if i.role == "part" and (stem(i) in CATCHES or stem(i) in LEVERS)]
    out = []
    for k in rings:
        ax, half = RINGS[stem(insts[k])]
        d = _unit(insts[k].m[:3, ax])
        o = insts[k].m[:3, 3].copy()
        found = {"+": [], "-": []}
        for j, st in cand:
            tab = CLUTCH.get(st) or EXTENSIONS[st]
            r = _on_axis(insts[j], tab, o, d)
            if r is None:
                continue
            a, flo, fhi, sg = r
            side = "+" if a > 0 else "-"
            gap = (flo if a > 0 else -fhi) - half
            found[side].append((gap, j, st, flo, fhi, sg))
        sides = {}
        for side, rows in found.items():
            rows.sort(key=lambda x: x[0])
            near = [x for x in rows if -DEEP <= x[0] <= REACH]
            if not near:
                continue
            gap, j, st, flo, fhi, sg = near[0]
            unit, gear, wrong = [j], None, False
            if st in CLUTCH:
                gear = j
                has = CLUTCH[st][3]
                # its near face is its own "lo" face when its axis points away from the ring
                near_is_lo = (sg > 0) == (side == "+")
                wrong = has != "both" and (has == "lo") != near_is_lo
            else:
                # the gear whose clutch the sleeve's far end sits in
                far = fhi if side == "+" else -flo
                for g2, j2, st2, flo2, fhi2, sg2 in rows:
                    if st2 in CLUTCH and j2 != j:
                        near2 = flo2 if side == "+" else -fhi2
                        if -DEEP <= near2 - far <= 3.0:
                            unit.append(j2)
                            gear = j2
                            break
            sides[side] = dict(first=j, unit=unit, gear=gear, gap=round(float(gap), 2), wrong_way=wrong)
        drawn = [sd for sd, x in sides.items() if x["gap"] <= -IN_GEAR]
        near_c = [c for c in catches if float(np.linalg.norm(insts[c].m[:3, 3] - o)) <= NEAR_CATCH]
        # how far the ring is drawn from its middle (toward "+"), and how far it can go from where it is drawn
        gp, gm = sides.get("+", {}).get("gap"), sides.get("-", {}).get("gap")
        mid = MIDDLE.get(stem(insts[k]), 0.0)
        off = (gm - gp) / 2.0 if gp is not None and gm is not None else mid - gp if gp is not None else \
            gm - mid if gm is not None else 0.0
        out.append(dict(ring=k, axis=d, at=o, sides=sides, drawn=drawn[0] if len(drawn) == 1 else None,
                        both=len(drawn) == 2, catches=near_c, off=float(off),
                        travel=(-max(0.0, TRAVEL + off), max(0.0, TRAVEL - off))))
    return out


def carriers(sel, insts, joints) -> None:
    """What each ring slides on: the part it is joined to that is none of its gears - its joiner. Sets
    site["carrier"] (None for a ring joined to nothing)."""
    for st in sel:
        k = st["ring"]
        units = {j for x in st["sides"].values() for j in x["unit"]}
        best = None
        for j in joints:
            if k not in (j.a, j.b):
                continue
            o = j.b if j.a == k else j.a
            if o in units or insts[o].role != "part" or stem(insts[o]) in RINGS:
                continue
            rank = 0 if stem(insts[o]) in JOINERS else 1
            if best is None or rank < best[0]:
                best = (rank, o)
        st["carrier"] = best[1] if best else None


def sliders(sel) -> list:
    """The rings as sliders on what carries them, (ring, carrier, direction, point, lo, hi, kind): each goes
    from where it is drawn to its home in the gear on either side. It turns with its carrier; the gear it
    stands in turns with it and lets it slide out again (a slider with no ends)."""
    out = []
    for st in sel:
        c = st.get("carrier")
        if c is None:
            continue
        lo, hi = st["travel"]
        out.append((st["ring"], c, st["axis"], st["at"], lo, hi, "ring"))
        sd = st.get("engaged")
        if sd:
            out.append((st["ring"], st["sides"][sd]["first"], st["axis"], st["at"], None, None, "ring in its gear"))
    return out


def stands_after(st, x: float):
    """The side a ring stands in once it has slid x LDU along its axis from where it is drawn (None: in no
    gear), and how deep its teeth are in that gear."""
    for sd, sg in (("+", 1.0), ("-", -1.0)):
        if sd in st["sides"]:
            gap = st["sides"][sd]["gap"] - sg * x
            if gap <= -IN_GEAR:
                return sd, round(-gap, 1)
    return None, 0.0


def settle(site, owners, notes) -> None:
    """Where the ring stands: as noted (shift()), else as drawn. Sets site["engaged"] (a side or None),
    site["noted"] and, for a note that names nothing the ring can hold, site["stale"]."""
    site["noted"] = False
    site["engaged"] = site["drawn"]
    note = (notes or {}).get(owners[site["ring"]])
    if note is None:
        return
    if note == "middle":
        site["engaged"], site["noted"] = None, True
        return
    for sd, x in site["sides"].items():
        if any(owners[j] == note for j in x["unit"]):
            site["engaged"], site["noted"] = sd, True
            return
    site["stale"] = note


def fixed(sel) -> list:
    """What the rings make one piece of, as they stand: a sleeve with the gear behind it always, a ring with
    the gear (or sleeve and gear) it is in."""
    out = []
    for st in sel:
        for sd, x in st["sides"].items():
            if len(x["unit"]) > 1:
                out.append(list(x["unit"]))
            if st.get("engaged") == sd and st.get("carrier") is None:
                # (a ring on a carrier slides: it holds its gear by a joint that lets it out again - sliders())
                out.append([st["ring"]] + list(x["unit"]))
    return out


def stands_still(mech, body) -> bool:
    """A body that is not the frame and that nothing can move, as the mechanism is built."""
    if body is None or body in mech.grounds:
        return False
    g = mech.group_of(body)
    if g is None:
        return True
    N = g.null0()[0]
    k = g.col[body]
    return N.shape[1] == 0 or float(np.abs(N[k:k + 6]).max()) < 1e-7


def _teeth(title: str):
    m = re.search(r"(\d+)\s*Tooth", title)
    return int(m.group(1)) if m else None


def rows(s, mech, insts, owners) -> list:
    """The rings for mechanism(): one row a ring."""
    out = []
    title = lambda k: s.an.title_of(insts[k], mech.scope)
    for st in getattr(mech, "selectors", []):
        k = st["ring"]
        b = mech.body_of(st["carrier"] if st.get("carrier") is not None else k)
        shaft = [owners[j] for j in (mech.all_parts(b) if b is not None else []) if j != k][:6]
        row = dict(ring=owners[k], what=f"{stem(insts[k])} {title(k)}".strip(), turns_with=shaft)
        can = {}
        for sd, x in sorted(st["sides"].items()):
            g = x["gear"]
            name = owners[g if g is not None else x["first"]]
            t = _teeth(title(g)) if g is not None else None
            txt = (f"{t} teeth" if t else title(x["first"])) + (f", through the sleeve {owners[x['first']]}" if len(x["unit"]) > 1 else "")
            if x["wrong_way"]:
                txt += " - drawn with its smooth face to the ring: its clutch is on its other face, turn the gear round when you build it"
            can[name] = txt
        row["can_hold"] = can
        if st.get("engaged"):
            x = st["sides"][st["engaged"]]
            g = owners[x["gear"] if x["gear"] is not None else x["first"]]
            row["stands"] = f"in {g}: that gear turns with the shaft" + (
                " (noted by shift(); the ring is drawn " + ("in the middle" if st["drawn"] is None else "elsewhere") + ")"
                if st["noted"] else " (as drawn)")
            row["holds"] = g
        else:
            row["stands"] = "in the middle: it holds no gear, each turns free on the shaft" + (
                " (noted by shift(); the ring is drawn in a gear)" if st["noted"] else "")
            row["holds"] = None
        if st.get("both"):
            row["drawn_in_both"] = "the ring is drawn with its teeth in the gears on both sides at once: one of them is a stud too near"
        if st.get("stale"):
            row["note_left_out"] = f"shift() had noted {st['stale']}, which the ring cannot hold as the model stands now"
        if not can:
            row["holds_nothing"] = "no gear with a clutch stands next to it on its shaft: it changes nothing"
        if not shaft:
            row["on_no_shaft"] = ("the ring is joined to nothing: it turns with no shaft, and a gear it stands in is "
                                  "held to nothing. It belongs on a ridged joiner (18948 or 26287; the old ring on 6538b)")
        row["moved_by"] = [owners[c] for c in st.get("catches", [])] or \
            "no changeover catch near it: say in your notes what moves it (a fork of your own reaching into its groove)"
        out.append(row)
    return out


def _null(A, tol=1e-9):
    A = np.atleast_2d(np.asarray(A, float))
    if A.shape[0] == 0 or A.shape[1] == 0:
        return np.eye(A.shape[1])
    u, sv, vt = np.linalg.svd(A, full_matrices=True)
    scale = max(float(sv[0]) if len(sv) else 0.0, 1.0)
    r = int(np.sum(sv > tol * scale))
    return vt[r:].T


def ratios(s, input, output, model=None, ground=None, rings=None, hold=None, rolling=False) -> dict:
    """What `output` does for one turn of `input` with the driving rings in each of their positions.
    rolling: with the wheels that stand on the table tied to it (motion._road_meshes)."""
    from . import motion
    from .kinematics import LC
    first = motion.build(s, model, ground)                       # (as it stands: for the ids, and the rings)
    owners0 = first[2]
    sel0 = getattr(first[0], "selectors", [])
    every = {owners0[st["ring"]]: "middle" for st in sel0}
    # (a model with no driving ring has the one row: what the output does for a turn of the input as the model
    # stands - a loader's crank for a turn of its tyre, the wheels on the road. It was refused, "the model has
    # no driving ring: gear_train() gives the ratio of a plain train" - which plans a train and measures none -
    # and a designer could not ask the one number its engine is there for)
    mech, insts, owners, rep, mname = motion.build(s, model, ground, shifts=every if sel0 else None, rolling=rolling)
    sel = mech.selectors
    ki, ko = motion._index(owners, str(input)), motion._index(owners, str(output))
    if ki is None or ko is None:
        raise KeyError(f"no part {input if ki is None else output!r}")
    bi, bo = mech.body_of(ki), mech.body_of(ko)
    if bi == bo:
        raise ValueError(f"{input} and {output} are one rigid piece: name two parts on different shafts")
    g = mech.group_of(bi)
    if g is None:
        raise ValueError(f"{input} cannot turn at all as the model is built (mechanism() says why)")
    N = g.null0()[0]
    n = N.shape[0]

    def spin_rows(b):
        k = g.col.get(b)
        if k is None:
            return np.zeros((3, n))
        r = np.zeros((3, n))
        r[:, k:k + 3] = np.eye(3) / LC
        return r

    held = []
    for h in hold or []:
        kh = motion._index(owners, str(h))
        if kh is None:
            raise KeyError(f"no part {h!r}")
        bh = mech.body_of(kh)
        k = g.col.get(bh)
        if k is not None:
            r = np.zeros((6, n))
            r[:, k:k + 6] = np.eye(6)
            held.append(r)
    want = None if not rings else {str(r) for r in rings}
    if want is not None:
        unknown = want - {owners[st["ring"]] for st in sel}
        if unknown:
            raise KeyError(f"no driving ring {sorted(unknown)}: the rings are {sorted(owners[st['ring']] for st in sel)}")
    # the rings of this train, each with the positions it can stand in: None (the middle) and its sides
    mine, fixed_rows, elsewhere = [], [], 0
    stands = {owners0[st["ring"]]: st for st in sel0}
    for st in sel:
        # (the ring turns with what carries it: its spin is its carrier's)
        rb = mech.body_of(st["carrier"] if st.get("carrier") is not None else st["ring"])
        opts = {}
        if st.get("carrier") is None and len(mech.all_parts(rb)) < 2:
            continue                                            # (a ring on no shaft holds a gear to nothing)
        for sd, x in st["sides"].items():
            fb = mech.body_of(x["first"])
            if fb == rb or (g.col.get(rb) is None and g.col.get(fb) is None):
                continue
            row = np.zeros((1, n))
            for b_, sg in ((fb, 1.0), (rb, -1.0)):
                k = g.col.get(b_)
                if k is not None:
                    row[0, k:k + 3] += sg * st["axis"]
            opts[sd] = (row, owners[x["gear"] if x["gear"] is not None else x["first"]])
        if not opts:
            if st["sides"]:
                elsewhere += 1
            continue
        rid = owners[st["ring"]]
        if want is not None and rid not in want:
            # left as it stands
            now = stands.get(rid, {}).get("engaged")
            if now in opts:
                fixed_rows.append(opts[now][0])
            continue
        mine.append((rid, opts))
    total = 1
    for _, opts in mine:
        total *= 1 + len(opts)
    if total > MOST:
        raise ValueError(f"{len(mine)} rings stand in {total} positions together: name the ones to go through in "
                         f"`rings` (the others stay as they stand) - they are {[r for r, _ in mine]}")
    WI, WO = spin_rows(bi), spin_rows(bo)
    base = (held + fixed_rows)
    # Linear actuators. What one moves - a boom, a stick, a bucket - is carried by all that slews and swings
    # under it, so its turning is never tied to one shaft: every row of an excavator's table read "neutral" for
    # the knob that drives its boom (the upper structure could slew, and - in the equations - the arms push
    # their screws round, which a lead screw's load never does). So: with every piston standing where it is
    # (the arms one rigid piece) - is the screw of an actuator geared to the input? And does that actuator's
    # piston, let go alone, move the output against the actuator's body?
    scr = list(getattr(g, "screws", None) or ())
    act = {}

    def actuators():
        if not act:
            off_ = list(g.screws_off)
            g.screws_off = list(scr)                    # (the screws' own rows out: the inputs are plain shafts)
            try:
                J_, _, G_, _ = g.build({})
                act["N"] = g._null(np.vstack([J_, G_]))
            finally:
                g.screws_off = off_
            c0 = g.mech.c0
            cen = lambda b_: c0.get(b_, c0.get(g.mech.ground, np.zeros(3)))
            act["turn"], act["still"], act["hold"] = [], [], []
            for sc in scr:
                u = np.asarray(sc.u, float)
                for b_ in {g.mech.body_of(sc.pc), sc.b}:        # the actuator's body and its piston where they are
                    kc_ = g.col.get(b_)
                    if kc_ is not None:
                        row = np.zeros((6, n))
                        row[:, kc_:kc_ + 6] = np.eye(6)
                        act["hold"].append(row)
                row = np.zeros(n)                       # the screw's turn in its nut
                g._spin(row, sc.a, u, 1.0)
                g._spin(row, sc.b, u, -1.0)
                act["turn"].append(row[None, :])
                row = np.zeros(n)                       # the piston against the screw, along the axis
                g._vel(row, sc.b, np.asarray(sc.p, float), cen(sc.b), u)
                g._vel(row, sc.a, np.asarray(sc.p, float), cen(sc.a), u, -1.0)
                act["still"].append(row[None, :])
        return act

    def through_actuator(rows_):
        A = actuators()
        N0, TURN, STILL = A["N"], A["turn"], A["still"]
        under = lambda rs: N0 @ _null(np.vstack(rs) @ N0) if rs else N0
        NF = under(rows_ + STILL)                       # every piston where it is
        if NF.shape[1] == 0:
            return None
        u_, sv, vt = np.linalg.svd(WI @ NF, full_matrices=True)
        if not len(sv) or sv[0] < 1e-9:
            return None
        x = vt[0] / sv[0]
        a = (WI @ NF) @ x
        na = float(np.linalg.norm(a))
        rank = lambda M: int(np.linalg.matrix_rank(M, tol=1e-7)) if M.size else 0
        # turned by the input: in the least motion that turns the input, the screw goes round with it. (That
        # nothing else can turn the screw is not asked: an arm free to swing on its pivot rolls the actuator's
        # gear round the one on the pivot's line. What that least motion turns by a hundredth of the screw it
        # drives is such rolling too, not a second function.)
        taus = [float(((TURN[i] @ NF) @ x)[0]) / LC / na for i in range(len(scr))]
        # ... and by how much, with the actuators' bodies and pistons held where they are altogether: an
        # arm that can sag takes a little of that least motion, its gears rolling (0.999 turns of the screw
        # for one of a knob geared 1 : 1 to it). Where the input still turns so, the screw's turns in that
        # motion are the number - for each screw that nothing left free turns, and where it is the number
        # above but for such rolling.
        NH = under(rows_ + STILL + A["hold"]) if A["hold"] else NF
        if NH.shape[1]:
            _, sh_, vh_ = np.linalg.svd(WI @ NH, full_matrices=True)
            if len(sh_) and sh_[0] > 1e-9:
                rh_ = int(np.sum(sh_ > 1e-9 * max(sh_[0], 1.0)))
                xh, fh = vh_[0] / sh_[0], vh_[rh_:].T
                ah = (WI @ NH) @ xh
                if float(ah @ a) < 0:
                    xh, ah = -xh, -ah
                nh = float(np.linalg.norm(ah))
                for i in range(len(scr)):
                    hi_ = TURN[i] @ NH
                    if not fh.shape[1] or float(np.abs(hi_ @ fh).max()) < 1e-7:
                        th_ = float((hi_ @ xh)[0]) / LC / nh
                        if abs(th_ - taus[i]) <= 0.02 * abs(taus[i]):
                            taus[i] = th_
        most = max((abs(t_) for t_ in taus), default=0.0)
        # moved by a piston: let go alone, it gives the output a way to move that it has not with all still
        ko_ = g.col.get(bo)
        W6 = np.zeros((6, n))
        if ko_ is not None:
            W6[:, ko_:ko_ + 6] = np.eye(6)
        for i in sorted(range(len(scr)), key=lambda i_: -abs(taus[i_])):
            sc, tau = scr[i], taus[i]
            if abs(tau) < max(SCREW_DRIVEN, 0.05 * most):
                break
            if bo not in (sc.b, mech.body_of(sc.pc)):
                Ni = under(rows_ + [s_ for j, s_ in enumerate(STILL) if j != i])
                if rank(W6 @ Ni) <= rank(W6 @ NF):
                    continue                            # (this piston does not move the output)
            if "a" not in ref:
                ref["a"] = a / na
            elif float(a @ ref["a"]) < 0:
                tau = -tau
            # (which way round is positive: the first row that drives through this actuator, as with two
            # shafts that are not parallel)
            tau *= ref.setdefault("screws", {}).setdefault(i, 1.0 if tau >= 0 else -1.0)
            ldu = abs(sc.lead * tau)
            return dict(result="drives", turns_per_turn=round(tau, 5),
                        **({"ratio": motion._ratio(tau)} if motion._ratio(tau) else {}),
                        actuator=owners[sc.pc], piston_ldu_per_turn=round(ldu, 3),
                        says=f"through the linear actuator {owners[sc.pc]}: its screw makes {abs(tau):.4g} turns for "
                             f"one of the input - {ldu:.3g} LDU of piston - and that moves the output (how far it "
                             f"swings: drive()). `turns_per_turn` is the screw's; the other actuators stand as they are")
        return None

    def one(combo):
        rows_ = list(base) + [opts[sd][0] for (_, opts), sd in zip(mine, combo) if sd is not None]
        Nx = N @ _null(np.vstack(rows_) @ N) if rows_ else N
        if Nx.shape[1] == 0:
            return dict(result="locked", says="nothing can turn")
        wi, wo = WI @ Nx, WO @ Nx
        u, sv, vt = np.linalg.svd(wi, full_matrices=True)
        if not len(sv) or sv[0] < 1e-9:
            return dict(result="locked", says="the input cannot turn")
        r = int(np.sum(sv > 1e-9 * max(sv[0], 1.0)))
        free = vt[r:].T                                 # the motions that leave the input still
        if free.shape[1] and float(np.abs(wo @ free).max()) > 1e-7:
            act = through_actuator(rows_) if scr else None
            if act is not None:
                return act
            return dict(result="neutral", says="the output is not tied to the input: each can turn while the "
                                               "other stands")
        x = vt[0] / sv[0]                               # one radian of the input about its own axis
        a, b = wi @ x, wo @ x
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if "a" not in ref:
            ref["a"] = a / na                           # (which way round "one turn of the input" is: the same
        elif float(a @ ref["a"]) < 0:                   # in every row)
            a, b = -a, -b
        if nb < 1e-9 * max(na, 1.0):
            return dict(result="neutral", turns_per_turn=0.0, says="the input turns, the output stands")
        if "b" not in ref:
            # parallel shafts: the sign is the true one (negative: the other way round); else the first row
            # that drives is called positive, and the others are told against it
            ref["parallel"] = abs(float(a @ b)) / (na * nb) > 0.999
            ref["b"] = ref["a"] if ref["parallel"] else b / nb
        k = nb / na * (1.0 if float(b @ ref["b"]) >= 0 else -1.0)
        return dict(result="drives", turns_per_turn=round(k, 5), **({"ratio": motion._ratio(k)} if motion._ratio(k) else {}))

    ref = {}
    table = []
    for combo in itertools.product(*[[None] + sorted(opts) for _, opts in mine]):
        pos = {rid: ("middle" if sd is None else opts[sd][1]) for (rid, opts), sd in zip(mine, combo)}
        table.append(dict(rings=pos, **one(combo)))
    now = tuple(stands.get(rid, {}).get("engaged") for rid, _ in mine)
    for row, combo in zip(table, itertools.product(*[[None] + sorted(opts) for _, opts in mine])):
        if combo == now:
            row["as_it_stands"] = True
    speeds = sorted({abs(r["turns_per_turn"]) for r in table if r["result"] == "drives"})
    out = dict(input=str(input), output=str(output), rings=[rid for rid, _ in mine], positions=len(table),
               drives=sum(r["result"] == "drives" for r in table), neutral=sum(r["result"] == "neutral" for r in table),
               locked=sum(r["result"] == "locked" for r in table),
               speeds=speeds,
               **({} if ref.get("parallel", True) else {"signs": "the two shafts are not parallel: a negative row "
                  "only says that the output turns the other way than in the first row that drives"}),
               **({"screw_signs": "through an actuator: a negative row only says that its screw turns the other "
                   "way than in the first row that drives through that actuator"} if ref.get("screws") else {}),
               table=table,
               what="one row a combination of ring positions (`rings`: the gear each ring holds, or \"middle\"). "
                    "\"drives\": the output makes `turns_per_turn` turns for one of the input (negative: the other "
                    "way round, for parallel shafts); \"neutral\": the output is not tied to the input, or stands "
                    "while it turns (every row neutral: a differential lies between - name the shaft before it, or "
                    "hold=[the other side]). An output moved by a linear actuator (`actuator` in the row): "
                    "`turns_per_turn` is its screw's, `piston_ldu_per_turn` what the piston goes; "
                    "\"locked\": two ratios are held at once, nothing can turn - a gearbox "
                    "must not let its lever reach such a combination. Whether your lever can reach a combination, "
                    "or only one ring at a time, is not looked at: that is the catches' and the gate's doing")
    if getattr(mech, "road", None):
        out["rolling"] = mech.road
    if elsewhere:
        out["rings_elsewhere"] = elsewhere
    if not mine:
        out["note"] = ("no ring of this train has a gear it can hold: the table has the one row" if sel0 else
                       "the model has no driving ring: the table has the one row, the train as it stands")
    return out
