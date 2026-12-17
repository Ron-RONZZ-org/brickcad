"""A string of flags hung between two studs (round 34: "a string-of-flags part" was the market street's most
missed - its designer found the braided string 14225 joined only when its ends stood 30 studs apart, dead
straight).

The string is one of the braided strings with end studs - 11, 21, 31 or 41 studs long (76384, 75924, 14225,
71149) - drawn as LDraw's own files draw them, out of their flexible sections: an end stud (71149k01, a round
1 x 1 piece with a stud on top and a hole beneath) on each of the two studs, and the braided segments (71149k02,
6 LDU each, as many as the straight part has) hanging between them in a catenary - a real string as long as the
part, its sag what that length gives. It is a generated submodel standing for the part (the parts list counts it
once, as that part); like a hose laid by flex() it takes no part in the checks.

The flags (by default 44676a, the 2 x 2 trapezoid with a thin clip) go on it by their clips, hanging down,
evenly along it; they are parts like any other, in a submodel of their own, noted as meant to hang loose (they
hold on the string, which the checks do not see): they are in the parts list and the collision check."""
from __future__ import annotations

import math

import numpy as np

# length in studs -> (part, segments, LDU from an end stud to the first segment), as the straight parts lay them
STRINGS = {11: ("76384", 31, 10.0), 21: ("75924", 65, 8.0), 31: ("14225", 98, 9.0), 41: ("71149", 131, 10.0)}
END, SEG = "71149k01.dat", "71149k02.dat"
PITCH = 6.0                 # LDU between segments
DROP = 1.5                  # the braid's line under an end stud's origin
END_UP = 6.0                # an end stud's origin over the middle of the stud it sits on (its body 8 LDU tall)


def catenary(h: float, dv: float, S: float):
    """The curve a string of length S hangs in between two points h LDU apart across and dv LDU lower at the
    second (y down): (a, x0) with height up y(x) = a (cosh((x - x0) / a) - cosh(x0 / a)) from the first point -
    or None where the string is too short to reach."""
    chord = math.hypot(h, dv)
    if S < chord - 0.5:
        return None
    if h < 1e-6:
        return None
    k = math.sqrt(max(S * S - dv * dv, 0.0))
    if k <= h * (1.0 + 1e-9):
        return (1e9, h / 2.0)                    # as good as straight
    lo, hi = 1e-3, 1e9
    for _ in range(200):
        a = math.sqrt(lo * hi)
        if 2.0 * a * math.sinh(min(h / (2.0 * a), 700.0)) > k:
            lo = a
        else:
            hi = a
    a = math.sqrt(lo * hi)
    up = -dv                                     # (y down in LDraw: the rise from the first point to the second)
    x0 = h / 2.0 - a * math.atanh(max(-0.999999, min(0.999999, up / S)))
    return a, x0


def along(a: float, x0: float, h: float, s: float):
    """(x across, height up) of the point at arc length s from the first end, and the curve's slope there."""
    if a >= 1e8:
        x = s
        return x, 0.0, 0.0
    x = x0 + a * math.asinh(s / a - math.sinh(x0 / a))
    y = a * (math.cosh((x - x0) / a) - math.cosh(x0 / a))
    return x, y, math.sinh((x - x0) / a)


def frame(t, down=(0.0, 1.0, 0.0)):
    """A rotation whose x is the string's way t and whose y the side of it toward the ground."""
    t = np.asarray(t, float)
    t = t / np.linalg.norm(t)
    d = np.asarray(down, float)
    n = d - (d @ t) * t
    n = n / max(np.linalg.norm(n), 1e-9)
    z = np.cross(t, n)
    return np.stack([t, n, z], 1)


def lay(pa, pb, length: int):
    """The end studs' and segments' poses of a string of `length` studs whose end studs sit with their origins at
    pa and pb (world, y down), and its sag: ([(part, 4x4)], sag in LDU, arc) - or a ValueError where it is too
    short."""
    part, n_seg, gap = STRINGS[length]
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    d = pb - pa
    dh = np.array([d[0], 0.0, d[2]])
    span = float(np.linalg.norm(dh))
    if span < 2 * gap + 20.0:
        raise ValueError(f"the two studs are {span / 20:.1f} studs apart across: a string wants them further apart")
    u = dh / span
    S = PITCH * (n_seg - 1)
    a0 = pa + np.array([0.0, DROP, 0.0]) + gap * u
    b0 = pb + np.array([0.0, DROP, 0.0]) - gap * u
    h = span - 2 * gap
    dv = float(b0[1] - a0[1])
    cat = catenary(h, dv, S)
    if cat is None:
        raise ValueError(f"{'an' if length in (11, 18) else 'a'} {length}-stud string ({part}) reaches {(S + 2 * gap) / 20 + 1:.1f} studs from end to end "
                         f"and these end studs are {math.hypot(span, dv) / 20 + 1:.1f} apart")
    a, x0 = cat
    out = []
    Ma = np.eye(4)
    Ma[:3, :3] = np.stack([u, [0.0, 1.0, 0.0], np.cross(u, [0.0, 1.0, 0.0])], 1)
    Ma[:3, 3] = pa
    Mb = np.eye(4)
    Mb[:3, :3] = np.stack([-u, [0.0, 1.0, 0.0], np.cross(-u, [0.0, 1.0, 0.0])], 1)
    Mb[:3, 3] = pb
    out.append((END, Ma))
    sag = 0.0
    for i in range(n_seg):
        x, y, slope = along(a, x0, h, PITCH * i)
        p = a0 + x * u + np.array([0.0, -y, 0.0])
        # (the chord's height there, to tell the sag by)
        y_chord = a0[1] + (dv * x / h if h > 0 else 0.0)
        sag = max(sag, float(p[1] - y_chord))
        t = u + np.array([0.0, -slope, 0.0])
        M = np.eye(4)
        M[:3, :3] = frame(t)
        M[:3, 3] = p
        out.append((SEG, M))
    out.append((END, Mb))
    return out, sag, dict(a=a, x0=x0, h=h, u=u, a0=a0, S=S)


def arc_at_x(arc: dict, x: float) -> float:
    """The arc length from the string's first segment to where it is x LDU across from it."""
    a, x0 = arc["a"], arc["x0"]
    if a >= 1e8:
        return float(x)
    return float(a * (math.sinh((x - x0) / a) + math.sinh(x0 / a)))


def point_at(arc: dict, s: float):
    """The braid's line and its way at arc length s from its first segment."""
    x, y, slope = along(arc["a"], arc["x0"], arc["h"], s)
    p = arc["a0"] + x * arc["u"] + np.array([0.0, -y, 0.0])
    t = arc["u"] + np.array([0.0, -slope, 0.0])
    return p, t / np.linalg.norm(t)


def flag_poses(arc: dict, n: int, clip_axis, body_dir, clip_mid, clip_span: float):
    """n flags hung evenly along the string by their clips: each a 4x4 whose clip line lies on the braid's line
    and whose body hangs down from it. clip_axis / body_dir / clip_mid: the flag's clip line, the way its cloth
    goes from it and the middle of its clip, in its own frame."""
    S = arc["S"]
    margin = clip_span / 2.0 + 26.0          # (a stud and more from each end: a flag by a post runs into it)
    if n <= 0 or S < 2 * margin:
        return []
    # (the margin across, not along the string: a string that sags drops steeply from its ends, and a flag a
    # margin along it from an end hung against the post - round 34's poles)
    s_lo, s_hi = arc_at_x(arc, margin), arc_at_x(arc, arc["h"] - margin)
    if s_hi - s_lo < clip_span:
        return []
    n = min(n, max(1, int((s_hi - s_lo) // (clip_span + 4.0))))
    ca = np.asarray(clip_axis, float)
    ca = ca / np.linalg.norm(ca)
    bd = np.asarray(body_dir, float)
    bd = bd - (bd @ ca) * ca
    bd = bd / np.linalg.norm(bd)
    third = np.cross(ca, bd)
    L = np.stack([ca, bd, third], 1)            # the flag's own clip, cloth and across
    out = []
    for j in range(n):
        s = s_lo + (s_hi - s_lo) * ((j + 0.5) / n)
        p, t = point_at(arc, s)
        F = frame(t)                             # string's way, down, across
        R = F @ L.T
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = p - R @ np.asarray(clip_mid, float)
        out.append(M)
    return out
