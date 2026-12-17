"""What each part of the library offers a designer who is looking for something to do a job: which kinds of
connector it has (studs, stud holes, pin holes, axle holes, pins, axles, bars, clips, hinges, balls ...), whether
it is a gear, a worm or a rack and with how many teeth, and - for a gear - whether it turns freely on an axle (a
round hole on its own axis) or is fixed to one (a cross hole). Written to src/brickcad/data/part_features.json:
{part: {"k": {kind: count}, "g": [kind, teeth...], "free": 1}}. parts_search(has=[...]) reads it.
From the LDraw library and its connector data (LDCad shadow library + brickcad's overlay) alone.
usage: python scripts/build_part_features.py [processes]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOOTHY = ("gear", "worm", "rack", "differential", "turntable", "sprocket")


def work(names):
    import numpy as np
    from brickcad.gears import Gears
    from brickcad.session import Session
    s = Session.new("f")
    gears = Gears(s.an)

    class Ins:
        pass
    out = {}
    for name, title in names:
        try:
            cs = s.connectors(name + ".dat")
        except Exception:
            continue
        row = {}
        kinds = {}
        for c in cs:
            kinds[c["what"]] = kinds.get(c["what"], 0) + 1
        if kinds:
            row["k"] = kinds
        if any(w in title.lower() for w in TOOTHY):
            ins = Ins()
            ins.part, ins.m = name + ".dat", np.eye(4)
            try:
                g = gears.of(ins, None)
            except Exception:
                g = None
            if g is not None:
                row["g"] = [g.kind] + [int(r.n) for r in g.rings]
                if g.kind == "gear":
                    a = np.asarray(g.axis, float)
                    a = a / max(float(np.linalg.norm(a)), 1e-9)
                    on_axis = lambda c: abs(abs(float(np.asarray(c["axis"], float) @ a)) - 1) < 1e-3 and \
                        float(np.linalg.norm(np.cross(np.asarray(c["at"], float) - np.asarray(g.center, float), a))) < 1.0
                    rnd = any(c["what"] == "pin hole" and on_axis(c) for c in cs)
                    crs = any(c["what"] == "axle hole" and on_axis(c) for c in cs)
                    if rnd and not crs:
                        row["free"] = 1
                    elif crs:
                        row["fixed"] = 1
        if row:
            out[name.lower()] = row
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    from brickcad.catalog import Catalog
    from brickcad.ldraw import Library
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    cat = Catalog(Library())
    names = [(e["part"], e["title"]) for e in cat.entries
             if not (e["title"].startswith(("~", "_", "=")) or "Obsolete" in e["title"] or "Moved to" in e["title"]
                     or "Sticker" in e["title"] or "Pattern" in e["title"])]
    chunks = [names[i::procs * 8] for i in range(procs * 8)]
    with mp.Pool(procs) as pool:
        res = pool.map(work, chunks, chunksize=1)
    out = {}
    for r in res:
        out.update(r)
    dst = ROOT / "src" / "brickcad" / "data" / "part_features.json"
    dst.write_text(json.dumps(dict(source="LDraw library, LDCad shadow library, brickcad overlay", parts=dict(sorted(out.items()))),
                              separators=(",", ":")))
    gears_ = {p: r for p, r in out.items() if "g" in r}
    print(len(names), "parts looked at,", len(out), "with connectors or teeth,", len(gears_), "toothed,",
          sum(1 for r in gears_.values() if r.get("free")), "gears free on an axle ->", dst, f"{dst.stat().st_size // 1024} KB")
    for p in ("6573", "3648b", "6542b", "4716", "3743", "3001", "32524", "99010", "18938"):
        print("  ", p, out.get(p))
