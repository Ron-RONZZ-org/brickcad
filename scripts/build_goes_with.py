"""Which parts go with which: from the official models (LDraw OMR), every pair of parts joined by something more
particular than a stud, a pin or an axle - a hinge, a clip, a ball, glass or a door in its frame, a tyre on
its rim, a tread on its sprocket, a wheel on its pin - counted by part number. Written to src/brickcad/data/goes_with.json:
{part: [[other part, kind of joint, pairs seen, models seen in], ...]}, the commonest first.
The answer to "which door fits this frame", "which glass", "which tyre", "which wheel goes on this holder": what the
sets themselves do.
usage: python -I scripts/build_goes_with.py [processes]   (reads corpus/omr, dev tree on the path)"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PLAIN = {"stud", "pin", "axle", "bar", "align", "gear", "contact"}      # joints that say nothing about a pairing


def work(path):
    from brickcad.analysis import Analyzer
    from brickcad.document import Document
    from brickcad.ldraw import Library, base_name
    global _LIB, _AN
    try:
        _LIB
    except NameError:
        _LIB = Library()
        _AN = Analyzer(_LIB)
    out = collections.Counter()
    try:
        d = Document.load(_LIB, path)
        inst = d.instances()
        if len(inst) > 6000:
            return {}
        r = _AN.check(inst, d.scope, depth=False)
    except Exception:
        return {}

    def name(k):
        n = base_name(inst[k].part).lower()
        n = n[:-4] if n.endswith(".dat") else n
        f = _LIB.file(n + ".dat")
        for _ in range(4):                       # a part renumbered since the model was made: its present number
            if f is None or not f.alias_of or _LIB.file(f.alias_of) is None:
                break
            n = f.alias_of[:-4].lower()
            f = _LIB.file(f.alias_of)
        return n
    def wheel(k):
        f = _LIB.file(name(k) + ".dat")
        t_ = (f.title if f else "").lstrip("~")
        return t_.startswith("Wheel") and "Holder" not in t_
    for j in r.joints:
        kind = j.kind
        if kind == "bar" and (wheel(j.a) or wheel(j.b)):
            kind = "wheel"                      # a wheel on its pin: which wheels go on which holder (and the other way)
        if kind in PLAIN:
            continue
        a, b = sorted((name(j.a), name(j.b)))          # one row a pair, whichever of the two the joint names first
        if a == b and kind in ("clip",):
            continue
        out[(a, b, kind)] += 1
    return {f"{a}|{b}|{k}": n for (a, b, k), n in out.items()}


if __name__ == "__main__":
    import multiprocessing as mp
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    files = sorted(str(p) for p in (ROOT / "corpus" / "omr").glob("*.mpd"))
    with mp.Pool(procs, maxtasksperchild=40) as pool:
        res = pool.map(work, files, chunksize=4)
    pairs, models = collections.Counter(), collections.Counter()
    for r in res:
        for key, n in r.items():
            pairs[key] += n
            models[key] += 1
    table = collections.defaultdict(list)
    for key, n in pairs.items():
        a, b, kind = key.split("|")
        if models[key] < 2 and n < 3:
            continue                              # once, in one model: could be anything
        table[a].append([b, kind, n, models[key]])
        if a != b:
            table[b].append([a, kind, n, models[key]])
    out = {p: sorted(rows, key=lambda r: (-r[3], -r[2]))[:14] for p, rows in sorted(table.items())}
    dst = ROOT / "src" / "brickcad" / "data" / "goes_with.json"
    dst.write_text(json.dumps(dict(source="LDraw OMR official models (joints found by brickcad)", models=len(files),
                                   parts=out), separators=(",", ":")))
    print(len(files), "models,", len(pairs), "kinds of pair,", len(out), "parts with partners ->", dst, f"{dst.stat().st_size // 1024} KB")
    for p in ("60596", "60593", "60594", "56145", "3482", "2412b", "4599b", "4600", "6157"):
        print("  ", p, out.get(p, [])[:5])
