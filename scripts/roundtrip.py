"""Gate: open -> save -> reopen keeps every part instance (part, colour, matrix, step, role) and is stable."""
import glob, sys, time, numpy as np
from brickcad.ldraw import Library
from brickcad.analysis import Analyzer
from brickcad.session import Session


def sig(doc):
    return [(i.part, i.color, tuple(np.round(i.m[:3, :4], 3).ravel()), i.step, i.role) for i in doc.instances()]


def check(path, lib, an):
    s = Session.open(path, lib=lib, analyzer=an)
    a = sig(s.doc())
    s._doc_cache = None
    t = s.to_text()
    s2 = Session.from_text(t, path.split("/")[-1], dirs=s.dirs, lib=lib, analyzer=an)
    b = sig(s2.doc())
    t2 = s2.to_text()
    probs = []
    if len(a) != len(b):
        probs.append(f"count {len(a)} -> {len(b)}")
    elif a != b:
        k = next(i for i in range(len(a)) if a[i] != b[i])
        probs.append(f"first diff #{k}: {a[k]} -> {b[k]}")
    if t != t2:
        probs.append("not stable on second save")
    return probs


if __name__ == "__main__":
    lib = Library(); an = Analyzer(lib)
    files = sorted(glob.glob(sys.argv[1]))
    bad = 0; t0 = time.time()
    for f in files:
        try:
            p = check(f, lib, an)
        except Exception as e:
            p = [repr(e)[:200]]
        if p:
            bad += 1
            if bad <= 20:
                print(f, p)
    print(f"{len(files)} files, {bad} with problems, {time.time()-t0:.0f}s")
