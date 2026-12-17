"""Why parts of a rebuilt model are not at their official place.

    python -I scripts/miss_analysis.py BUILT.mpd OFFICIAL.mpd N

Aligns BUILT to the first N official parts (best rigid alignment, as score_model.py), then for each official
part in scope: ok (same part within 4 LDU) / wrong part (another part type sits there) / misplaced (the
part is in the model but elsewhere: offset to the nearest unmatched copy) / missing. Read-only."""
import sys
import numpy as np
sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from brickcad.ldraw import Library
from brickcad.document import Document
from score_model import centres, rotations


def best_align(a, b, tol=4.0):
    best = (0, None)
    for R in rotations():
        A = [(n, R @ p) for n, p in a]
        for (na, pa) in A[:40]:
            for (nb, pb) in b:
                if na != nb:
                    continue
                t = pb - pa
                used, hit = set(), 0
                for n, p in A:
                    q = p + t
                    for k, (m, pp) in enumerate(b):
                        if k not in used and m == n and np.linalg.norm(pp - q) <= tol:
                            used.add(k); hit += 1
                            break
                if hit > best[0]:
                    best = (hit, (R, t))
    return best


def main(built, official, n):
    lib = Library()
    da, db = Document.load(lib, built), Document.load(lib, official)
    a, b = centres(da), centres(db)[:n]
    hits, (R, t) = best_align(a, b)
    A = [(nm, R @ p + t) for nm, p in a]
    used = set()
    rows = []
    for k, (nm, p) in enumerate(b):
        same = [(np.linalg.norm(q - p), i) for i, (m, q) in enumerate(A) if m == nm and i not in used]
        if same and min(same)[0] <= 4.0:
            used.add(min(same)[1]); rows.append((k, nm, "ok", 0.0)); continue
        rows.append((k, nm, None, min(same)[0] if same else None))
    out = []
    for k, nm, st, d in rows:
        if st:
            out.append((k, nm, st, ""))
            continue
        other = [m for m, q in A if np.linalg.norm(q - b[k][1]) <= 4.0 and m != nm]
        if other:
            out.append((k, nm, "wrong part", f"built {other[0]} there"))
        elif d is None:
            out.append((k, nm, "missing", ""))
        else:
            out.append((k, nm, "misplaced", f"nearest copy {d:.0f} LDU away"))
    for r in out:
        print(*r, sep="\t")
    c = {}
    for r in out:
        c[r[2]] = c.get(r[2], 0) + 1
    print("summary", hits, "aligned;", c)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
