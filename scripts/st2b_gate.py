"""StableText2Brick (BrickGPT, MIT): convert brick lists to LDraw and check them.
Every structure in the set was judged stable by the authors' physics; we expect no collisions, one piece,
and a model that stands."""
import collections, json, sys, time
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, "src")
from brickcad.ldraw import Library
from brickcad.analysis import Analyzer
from brickcad.document import Document
from brickcad.physics import stability

PART = {(1, 1): "3005", (1, 2): "3004", (1, 4): "3010", (1, 6): "3009", (1, 8): "3008",
        (2, 2): "3003", (2, 4): "3001", (2, 6): "2456", (2, 8): "3007"}


def to_ldr(bricks: str) -> str:
    out = []
    for line in bricks.strip().splitlines():
        dims, pos = line.split(" ", 1)
        h, w = (int(v) for v in dims.split("x"))
        x, y, z = (int(v) for v in pos.strip("() ").split(","))
        a, b = sorted((h, w))
        part = PART[(a, b)]
        cx, cz = (x + h / 2) * 20, (y + w / 2) * 20
        cy = -(z + 1) * 24
        rot = "1 0 0 0 1 0 0 0 1" if h >= w else "0 0 1 0 1 0 -1 0 0"
        out.append(f"1 4 {cx:g} {cy:g} {cz:g} {rot} {part}.dat")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    t = pq.read_table(sys.argv[1]).to_pylist()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else len(t)
    lib = Library(); an = Analyzer(lib)
    st = collections.Counter(); bad = []
    t0 = time.time()
    for row in t[:n]:
        d = Document.from_text(lib, to_ldr(row["bricks"]), "s.ldr")
        inst = d.instances()
        r = an.check(inst, d.scope, depth=False)
        stab = stability(inst, d.scope, r.joints)
        st["n"] += 1
        st["bricks"] += len(inst)
        c = sum(1 for x in r.collisions if x.kind == "collision")
        st["with_collisions"] += c > 0
        st["multi_piece"] += len(r.pieces) > 1
        st["stands_on_table"] += stab["stands"]
        st["with_floating_piece"] += bool(stab["floating"])
        if c or stab["floating"]:
            bad.append((row["structure_id"][:8], c, len(r.pieces), stab["floating"]))
    print(json.dumps(dict(st), indent=1), f"{time.time()-t0:.0f}s")
    print("examples:", bad[:15])
