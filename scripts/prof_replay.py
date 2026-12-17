import cProfile, pstats, sys, copy, time
sys.path.insert(0, "scripts")
from replay import item_instances
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
from brickcad.connect import find_joints, STRICT
from brickcad.place import Placer
lib = Library(); an = Analyzer(lib)
doc = Document.load(lib, sys.argv[1]); pl = Placer(an, doc.scope)
f = doc.scope.file(doc.main); assembly = []; qs = []
for ref in f.refs[: int(sys.argv[2])]:
    items = item_instances(doc, ref, doc.main)
    placed = []
    for ins in items:
        c = copy.copy(ins); c.m = ref.m @ ins.m; placed.append(c)
    if assembly and any(i.role == "part" for i in items):
        allinst = assembly + placed; nA = len(assembly)
        js, _ = find_joints(allinst, an.cdb, doc.scope, skip=lambda i: i.role not in ("part", "chain"), tol=STRICT)
        nb = {j.a if j.a < nA else j.b for j in js if (j.a < nA) != (j.b < nA)}
        if nb: qs.append((items, list(assembly), nb, ref.name))
    assembly += placed
print(len(qs), "queries")
pr = cProfile.Profile(); pr.enable()
for items, asm, nb, name in qs:
    t = time.time(); ss = pl.seats(items, asm, targets=nb, limit=5000); dt = time.time() - t
    if dt > 1: print(f"  {name} {len(asm)} -> {len(ss)} seats {dt:.1f}s")
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
