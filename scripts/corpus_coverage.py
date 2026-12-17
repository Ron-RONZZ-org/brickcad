"""Gate 2: share of part instances in the corpus that have at least one connector."""
import collections, pathlib, sys, time
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.snap import Connectors

lib = Library(); C = Connectors(lib)
files = sorted(pathlib.Path("corpus/omr").glob(sys.argv[1] if len(sys.argv) > 1 else "*.*"))
n = with_c = 0
zero = collections.Counter(); titles = {}
t0 = time.time()
for p in files:
    d = Document.load(lib, p)
    for i in d.instances():
        if i.flex:
            continue
        n += 1
        cs = C.of(i.part, d.scope)
        if cs:
            with_c += 1
        else:
            zero[i.part] += 1
            f = d.scope.file(i.part)
            titles[i.part] = f.title if f else "?"
print(f"instances {n}, with connectors {with_c} ({100*with_c/n:.1f}%), {time.time()-t0:.1f}s")
print("distinct parts without connectors:", len(zero))
for k, v in zero.most_common(60):
    print(f"{v:6d} {k:24s} {titles[k][:60]}")
