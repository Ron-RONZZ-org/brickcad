"""Distribution of clash_depth on exact joints across official models (debug / threshold choice)."""
import sys, glob, collections
sys.path.insert(0, "src")
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
from brickcad.connect import find_joints
lib = Library(); an = Analyzer(lib)
files = sorted(glob.glob("corpus/omr/*.mpd"))[:: int(sys.argv[1]) if len(sys.argv) > 1 else 1]
hist = collections.Counter(); worst = []
for f in files:
    try:
        d = Document.load(lib, f); ins = d.instances()
        js, _ = find_joints(ins, an.cdb, d.scope, skip=lambda i: i.role not in ("part", "chain"))
    except Exception as e:
        continue
    for j in js:
        if j.exact and j.clash > 0.05:
            hist[round(j.clash_depth)] += 1
            worst.append((j.clash_depth, f.split("/")[-1], ins[j.a].part, ins[j.b].part))
print(len(files), "files", sorted(hist.items()))
for w in sorted(worst, reverse=True)[:25]:
    print(round(w[0], 2), *w[1:])
