"""Collisions that appear on official models when deep-clash joints stop excusing overlap, per threshold.
    python -I scripts/diff_clash.py STEP T1 T2 ...   (every STEP-th OMR file)"""
import sys, glob, collections
sys.path.insert(0, "src")
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
import brickcad.connect as C
lib = Library(); an = Analyzer(lib)
step = int(sys.argv[1]); ths = [float(x) for x in sys.argv[2:]]
files = sorted(glob.glob("corpus/omr/*.mpd"))[::step]
new = collections.defaultdict(list)
for f in files:
    try:
        doc = Document.load(lib, f); insts = doc.instances()
    except Exception:
        continue
    def run(th):
        C.DEEP_CLASH = th
        r = an.check(insts, doc.scope)
        return {(c.a, c.b): c.kind for c in r.collisions}
    base = run(1e9)
    for th in ths:
        got = run(th)
        for k in got:
            if base.get(k) != got[k]:
                new[th].append((f.split("/")[-1], insts[k[0]].part, insts[k[1]].part, base.get(k), got[k]))
C.DEEP_CLASH = 8.5
print(len(files), "files")
for th in ths:
    print("threshold", th, "changed", len(new[th]))
    for x in new[th][:12]:
        print("  ", *x)
