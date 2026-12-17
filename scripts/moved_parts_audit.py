"""Which OMR files place a moved part (~Moved to, with a turn/offset) as if it were its new target?
For each file using such a part: joints and collisions involving it, as written vs with the part name
replaced by its target. A file where the replacement adds joints and removes collisions was made for the
target's orientation.            python -I scripts/moved_parts_audit.py > corpus/moved_parts_audit.txt"""
import sys, glob, re, collections, tempfile, os
sys.path.insert(0, "src")
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer

lib = Library(); an = Analyzer(lib)
moved = {}
for f in glob.glob("data/ldraw/parts/*.dat"):
    with open(f, errors="replace") as fh:
        if not fh.readline().startswith("0 ~Moved to"):
            continue
        for line in fh:
            if line.startswith("1 "):
                w = line.split()
                if list(map(float, w[2:14])) != [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]:
                    moved[os.path.basename(f).lower()] = w[14].lower()
                break
uses = collections.defaultdict(set)
for f in sorted(glob.glob("corpus/omr/*.mpd")):
    for line in open(f, errors="replace"):
        if line.startswith("1 ") and line.split()[-1].lower() in moved:
            uses[f].add(line.split()[-1].lower())


def stats(path, parts):
    d = Document.load(lib, path); ins = d.instances(); r = an.check(ins, d.scope, depth=False)
    on = lambda k: ins[k].part.lower() in parts
    nj = sum(1 for j in r.joints if on(j.a) or on(j.b))
    nc = sum(1 for c in r.collisions if c.kind == "collision" and (on(c.a) or on(c.b)))
    return nj, nc


tmp = tempfile.mkdtemp()
for f, ps in sorted(uses.items()):
    for p in sorted(ps):
        try:
            a = stats(f, {p})
            txt = open(f, errors="replace").read()
            txt2 = re.sub(r"(?im)^(1\s.*\s)" + re.escape(p) + r"\s*$", lambda m: m.group(1) + moved[p], txt)
            out = os.path.join(tmp, os.path.basename(f))
            open(out, "w").write(txt2)
            b = stats(out, {moved[p]})
        except Exception as e:
            print("ERR", f, p, e, flush=True)
            continue
        verdict = "TARGET-ORIENTED" if b[0] > a[0] and b[1] < a[1] else ("ok" if a[1] <= b[1] else "?")
        print(f"{os.path.basename(f)}\t{p}->{moved[p]}\tjoints {a[0]}->{b[0]}\tcollisions {a[1]}->{b[1]}\t{verdict}",
              flush=True)
