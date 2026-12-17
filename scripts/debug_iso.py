"""For a part, find instances with no joints across corpus models and show what is near them."""
import sys, glob, collections, numpy as np
from scipy.spatial import cKDTree
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.snap import Connectors
from brickcad.connect import find_joints, test_pair
lib = Library(); C = Connectors(lib)
part = sys.argv[1]; pat = sys.argv[2] if len(sys.argv) > 2 else "corpus/omr/42*.mpd"; shown = 0
for path in sorted(glob.glob(pat)):
    d = Document.load(lib, path); inst = d.instances()
    if not any(i.part == part for i in inst): continue
    joints, w = find_joints(inst, C, d.scope, skip=lambda i: i.role != "part")
    deg = collections.Counter()
    for j in joints:
        if j.kind not in ("clash", "align"): deg[j.a] += 1; deg[j.b] += 1
    for k, i in enumerate(inst):
        if i.part != part or deg[k]: continue
        print(f"== {path} #{k} {i.model} line {i.line}")
        for k2, i2 in enumerate(inst):
            dist = np.linalg.norm(i2.m[:3, 3] - i.m[:3, 3])
            if k2 != k and dist < 30:
                print(f"     near #{k2} {i2.part} {i2.role} d={dist:.1f} {d.scope.file(i2.part).title[:40]}")
        mine = np.where(w.inst == k)[0]
        tree = cKDTree(w.O)
        for a in mine:
            for b in tree.query_ball_point(w.O[a], 25):
                if w.inst[b] == k: continue
                dd = w.O[b] - w.O[a]; lat = np.linalg.norm(dd - w.A[a] * (dd @ w.A[a]))
                if lat > 3: continue
                jt = test_pair(w, a, b)
                print(f"     c{w.idx[a]} {w.conns[a].describe():30s} ~ #{w.inst[b]} {inst[w.inst[b]].part} c{w.idx[b]} {w.conns[b].describe():34s} dot={w.A[a]@w.A[b]:+.2f} lat={lat:.2f} ax={dd@w.A[a]:+.1f} -> {jt and (jt.kind, jt.engage, jt.clash)}")
        shown += 1
        if shown >= int(sys.argv[3] if len(sys.argv) > 3 else 2): sys.exit()
