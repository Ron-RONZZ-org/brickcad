import sys, glob, collections
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.snap import Connectors
from brickcad.connect import find_joints
lib = Library(); C = Connectors(lib)
cnt = collections.Counter(); ex = {}
for path in sorted(glob.glob(sys.argv[1])):
    d = Document.load(lib, path); inst = d.instances()
    joints, w = find_joints(inst, C, d.scope, skip=lambda i: i.role != "part")
    for j in joints:
        if j.clash > 0:
            ca = C.of(inst[j.a].part, d.scope)[j.ca]; cb = C.of(inst[j.b].part, d.scope)[j.cb]
            key = (inst[j.a].part, ca.describe(), inst[j.b].part, cb.describe(), j.kind)
            cnt[key] += 1; ex.setdefault(key, (path, inst[j.a].line, inst[j.b].line, round(j.clash, 1), round(j.engage, 1)))
for k, v in cnt.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 25):
    print(v, k, ex[k])
