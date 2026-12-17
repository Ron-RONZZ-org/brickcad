import json, collections, sys
sys.path.insert(0,'src')
from brickcad.ldraw import Library
from brickcad.document import Document
from brickcad.analysis import Analyzer
lib=Library(); an=Analyzer(lib)
ev=json.load(open('scripts/official_20.json')) if len(sys.argv) < 2 or sys.argv[1]=='x' else sys.argv[1].split(",")
pt=collections.Counter(); ex={}; tot=collections.Counter()
for n in ev:
    d=Document.load(lib,'corpus/omr/'+n); inst=d.instances(); r=an.check(inst,d.scope)
    cc=[c for c in r.collisions if c.kind=='collision']
    tot[n]=len(cc)
    for c in cc:
        k=tuple(sorted((inst[c.a].part, inst[c.b].part)))
        pt[k]+=1; ex.setdefault(k,[]).append((n, inst[c.a].line, inst[c.b].line, c.depth))
print(sum(tot.values()), dict(tot))
for k,v in pt.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 30):
    t=[(lib.file(p).title[:26] if lib.file(p) else p) for p in k]
    print(v, k, t, ex[k][0])
