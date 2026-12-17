"""The logo as flat drawings, from the same letters as the brick model (wordmark.py).

    python brand/logo.py    -> docs/assets/brand/{wordmark,wordmark-flat,mark,mark-flat}.svg"""
from pathlib import Path
from wordmark import cells
H = Path(__file__).resolve().parent; OUT = H.parent/"docs/assets/brand"; OUT.mkdir(parents=True, exist_ok=True)
TOP, SIDE, STUD, GLINT, NAVY, NAVY2 = "#FFC629", "#D8920A", "#E9A90F", "#FFDC6B", "#1D3A70", "#162E5C"
def outline(full, u, dx=0, dy=0):
    """The letters' outline as one path: the edges of the cells that have no neighbour, walked round."""
    E = {}
    for c, r in full:
        for (a, b), (nx, ny) in {((c, r), (c+1, r)): (c, r-1), ((c+1, r), (c+1, r+1)): (c+1, r), ((c+1, r+1), (c, r+1)): (c, r+1), ((c, r+1), (c, r)): (c-1, r)}.items():
            if (nx, ny) not in full: E.setdefault(a, []).append(b)
    f = lambda v: f"{v:.2f}".rstrip("0").rstrip("."); d = []
    while E:
        s = min(E); p = [s]; q = E[s].pop(0); E[s] or E.pop(s); last = (q[0]-s[0], q[1]-s[1])
        while q != s:
            o = E[q]; n = min(o, key=lambda b: ((b[0]-q[0], b[1]-q[1]) == last, (b[0]-q[0], b[1]-q[1]) != (-last[1], last[0])))   # where two corners meet, keep to one letter's edge
            if (n[0]-q[0], n[1]-q[1]) != last: p.append(q)
            last = (n[0]-q[0], n[1]-q[1]); o.remove(n); o or E.pop(q); q = n
        d.append("M"+"L".join(f"{f(x*u+dx)} {f(y*u+dy)}" for x, y in p)+"Z")
    return "".join(d)
def letters(full, u, dx, dy, depth):
    """Yellow bricks seen from above and a little in front: tops with their studs, and the sides below."""
    side = "".join(f"M{c*u+dx:g} {(r+1)*u+dy:g}h{u:g}v{depth:g}h{-u:g}z" for c, r in sorted(full) if (c, r+1) not in full)
    s = [f'<path fill="{SIDE}" d="{side}"/>', f'<path fill="{TOP}" d="{outline(full, u, dx, dy)}"/>']
    return pattern("s", u/2, dx, dy, STUD, GLINT, u*.155)+"".join(s)+f'<path fill="url(#s)" d="{outline(full, u, dx, dy)}"/>'
def pattern(name, q, dx, dy, low, top, r):
    """Studs, q apart: a darker disc under a lighter one."""
    return f'<pattern id="{name}" x="{dx:g}" y="{dy:g}" width="{q:g}" height="{q:g}" patternUnits="userSpaceOnUse"><circle cx="{q/2:g}" cy="{q*.59:g}" r="{r:.2f}" fill="{low}"/><circle cx="{q/2:g}" cy="{q*.46:g}" r="{r*.94:.2f}" fill="{top}"/></pattern>'
svg = lambda w, h, body, t="brickcad": f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" role="img" aria-label="{t}">{body}</svg>\n'
full, w, h = cells(["brickcad"]); u = 20
(OUT/"wordmark.svg").write_text(svg(w*u, h*u+9, letters(full, u, 0, 0, 9)))
(OUT/"wordmark-flat.svg").write_text(svg(w*u, h*u, f'<path fill="currentColor" d="{outline(full, u)}"/>'))
b, bw, bh = cells(["b"])
def plate(n, size, r):          # a navy plate with its studs; none where the corner is cut
    q = size/n; e = 3; d = f"M{e*q:g} 0H{size-e*q:g}V{q:g}H{size-q:g}V{e*q:g}H{size:g}V{size-e*q:g}H{size-q:g}V{size-q:g}H{size-e*q:g}V{size:g}H{e*q:g}V{size-q:g}H{q:g}V{size-e*q:g}H0V{e*q:g}H{q:g}V{q:g}H{e*q:g}z"
    return pattern("p", q, 0, 0, NAVY2, "#254683", q*.29)+f'<rect width="{size}" height="{size}" rx="{r}" fill="{NAVY}"/><path fill="url(#p)" d="{d}"/>'
S = 512; n = 18; c = S/n*2
(OUT/"mark.svg").write_text(svg(S, S, plate(n, S, 112)+letters(b, c, S/n*5, S/n*2, 20)))
(OUT/"mark-flat.svg").write_text(svg(64, 64, f'<rect width="64" height="64" rx="14" fill="{NAVY}"/><path fill="{TOP}" d="{outline(b, 8, 16, 4)}"/>'))
print(*(f"{p.name} {p.stat().st_size}" for p in sorted(OUT.glob("*.svg"))))
