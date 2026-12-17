"""brickcad's name in bricks, as models one could build.

    python brand/wordmark.py        -> wordmark.mpd (one line), wordmark-stacked.mpd (two lines), mark.mpd (the letter b)

Every cell of a letter is 2 x 2 studs. Two layers of bricks, laid across one another, stand on a blue baseplate."""
from pathlib import Path
H = Path(__file__).resolve().parent
GLYPHS = {
    "b": ["X...", "X...", "XXX.", "X..X", "X..X", "X..X", "XXX."], "r": ["...", "...", "X.X", "XX.", "X..", "X..", "X.."], "i": ["X", ".", "X", "X", "X", "X", "X"],
    "c": ["....", "....", ".XXX", "X...", "X...", "X...", ".XXX"], "k": ["X...", "X...", "X..X", "X.X.", "XX..", "X.X.", "X..X"],
    "a": ["....", "....", "XXX.", "...X", ".XXX", "X..X", ".XXX"], "d": ["...X", "...X", ".XXX", "X..X", "X..X", "X..X", ".XXX"]}
PART = {1: "3003", 2: "3001", 3: "2456", 4: "3007"}                 # 2 x 2, 2 x 4, 2 x 6, 2 x 8
YELLOW, BLUE, PLATE = 14, 272, "4186.dat"                            # the plate is 48 x 48 studs
def cells(lines):
    """The filled cells (column, row) of lines of letters, and how many columns and rows they take."""
    rows = []
    for k, word in enumerate(lines):
        if k: rows += [""]*(2 if "i" not in word else 1)
        rows += [".".join(GLYPHS[c][r] for c in word) for r in range(7)]
    w = max(map(len, rows)); return {(c, r) for r, s in enumerate(rows) for c, v in enumerate(s) if v == "X"}, w, len(rows)
def model(lines, plates=(0, 0), name="wordmark"):
    """The model as LDraw text. plates: how many baseplates to each side of the middle one, across and down."""
    full, w, h = cells(lines); out = []
    for i in range(-plates[0], plates[0]+1):
        for j in range(-plates[1], plates[1]+1): out.append(f"1 {BLUE} {i*960} 0 {j*960} 1 0 0 0 1 0 0 0 1 {PLATE}")
    for layer in (0, 1):
        free = set(full); y = -24*(layer+1)
        for c, r in sorted(full, key=lambda q: (q[1], q[0])):
            if (c, r) not in free: continue
            run = lambda dc, dr: next(n for n in range(1, 9) if (c+dc*n, r+dr*n) not in free)
            a, b = min(run(1, 0), 4), min(run(0, 1), 4); turn = b > a if layer == 0 else b >= a; n = b if turn else a
            free -= {(c, r+q) if turn else (c+q, r) for q in range(n)}
            x, z = ((c+.5-w/2)*40, (h/2-r-n/2)*40) if turn else ((c+n/2-w/2)*40, (h/2-r-.5)*40)      # LDraw's z runs away from the eye
            out.append(f"1 {YELLOW} {x:g} {y} {z:g} {'0 0 1 0 1 0 -1 0 0' if turn else '1 0 0 0 1 0 0 0 1'} {PART[n]}.dat")
    return "\n".join([f"0 FILE {name}.ldr", f"0 {name}", f"0 Name: {name}.ldr", "0 Author: brickcad", "0 !LDRAW_ORG Unofficial_Model", *out, "0 NOFILE", ""])
if __name__ == "__main__":
    for name, lines, p in (("wordmark", ["brickcad"], (1, 0)), ("wordmark-stacked", ["brick", "cad"], (0, 0)), ("mark", ["b"], (0, 0))):
        t = model(lines, p, name); (H/f"{name}.mpd").write_text(t); print(name, t.count("\n1 "), "parts", cells(lines)[1:])
