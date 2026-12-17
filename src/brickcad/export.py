"""Parts lists for buying: CSV and BrickLink wanted-list XML."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from xml.sax.saxutils import escape

DATA = Path(__file__).resolve().parent / "data"


def _bricklink_colours() -> dict[int, tuple[int, str]]:
    """LEGO colour id -> (BrickLink colour id, BrickLink name). Table from BrickLink's public colour guide."""
    out = {}
    for line in (DATA / "bricklink_colors.tsv").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line.startswith("bricklink_id"):
            continue
        bl, name, lego, _ = (line.split("\t") + ["", "", "", ""])[:4]
        if lego.strip().isdigit():
            out.setdefault(int(lego), (int(bl), name))
    return out


def bricklink_colour(colours, ldraw_code: int):
    lego = colours.lego_id.get(ldraw_code)
    if lego is None:
        name = colours.name(ldraw_code)
        for pre in ("Rubber_", "Metal_", "Chrome_"):
            if name.startswith(pre):
                try:
                    lego = colours.lego_id.get(colours.find(name[len(pre):]))
                except KeyError:
                    pass
    if lego is None:
        return None
    return _bricklink_colours().get(lego)


def bom_csv(session, model=None) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["part", "colour", "ldraw_colour", "count", "title"])
    for r in session.bom(model):
        w.writerow([r["part"], r["colour"], r["color"], r["count"], r["title"]])
    return buf.getvalue()


def bricklink_xml(session, model=None) -> tuple[str, list[str]]:
    """Wanted list XML (Want > Upload on BrickLink) and the lines that could not be mapped."""
    items, missing = [], []
    for r in session.bom(model):
        if not r["part"] or r["part"].endswith(".ldr") or r["part"].endswith(".mpd") or r.get("print_yourself"):
            continue                    # (stickers brickcad drew are printed, not bought)
        blc = bricklink_colour(session.lib.colours, r["color"])
        if blc is None:
            missing.append(f"{r['part']} {r['colour']}: no BrickLink colour")
            continue
        items.append(f"<ITEM><ITEMTYPE>P</ITEMTYPE><ITEMID>{escape(r['part'])}</ITEMID>"
                     f"<COLOR>{blc[0]}</COLOR><MINQTY>{r['count']}</MINQTY></ITEM>")
    return "<INVENTORY>\n" + "\n".join(items) + "\n</INVENTORY>\n", missing
