"""Check a theme's skill (skills/lego-*/SKILL.md) for what would mislead the agent that reads it: a part number the
parts library has not got, a colour the part was never made in, a brickcad tool that does not exist, a picture that
is not there.

usage: python skill_check.py <skill folder or SKILL.md> ...      (prints JSON; exit 1 if any problem)

What it reads:
- the front matter: `name` (lower case, digits and hyphens, at most 64 characters, the folder's name) and
  `description` (at most 1,024 characters);
- every Markdown table whose header has a "Part" column: each cell of it a part number (several by commas or
  slashes; "3069b" or "3069b.dat"), and, where the table has a "Colours" (or "Colors") column, each colour named
  there (LDraw names, "Dark_Bluish_Grey" or "Dark Bluish Grey"; several by commas) - the part must have been made in
  it, as Rebrickable's inventories say (colours(part=) answers the same). A colour written in brackets, "(Black)",
  is not checked (a printed or stickered look);
- every tool written as a call in back quotes - `paving(`, `m.place_many(` - must be one of brickcad's MCP tools,
  and so must every `m.name(` in a code block; a call of a tool, in back quotes or a code block, may name only the
  arguments the tool takes (`place_on_grid(..., colour=...)` would fail: it takes color);
- every picture linked (](pictures/x.png)) must be in the skill's folder.
The size is said too: a skill is read whole when it is used."""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
PART = re.compile(r"^[0-9]{3,6}[a-z]{0,2}[0-9]{0,3}([a-z][0-9]{1,3})?$|^[a-z]{1,3}[0-9]{2,6}[a-z]?$")
CALL = re.compile(r"`(?:m\.)?([a-z_][a-z0-9_]*)\(")


def _tools() -> set:
    src = (ROOT / "src" / "brickcad" / "mcp_server.py").read_text(encoding="utf-8")
    return set(re.findall(r"@mcp\.tool\(\)\s*\ndef ([a-z_0-9]+)\(", src))


def _signatures() -> dict:
    """tool -> (its arguments' names, whether it takes **kwargs), read from mcp_server.py's source."""
    import ast
    tree = ast.parse((ROOT / "src" / "brickcad" / "mcp_server.py").read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
                isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "tool" for d in node.decorator_list):
            a = node.args
            out[node.name] = ([x.arg for x in a.posonlyargs + a.args + a.kwonlyargs], a.kwarg is not None)
    return out


def _split_top(inner):
    """The arguments of a call's inside, split at its top-level commas (strings and brackets kept whole)."""
    parts, d, quote, start, k = [], 0, None, 0, 0
    while k < len(inner):
        ch = inner[k]
        if quote:
            if ch == "\\":
                k += 1
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            d += 1
        elif ch in ")]}":
            d -= 1
        elif ch == "," and d == 0:
            parts.append(inner[start:k])
            start = k + 1
        k += 1
    parts.append(inner[start:])
    return parts


def _calls(code):
    """(name, its keyword arguments, written as m.name) of each call name(...) in a piece of code."""
    for mm in re.finditer(r"(?<![\w.])(m\.)?([a-z_][a-z0-9_]*)\(", code):
        i = j = mm.end()
        depth, quote = 1, None
        while j < len(code) and depth:
            ch = code[j]
            if quote:
                if ch == "\\":
                    j += 1
                elif ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            j += 1
        inner = code[i:j - 1] if depth == 0 else code[i:j]
        kws = [km.group(1) for km in (re.match(r"\s*([a-z_][a-z0-9_]*)\s*=(?!=)", a) for a in _split_top(inner)) if km]
        yield mm.group(2), kws, bool(mm.group(1))


def _tables(text):
    """[(header cells, [row cells])] of the Markdown tables in text."""
    out, cur = [], None
    for line in text.splitlines():
        t = line.strip()
        if t.startswith("|") and t.endswith("|"):
            cells = [c.strip() for c in t.strip("|").split("|")]
            if cur is None:
                cur = (cells, [])
            elif all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
                continue
            else:
                cur[1].append(cells)
        else:
            if cur is not None:
                out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def check(path) -> dict:
    p = pathlib.Path(path)
    f = p / "SKILL.md" if p.is_dir() else p
    folder = f.parent
    text = f.read_text(encoding="utf-8")
    problems, notes = [], []
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        problems.append("no front matter (---, name:, description:, ---) at the top")
        meta = {}
    else:
        meta = {}
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    name, desc = meta.get("name", ""), meta.get("description", "")
    if not NAME.match(name) or len(name) > 64:
        problems.append(f"name {name!r}: lower case letters, digits and hyphens, at most 64 characters")
    elif name != folder.name and not folder.name.startswith("draft"):
        problems.append(f"name {name!r} is not the folder's name {folder.name!r}")
    if not desc:
        problems.append("no description: it is what tells an agent when to read the skill")
    elif len(desc) > 1024:
        problems.append(f"description of {len(desc)} characters: at most 1,024")
    from brickcad.catalog import Catalog
    from brickcad.ldraw import Library
    lib = Library()
    cat = Catalog(lib)
    checked = 0
    for head, rows in _tables(text):
        low = [h.lower() for h in head]
        pc = next((k for k, h in enumerate(low) if h in ("part", "parts", "part number", "part no.")), None)
        if pc is None:
            continue
        cc = next((k for k, h in enumerate(low) if h.startswith(("colour", "color"))), None)
        for r in rows:
            if pc >= len(r):
                continue
            nums = [x.strip(" `*").removesuffix(".dat").lower() for x in re.split(r"[,/;+]| or | and ", r[pc])]
            nums = [x for x in nums if x]
            cols = []
            if cc is not None and cc < len(r):
                for c in re.split(r"[,/;]| or | and ", re.sub(r"\([^)]*\)", "", r[cc])):
                    c = c.strip(" `*")
                    if c and c.lower() not in ("any", "-", "—", "various", "the body's", "body colour"):
                        cols.append(c)
            for n in nums:
                if not PART.match(n):
                    problems.append(f"table row {r[:3]}: {n!r} does not look like a part number")
                    continue
                checked += 1
                if not lib.has(n + ".dat"):
                    problems.append(f"part {n}: not in the LDraw parts library (parts_search by its name)")
                    continue
                made = cat.colours_of(n) if hasattr(cat, "colours_of") else {}
                for c in cols:
                    code = None
                    for v in (c.replace(" ", "_"), c):
                        try:
                            code = lib.colours.find(v)
                            break
                        except Exception:
                            pass
                    if code is None:
                        problems.append(f"part {n}: no colour {c!r} (colours({c!r}) lists the names)")
                    elif made and code not in made:
                        problems.append(f"part {n}: never made in {c} as Rebrickable's inventories have it "
                                        f"(colours(part=\"{n}\") lists what it came in)")
    tools = _tools()
    said = set()
    for t in sorted(set(CALL.findall(text))):
        if t not in tools and t not in ("print", "json", "len", "range"):
            problems.append(f"`{t}(`: not a brickcad tool")
            said.add((t, None))                     # (said once: not again as `m.{t}(` below)
    sig = _signatures()
    code = re.findall(r"```[a-z]*\n(.*?)```", text, re.S)
    spans = re.findall(r"(?<!`)`([^`\n]+)`(?!`)", re.sub(r"```.*?```", "", text, flags=re.S))
    for piece in code + spans:
        for tname, kws, with_m in _calls(piece):
            if tname not in sig:
                if with_m and tname not in tools and (tname, None) not in said:
                    said.add((tname, None))
                    problems.append(f"`m.{tname}(` in a code block: not a brickcad tool")
                continue
            names, any_kw = sig[tname]
            for kw in kws:
                if kw not in names and not any_kw and (tname, kw) not in said:
                    said.add((tname, kw))
                    problems.append(f"`{tname}(... {kw}=...)`: {tname} takes no argument {kw!r} (it takes "
                                    f"{', '.join(names)})")
    for link in re.findall(r"\]\(([^)\s]+\.(?:png|jpg|jpeg|gif))\)", text):
        if not (folder / link).exists():
            problems.append(f"picture {link}: not in {folder}")
    size = len(text.encode("utf-8"))
    if size > 40000:
        notes.append(f"{size:,} bytes: long for a skill read whole (CITY_STYLE.md, ten minutes, is 14 KB)")
    return dict(skill=str(f), name=name, bytes=size, parts_checked=checked, problems=problems, notes=notes)


if __name__ == "__main__":
    res = [check(a) for a in sys.argv[1:]]
    print(json.dumps(res, indent=1, ensure_ascii=False))
    sys.exit(1 if any(r["problems"] for r in res) else 0)
