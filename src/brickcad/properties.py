"""Design-document properties kept in 0 !BRICKCAD comment lines.

The cover details belong to the design, not to one step: the main model carries one
comment line per property, readable by every LDraw program and kept when the file is
saved:

    0 !BRICKCAD TITLE Christmas Market Stall
    0 !BRICKCAD LOGO logos/stall.png
    0 !BRICKCAD AGE 8+
    0 !BRICKCAD SETNUM 10300
    0 !BRICKCAD PHOTO photos/stall.jpg
    0 !BRICKCAD BACKGROUND auto
    0 !BRICKCAD PHOTOROLE background
    0 !BRICKCAD PHOTOFILTER auto
    0 !BRICKCAD PIECES 1132
    0 !BRICKCAD THEME CITY
    0 !BRICKCAD BOXSIZE 380x260x70
    0 !BRICKCAD CUSTOM_TEXT where=both text="Special Edition for Lou" x=0.06 y=0.84 align=left
    0 !BRICKCAD CUSTOM_GRAPHIC path=logos/lou.png where=box x=0.9 y=0.1 size=0.12 align=right

Each scalar value is one line of text; an empty value clears the property. `PHOTO` is a photo used by the
cover in the role `PHOTOROLE` (`background` = page backdrop, `scene` = finished build in the model card);
`BACKGROUND` is a generated theme, `photo:<name>` for a bundled CC0 photo, or `auto`; `PHOTOFILTER` is a
filter for the photo. `CUSTOM_TEXT` and `CUSTOM_GRAPHIC` are repeatable: one line per message/graphic, in
order. Their fields are key=value pairs (quoted text allowed); `font` accepts `sans`, `serif`, `mono`,
the bundled `artistic`, `formal`, `playful` faces, or a `.ttf/.otf/.ttc` path.
"""
from __future__ import annotations

import shlex

PREFIX = "0 !BRICKCAD "

FIELDS = {
    "TITLE": "title",
    "LOGO": "logo",
    "AGE": "intended_age",
    "SETNUM": "set_number",
    "PHOTO": "photo",
    "BACKGROUND": "background",
    "PHOTOROLE": "photo_role",
    "PHOTOFILTER": "photo_filter",
    "PIECES": "pieces",
    "THEME": "theme",
    "BOXSIZE": "box_size",
}

REPEATABLE = {
    "CUSTOM_TEXT": "custom_text",
    "CUSTOM_GRAPHIC": "custom_graphic",
}

ORDER = ("title", "logo", "intended_age", "set_number", "photo", "background", "photo_role", "photo_filter",
         "pieces", "theme", "box_size", "custom_text", "custom_graphic")
TAG_BY_FIELD = {field: PREFIX + tag + " " for tag, field in {**FIELDS, **REPEATABLE}.items()}

ROLES = ("background", "scene")
FILTERS = ("auto", "soft", "blur", "dim", "duotone", "none", "vignette", "mild")

WHERES = ("cover", "box", "both")
PANELS = ("front", "side", "top", "back")
ALIGNS = ("left", "center", "right")
FONT_ALIASES = ("sans", "serif", "mono", "artistic", "formal", "playful")
COLOUR_NAMES = ("title", "caption", "accent", "card", "badge_text", "trademark")
BACKGROUND_WORDS = ("none", "scrim", "plate")

_TEXT_KEYS = ("text", "where", "panel", "x", "y", "align", "size", "font", "color", "colour", "background")
_GRAPHIC_KEYS = ("path", "where", "panel", "x", "y", "align", "size", "opacity")


def _is_colour(value: str) -> bool:
    v = str(value).strip()
    if v.lower() in COLOUR_NAMES:
        return True
    if v.startswith("#") and len(v) in (4, 7) and all(c in "0123456789abcdefABCDEF" for c in v[1:]):
        return True
    return False


def _box_size(value) -> str:
    if isinstance(value, (tuple, list)):
        if len(value) != 3:
            raise ValueError("box_size needs three dimensions (width, height, depth) in mm")
        parts = [str(v) for v in value]
    else:
        parts = str(value).replace("×", "x").replace("*", "x").replace(",", "x").replace(" ", "x").split("x")
        parts = [p for p in parts if p]
        if len(parts) != 3:
            raise ValueError(f"box_size {value!r}: use WxHxD in mm, e.g. 380x260x70")
    nums = []
    for p in parts:
        try:
            v = float(p)
        except (TypeError, ValueError):
            raise ValueError(f"box_size {value!r}: dimensions must be numbers in mm")
        if v <= 0:
            raise ValueError(f"box_size {value!r}: dimensions must be positive")
        nums.append(f"{v:g}")
    return "x".join(nums)


def clean(value, name: str = "value"):
    """One scalar property value as it is kept: trimmed single-line text, or None to clear it."""
    if value is None:
        return None
    if name == "pieces" and isinstance(value, int):
        value = str(value)
    if name == "box_size" and isinstance(value, (tuple, list)):
        return _box_size(value)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {type(value).__name__}")
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be one line of text")
    text = value.strip()
    if not text:
        return None
    if name == "photo_role":
        text = text.lower()
        if text not in ROLES:
            raise ValueError(f"photo_role {text!r}: use one of " + ", ".join(ROLES))
    elif name == "photo_filter":
        text = text.lower()
        if text not in FILTERS:
            raise ValueError(f"photo_filter {text!r}: use one of " + ", ".join(FILTERS))
    elif name == "pieces":
        try:
            n = int(text.replace(",", "").replace(" ", ""))
        except ValueError:
            raise ValueError(f"pieces {text!r}: a whole number of pieces")
        if n < 0:
            raise ValueError(f"pieces {text!r}: a whole number of pieces")
        text = str(n)
    elif name == "box_size":
        text = _box_size(text)
    return text


def clean_custom(kind: str, item):
    """One custom text/graphic overlay as a canonical dict (validated, defaults filled only where asked)."""
    if kind not in ("custom_text", "custom_graphic"):
        raise ValueError(f"unknown custom overlay kind {kind!r}")
    if isinstance(item, str):
        item = {"text": item} if kind == "custom_text" else {"path": item}
    if not isinstance(item, dict):
        raise TypeError(f"{kind} items are dicts or strings, not {type(item).__name__}")
    keys = _TEXT_KEYS if kind == "custom_text" else _GRAPHIC_KEYS
    extra = sorted(set(item) - set(keys))
    if extra:
        raise ValueError(f"{kind}: unknown field(s) " + ", ".join(extra) +
                         " (allowed: " + ", ".join(keys) + ")")
    out = {}
    first = "text" if kind == "custom_text" else "path"
    if first not in item or item[first] is None or not str(item[first]).strip():
        raise ValueError(f"{kind}: {first} is required")
    val = str(item[first])
    if "\n" in val or "\r" in val:
        raise ValueError(f"{kind}: {first} must be one line")
    out[first] = val.strip()
    where = str(item.get("where", "both")).strip().lower()
    if where not in WHERES:
        raise ValueError(f"{kind}: where {where!r} must be one of " + ", ".join(WHERES))
    out["where"] = where
    panel = str(item.get("panel", "front")).strip().lower()
    if panel not in PANELS:
        raise ValueError(f"{kind}: panel {panel!r} must be one of " + ", ".join(PANELS))
    out["panel"] = panel
    for k in ("x", "y"):
        if k in item and item[k] is not None:
            try:
                v = float(item[k])
            except (TypeError, ValueError):
                raise ValueError(f"{kind}: {k} must be a number in 0..1")
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{kind}: {k} must be between 0 and 1")
            out[k] = v
    align = str(item.get("align", "left")).strip().lower()
    if align not in ALIGNS:
        raise ValueError(f"{kind}: align {align!r} must be one of " + ", ".join(ALIGNS))
    out["align"] = align
    if "size" in item and item["size"] is not None:
        try:
            v = float(item["size"])
        except (TypeError, ValueError):
            raise ValueError(f"{kind}: size must be a positive fraction of the panel")
        if not 0.0 < v <= 1.0:
            raise ValueError(f"{kind}: size must be between 0 and 1")
        out["size"] = v
    if kind == "custom_text":
        if "font" in item and item["font"] is not None:
            font = str(item["font"]).strip()
            low = font.lower()
            is_path = ("/" in font or "\\" in font or low.endswith((".ttf", ".otf", ".ttc")))
            if not font or "\n" in font or "\r" in font:
                raise ValueError(f"{kind}: font must be a font name or path")
            if not is_path and low not in FONT_ALIASES:
                raise ValueError(f"{kind}: font {font!r} must be one of " + ", ".join(FONT_ALIASES) +
                                 " or a .ttf/.otf/.ttc path")
            out["font"] = low if low in FONT_ALIASES else font
        col = item.get("color", item.get("colour"))
        if col is not None:
            if not _is_colour(col):
                raise ValueError(f"{kind}: color {col!r} must be a palette name or #RRGGBB")
            out["color"] = str(col).strip()
        if "background" in item and item["background"] is not None:
            bg = str(item["background"]).strip()
            if bg.lower() not in BACKGROUND_WORDS and not _is_colour(bg):
                raise ValueError(f"{kind}: background {bg!r} must be scrim, none, plate, a palette name or #RRGGBB")
            out["background"] = bg.lower() if bg.lower() in BACKGROUND_WORDS else bg
    else:
        if "opacity" in item and item["opacity"] is not None:
            try:
                v = float(item["opacity"])
            except (TypeError, ValueError):
                raise ValueError(f"{kind}: opacity must be a number in 0..1")
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{kind}: opacity must be between 0 and 1")
            out["opacity"] = v
    return out


def clean_custom_list(kind: str, items):
    if items is None:
        return None
    if isinstance(items, (str, dict)):
        items = [items]
    if not isinstance(items, (list, tuple)):
        raise TypeError(f"{kind} must be a list of dicts or strings, not {type(items).__name__}")
    return [clean_custom(kind, it) for it in items]


def _words(kind: str, item: dict) -> list[str]:
    """key=value tokens for one custom item, in a stable order (quoted by shlex where needed)."""
    first = "text" if kind == "custom_text" else "path"
    order = [first, "where", "panel", "x", "y", "align", "size", "font", "color", "background", "opacity"]
    toks = []
    for k in order:
        if k not in item or item[k] in (None, ""):
            continue
        v = item[k]
        toks.append(f"{k}={shlex.quote(str(v))}")
    return toks


def _parse_custom(kind: str, rest: str):
    try:
        toks = shlex.split(rest)
    except ValueError:
        return None
    item = {}
    for tok in toks:
        if "=" not in tok:
            return None
        k, v = tok.split("=", 1)
        if k in item:
            return None
        item[k] = v
    try:
        return clean_custom(kind, item)
    except (ValueError, TypeError):
        return None


def parse_lines(lines):
    """Read the property tags out of comment lines: (properties, the other lines, unchanged)."""
    props = {}
    keep = []
    scalar_tags = {PREFIX + tag: field for tag, field in FIELDS.items()}
    repeat_tags = {PREFIX + tag: (tag, field) for tag, field in REPEATABLE.items()}
    for raw in lines or []:
        text = str(raw).strip()
        hit = None
        for prefix, field in scalar_tags.items():
            if text == prefix:
                props.pop(field, None)
                hit = (field, "")
                break
            if text.startswith(prefix + " "):
                hit = (field, text[len(prefix) + 1:].strip())
                break
        if hit is None:
            for prefix, (tag, field) in repeat_tags.items():
                if text == prefix:
                    props[field] = []
                    hit = (field, None)
                    break
                if text.startswith(prefix + " "):
                    item = _parse_custom(field, text[len(prefix) + 1:].strip())
                    if item is None:
                        keep.append(raw)
                        hit = ("__kept__", None)
                    else:
                        props.setdefault(field, []).append(item)
                        hit = ("__done__", None)
                    break
        if hit is None:
            keep.append(raw)
        elif hit[0] in ("__kept__", "__done__"):
            continue
        elif hit[0] in FIELDS.values():
            if hit[1]:
                try:
                    cleaned = clean(hit[1], hit[0])
                except (ValueError, TypeError):
                    cleaned = hit[1].strip()
                props[hit[0]] = cleaned if cleaned is not None else hit[1].strip()
            else:
                props.pop(hit[0], None)
    return props, keep


def merge_props(props: dict, more: dict) -> dict:
    """Merge parsed properties from several places (header, before parts, tail)."""
    out = dict(props or {})
    for k, v in (more or {}).items():
        if k in REPEATABLE.values() and isinstance(v, list):
            out.setdefault(k, []).extend(v)
        else:
            out[k] = v
    return out


def to_lines(props) -> list[str]:
    """The 0 !BRICKCAD comment lines for a properties mapping, in a stable order."""
    out = []
    props = props or {}
    for field in ORDER:
        value = props.get(field)
        if not value:
            continue
        if field in REPEATABLE.values():
            tag = next(PREFIX + t for t, f in REPEATABLE.items() if f == field)
            for item in value:
                if isinstance(item, dict):
                    out.append(tag + " " + " ".join(_words(field, item)))
        else:
            out.append(TAG_BY_FIELD[field] + str(value))
    return out
