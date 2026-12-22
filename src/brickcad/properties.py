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

Each value is one line of text; an empty value clears the property. `PHOTO` is a photo used by the cover in
the role `PHOTOROLE` (`background` = page backdrop, `scene` = finished build in the model card);
`BACKGROUND` is a generated theme, `photo:<name>` for a bundled CC0 photo, or `auto`; `PHOTOFILTER` is a
filter for the photo.
"""
from __future__ import annotations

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
}

ORDER = ("title", "logo", "intended_age", "set_number", "photo", "background", "photo_role", "photo_filter")
TAG_BY_FIELD = {field: PREFIX + tag + " " for tag, field in FIELDS.items()}

ROLES = ("background", "scene")
FILTERS = ("auto", "soft", "blur", "dim", "duotone", "none", "vignette", "mild")


def clean(value, name: str = "value"):
    """One property value as it is kept: trimmed single-line text, or None to clear it."""
    if value is None:
        return None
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
    return text


def parse_lines(lines):
    """Read the property tags out of comment lines: (properties, the other lines, unchanged)."""
    props = {}
    keep = []
    for raw in lines or []:
        text = str(raw).strip()
        hit = None
        for tag, field in FIELDS.items():
            prefix = PREFIX + tag
            if text == prefix:
                props.pop(field, None)
                hit = (field, "")
                break
            if text.startswith(prefix + " "):
                hit = (field, text[len(prefix) + 1:].strip())
                break
        if hit is None:
            keep.append(raw)
        elif hit[1]:
            props[hit[0]] = hit[1]
        else:
            props.pop(hit[0], None)
    return props, keep


def to_lines(props) -> list[str]:
    """The 0 !BRICKCAD comment lines for a properties mapping, in a stable order."""
    out = []
    for field in ORDER:
        value = (props or {}).get(field)
        if value:
            out.append(TAG_BY_FIELD[field] + str(value))
    return out
