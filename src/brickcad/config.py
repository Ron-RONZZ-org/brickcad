"""Where brickcad finds its data. Override with BRICKCAD_LDRAW, BRICKCAD_SHADOW, BRICKCAD_CACHE."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    ldraw: Path
    shadow: Path
    overlay: Path
    cache: Path


def paths() -> Paths:
    data = ROOT / "data"
    return Paths(
        ldraw=Path(os.environ.get("BRICKCAD_LDRAW", data / "ldraw")),
        shadow=Path(os.environ.get("BRICKCAD_SHADOW", data / "shadow")),
        overlay=Path(__file__).resolve().parent / "overlay",
        cache=Path(os.environ.get("BRICKCAD_CACHE", Path.home() / ".cache" / "brickcad")),
    )
