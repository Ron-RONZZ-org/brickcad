"""check()'s answers kept on disk, from one process to the next.

An agent designs with a script a step: each one a new Python process that opens the model again, and opening a
model checks it whole - every pair of touching parts tested mesh against mesh (a 5,000-part model: 7 s of its
9, most of it building the meshes' trees to test). The answers check() keeps for itself while a process runs
(Analyzer's `_narrow_memo`, each overlapping pair's verdict; `_joint_memo`, each pair of connectors' joint) are
keyed by what decides them - the two parts as files, their very matrices, which connectors - so they hold in the
next process as well: they are written to BRICKCAD_OUT/.brickcad-cache when the Analyzer goes (at the latest when
the process ends) and read when one is made.

The file is named for brickcad's own files, the parts library's folders (a part added or taken away there; a
part's file changed in place is not seen - BRICKCAD_DISK_MEMO=0 after editing one) and the Python, numpy and coal
that do the arithmetic: any change to them is another file, and the old one is not read. BRICKCAD_DISK_MEMO=0
turns it off.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import time
import weakref
from pathlib import Path

_VERSION: dict = {}
NARROW_MOST = 100000              # kept on disk at the most: the last worked out (a 5,000-part model has 17,000
JOINT_MOST = 150000               # pairs and 25,000 joints: 8 MB; these, 40 MB at the most)


def _stamp(p: Path) -> str:
    try:
        st = p.stat()
        return f"{p}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return f"{p}:-"


def version(lib) -> str:
    """brickcad's files and the library's folders, as one short name."""
    key = (str(getattr(lib, "root", "")), str(getattr(lib, "shadow_root", "")))
    if key not in _VERSION:
        h = hashlib.sha1()
        pkg = Path(__file__).resolve().parent
        files = []
        for dirpath, dirnames, filenames in os.walk(pkg):
            dirnames[:] = [d for d in dirnames if d not in ("web", "__pycache__")]   # (the studio's pages: not read)
            files += [Path(dirpath) / f for f in filenames]
        for p in sorted(files):
            h.update(str(p.relative_to(pkg)).encode())
            h.update(p.read_bytes())
        root, shadow = Path(key[0]), Path(key[1])
        for p in (root / "LDConfig.ldr", root / "parts", root / "p", shadow / "parts", shadow / "p"):
            h.update(_stamp(p).encode())
        h.update(str(len(getattr(lib, "index", {}) or {})).encode())
        # (and what does the arithmetic: another numpy or coal may round a contact the other way)
        import sys
        import numpy
        try:
            import coal
            cv = getattr(coal, "__version__", "")
        except Exception:
            cv = "-"
        h.update(f"{sys.version}|{numpy.__version__}|{cv}".encode())
        _VERSION[key] = h.hexdigest()[:16]
    return _VERSION[key]


def where(lib) -> Path | None:
    """The file for this library and this brickcad, or None (no BRICKCAD_OUT, or turned off)."""
    if os.environ.get("BRICKCAD_DISK_MEMO", "1").lower() in ("0", "", "no", "off", "false"):
        return None
    out = os.environ.get("BRICKCAD_OUT")
    if not out:
        return None
    return Path(out) / ".brickcad-cache" / f"check-{version(lib)}.pkl"


def attach(an) -> None:
    """Read what earlier processes kept into a new Analyzer's memos; write its own when it goes."""
    try:
        path = where(an.lib)
    except Exception:
        return
    if path is None:
        return
    narrow = an.__dict__.setdefault("_narrow_memo", {})
    joint = an.__dict__.setdefault("_joint_memo", {})
    try:
        if path.exists():
            with open(path, "rb") as f:
                got = pickle.load(f)
            narrow.update(got.get("narrow", {}))
            joint.update(got.get("joint", {}))
    except Exception:
        pass                                   # (a file half written, or of another numpy: start afresh)
    # (the dicts, not the Analyzer: nothing is kept alive by this - a test session makes hundreds)
    weakref.finalize(an, save, narrow, joint, path, len(narrow), _n_joint(joint))


def _n_joint(joint: dict) -> int:
    return sum(1 for k in joint if k != "world")


def save(narrow: dict, joint: dict, path: Path, n0: int = -1, j0: int = -1) -> bool:
    """Write the memos where they are read from, if they grew; what another process wrote meanwhile is kept."""
    try:
        jo = {k: v for k, v in joint.items() if k != "world"}
        if len(narrow) == n0 and len(jo) == j0:
            return False                       # (nothing new: a process that only read)
        path.parent.mkdir(parents=True, exist_ok=True)
        nw = narrow
        try:
            if path.exists():
                with open(path, "rb") as f:
                    old = pickle.load(f)
                nw = {**old.get("narrow", {}), **nw}
                jo = {**old.get("joint", {}), **jo}
        except Exception:
            pass
        # (past the most, the last worked out: what this process asked of the model as it is now)
        if len(nw) > NARROW_MOST:
            nw = dict(list(nw.items())[-NARROW_MOST:])
        if len(jo) > JOINT_MOST:
            jo = dict(list(jo.items())[-JOINT_MOST:])
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(dict(narrow=nw, joint=jo), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        return True
    except Exception:
        return False
