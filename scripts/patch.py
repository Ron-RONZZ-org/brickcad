"""Replace text in a file, failing loudly when the target is missing or ambiguous.

    from patch import patch
    patch("src/x.py", [(old, new), ...])
"""
from pathlib import Path


def patch(path, pairs, count=1):
    p = Path(path)
    s = p.read_text()
    for old, new in pairs:
        n = s.count(old)
        if n == 0:
            raise SystemExit(f"patch: target not found in {path}:\n{old[:200]}")
        if count == 1 and n > 1:
            raise SystemExit(f"patch: target occurs {n} times in {path}:\n{old[:200]}")
        s = s.replace(old, new, 1 if count == 1 else -1)
    p.write_text(s)
