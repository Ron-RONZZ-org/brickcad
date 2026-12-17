"""Download official models from the LDraw Official Model Repository (OMR).

Usage: python scripts/fetch_omr.py [--series 42,21,8] [--sets 10179-1,...] [--out corpus/omr]

scripts/omr_index.tsv maps OMR page ids to set numbers (tab separated: id, "number | name").
"""
import argparse
import concurrent.futures as cf
import pathlib
import re
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
UA = {"User-Agent": "brickcad-corpus-fetch/0.1"}


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def fetch(sid: str, number: str, out: pathlib.Path) -> str:
    done = list(out.glob(f"{number}*.mpd")) + list(out.glob(f"{number}*.ldr"))
    if done:
        return f"{number}: cached"
    page = get(f"https://library.ldraw.org/omr/sets/{sid}").decode("utf-8", "replace")
    urls = list(dict.fromkeys(re.findall(
        r"https://library\.ldraw\.org/media/omr_models/\d+/[^\"'?\s]+\.(?:mpd|ldr)", page)))
    if not urls:
        return f"{number}: no model file"
    for u in urls:
        name = u.rsplit("/", 1)[1]
        (out / name).write_bytes(get(u))
    return f"{number}: {len(urls)} file(s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="")
    ap.add_argument("--sets", default="")
    ap.add_argument("--out", default=str(ROOT / "corpus" / "omr"))
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for line in (ROOT / "scripts" / "omr_index.tsv").read_text().splitlines():
        sid, rest = line.split("\t", 1)
        index[rest.split(" | ")[0].strip()] = sid
    want = set(s for s in a.sets.split(",") if s)
    prefixes = [p for p in a.series.split(",") if p]
    for num in index:
        if a.all:
            want.add(num)
        base = num.split("-")[0]
        for p in prefixes:
            if base.startswith(p) and len(base) == (5 if p in ("42", "21") else 4):
                want.add(num)
    with cf.ThreadPoolExecutor(4) as ex:
        for msg in ex.map(lambda n: fetch(index[n], n, out), sorted(want)):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
