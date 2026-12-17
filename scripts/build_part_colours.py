"""data/part_colours_omr.json: the part/colour pairs official models (the corpus's OMR files) use, with counts.
The fallback for "does this part come in this colour" when Rebrickable's inventory table is not in data/.
usage: python scripts/build_part_colours.py   (dev tree on sys.path)"""
import collections, json, pathlib, sys
import multiprocessing as mp


def work(path):
    from brickcad.ldraw import Library, base_name
    from brickcad.document import Document
    global _lib
    try:
        _lib
    except NameError:
        _lib = Library()
    try:
        d = Document.load(_lib, pathlib.Path(path))
        return [(base_name(i.part)[:-4].lower(), i.color) for i in d.instances() if i.role == "part"]
    except Exception:
        return []


if __name__ == "__main__":
    files = sorted(str(p) for p in pathlib.Path("corpus/omr").glob("*.mpd"))
    tab = collections.defaultdict(collections.Counter)
    with mp.Pool(8) as pool:
        for rows in pool.imap_unordered(work, files, chunksize=8):
            for p, c in rows:
                if 0 <= c < 10000 and c not in (16, 24):
                    tab[p][str(c)] += 1
    out = {p: dict(v) for p, v in sorted(tab.items())}
    f = pathlib.Path("src/brickcad/data/part_colours_omr.json")
    f.write_text(json.dumps(out, separators=(",", ":")))
    print(len(files), "models,", len(out), "parts,", sum(len(v) for v in out.values()), "part/colour pairs,", f.stat().st_size // 1024, "KB")
