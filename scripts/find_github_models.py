"""List public GitHub repositories that hold LDraw model files (.ldr/.mpd), with counts and licences."""
import json, sys, time, urllib.request
H = {"User-Agent": "brickcad-corpus", "Accept": "application/vnd.github+json"}
def get(u):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=40) as r:
                return json.loads(r.read())
        except Exception as e:
            err = e; time.sleep(5)
    return {"error": str(err)}
seen = {}
for q in ["ldraw", "ldraw model", "ldraw mpd", "lego mpd", "lego ldr", "lego technic ldraw", "ldraw moc", "lego moc ldraw",
          "lego set ldraw", "leocad", "bricksmith", "lpub3d model", "ldraw city", "lego train ldraw", "mecabricks ldraw"]:
    for page in (1, 2):
        d = get(f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&per_page=50&page={page}")
        for r in d.get("items", []):
            seen[r["full_name"]] = (r["size"], (r.get("license") or {}).get("spdx_id"), r["default_branch"])
        time.sleep(7)
rows = []
for name, (size, lic, br) in seen.items():
    if size > 3_000_000:
        rows.append((name, -1, size, lic)); continue
    t = get(f"https://api.github.com/repos/{name}/git/trees/{br}?recursive=1")
    files = [x for x in t.get("tree", []) if x.get("type") == "blob" and x["path"].lower().endswith((".ldr", ".mpd"))]
    big = [x for x in files if x.get("size", 0) > 2000]
    rows.append((name, len(big), size, lic))
    time.sleep(1.5)
rows.sort(key=lambda r: -r[1])
json.dump(rows, open(sys.argv[1], "w"), indent=0)
for r in rows[:60]:
    print(r)
