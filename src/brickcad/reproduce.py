"""Guided multi-step reproduction of a physical model from reference photos: the checklist stages, the
target-vs-placed inventory, next-step recommendations, comparison verification and the finish gate. Built on
the one-step tools (place_on_grid, seats/attach, check, bom, render)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import reference

# the last refused placement this process saw (mcp_server's wrapper notes it): the status and the next steps
# repeat its hints, so a designer reading status() sees why the last part did not go in without scrolling back
_LAST_REFUSAL = None


def note_refusal(tool: str, info: dict) -> None:
    """Remember the last refused placement (tool name, error text, hints)."""
    global _LAST_REFUSAL
    _LAST_REFUSAL = dict(tool=tool, at=time.time(), **{k: v for k, v in info.items() if k != "error"},
                         error=str(info.get("error", ""))[:400])


def last_refusal() -> dict | None:
    return dict(_LAST_REFUSAL) if _LAST_REFUSAL else None


def _snapshot(d: Path, s) -> dict:
    """Write the model as it stands into the reference folder: the session lives in memory and a server crash
    would lose an unsaved build."""
    p = d / "model_snapshot.mpd"
    try:
        s.save(str(p))
        return {"snapshot": str(p.resolve())}
    except Exception as e:      # (a snapshot is a convenience: the status / comparison still stand without it)
        print(f"warning (brickcad): could not write the model snapshot {p}: {type(e).__name__}: {e}",
              file=sys.stderr)
        return {"snapshot_error": f"{type(e).__name__}: {e}"[:200]}


STAGES = [
    {"id": "inventory", "title": "Inventory: list every part from the photos (parts_search / part_info, colour, count)"},
    {"id": "measure", "title": "Measure: calibrate the photo and read the stud grid (reference_calibrate, reference_grid)"},
    {"id": "build", "title": "Build: place the parts on the grid and join them (place_on_grid, seats/attach)"},
    {"id": "verify", "title": "Verify against the photo and close (reference_verify, reproduce_verify)"},
]

PLACE_HINT = ("Place on the grid with place_on_grid(part, color, cell=[i, k], level=L) from the calibrated "
              "grid; when the part bridges or sits on existing parts, first call seats(part, onto=[ids], "
              "to_all=True) and attach(seat=k); never guess a level on a smooth top (the engine refuses it).")


def _health(s) -> dict:
    try:
        chk = s.check()
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
    cols = len(chk.get("collisions") or []) or int(chk.get("n_collisions") or 0)
    loose = chk.get("loose") or []
    pieces = chk.get("pieces")
    return {
        "parts": chk.get("parts"),
        "joints": chk.get("joints"),
        "ok": bool(chk.get("ok")),
        "collisions": cols,
        "pieces": pieces,
        "loose": len(loose),
        "hints": list(chk.get("hints") or [])[:5],
    }


def _stage_rows(st: dict, diff: dict, health: dict, calibrated: bool) -> list[dict]:
    have_inv = bool(st.get("inventory"))
    built = bool(diff.get("target_total", 0)) and diff.get("missing_total", 0) == 0 and \
        not diff.get("extras") and health.get("ok")
    verified = bool((st.get("last_verify") or {}).get("passed"))
    done = [have_inv, bool(calibrated), built, verified]
    return [dict(**row, done=bool(done[i])) for i, row in enumerate(STAGES)]


def _recommend(st: dict, diff: dict, health: dict, calibrated: bool) -> list[dict]:
    out = []
    views = st.get("views") or {}
    if not views:
        return [{"tool": "reference_add", "args": {"path": "<photo>", "name": st.get("name", "")},
                 "why": "add the reference photo(s) first (parts photo and build photo as separate views)"}]
    if not st.get("inventory"):
        out.append({"tool": "reference_colours", "args": {"view": next(iter(views))},
                    "why": "sample the photo's colour palette to identify the parts and colours"})
        out.append({"tool": "reference_inventory",
                    "args": {"add": [{"part": "<code>", "color": "<colour>", "count": 1,
                                      "evidence": "photo region"}]},
                    "why": "write down the exact target parts/colours/counts from the photos; only listed parts "
                           "may enter the model"})
        return out
    if not calibrated:
        v = next(iter(views))
        out.append({"tool": "reference_calibrate",
                    "args": {"view": v, "points": [[0.1, 0.5], [0.1, 0.7]], "stud_distance": 4, "unit": "stud"},
                    "why": "calibrate pixels-per-stud from two points of known distance, then reference_grid"})
        out.append({"tool": "reference_grid", "args": {"view": v},
                    "why": "draw the stud/plate grid to read positions in cells and levels"})
    rows = diff.get("rows") or []
    missing = [r for r in rows if r.get("missing", 0) > 0]
    if missing:
        for r in missing[:8]:
            out.append({"tool": "place_on_grid / seats / attach",
                        "args": {"part": r.get("part"), "color": r.get("color"), "missing": r.get("missing")},
                        "why": f"place {r.get('missing')} more {r.get('part')} ({r.get('color')}): " + PLACE_HINT})
    extras = diff.get("extras") or []
    if extras:
        out.append({"tool": "undo / remove / recolour",
                    "args": {"extras": extras[:8]},
                    "why": "parts placed but not in the inventory: remove them or add them to the inventory "
                           "with photo evidence if they are real"})
    if not missing and not extras and not health.get("ok"):
        out.append({"tool": "check / review / seats",
                    "args": {}, "why": "fix the model health before verifying: "
                                       f"ok={health.get('ok')} collisions={health.get('collisions')} "
                                       f"pieces={health.get('pieces')} loose={health.get('loose')}",
                    "hints": health.get("hints") or []})
    lv = st.get("last_verify") or {}
    if st.get("finished") and not missing and not extras and health.get("ok") and lv.get("passed"):
        out.append({"tool": "save_model / instructions / publish",
                    "args": {"report": "references/<name>/report.md"},
                    "why": "the reproduction is closed (report.md written): save the model, build the "
                           "instructions and BOM; publish with license='Q613'"})
        return out
    ref_ = last_refusal()
    if ref_ and (missing or extras or not health.get("ok")):
        out.append({"tool": "fix the refused placement",
                    "args": {"tool": ref_.get("tool"), "error": ref_.get("error", "")[:160]},
                    "why": "the last placement was refused (nothing was placed): act on its hints before "
                           "retrying the missing parts",
                    "hints": {k: v for k, v in ref_.items() if k not in ("tool", "at", "error")}})
    if not missing and not extras and health.get("ok"):
        if not lv:
            v = next(iter(views))
            out.append({"tool": "reference_verify", "args": {"view": v},
                        "why": "compare a front render against the photo (silhouette IoU, colour difference, "
                               "side-by-side image) and inspect the image"})
        elif not lv.get("passed"):
            out.append({"tool": "reference_verify",
                        "args": {"view": lv.get("view", next(iter(views)))},
                        "why": f"last comparison did not pass: iou={lv.get('silhouette_iou')} "
                               f"(min {lv.get('min_iou')}), aspect_diff={lv.get('aspect_diff')}; inspect "
                               f"{lv.get('image')} and fix the silhouette/parts"})
        else:
            out.append({"tool": "reproduce_finish", "args": {},
                        "why": "inventory complete, model healthy, reference comparison passed: close the "
                               "reproduction and write its report"})
    return out


def start(root: Path, name: str, stages=None, s=None) -> dict:
    global _LAST_REFUSAL
    _LAST_REFUSAL = None
    st = reference.load_state(root, name)
    if not st.get("stages") or stages:
        st["stages"] = [dict(s_) for s_ in (stages or STAGES)]
    if not st.get("created"):
        st["created"] = time.time()
    reference.save_state(root, name, st)
    return status(root, name, s)


def status(root: Path, name: str, s=None) -> dict:
    st = reference.load_state(root, name)
    views = st.get("views") or {}
    calibrated = any(bool(v.get("calibration")) for v in views.values())
    d = reference.ref_dir(root, name)
    if s is None:
        diff = {"rows": [], "extras": [], "target_total": sum(int(e.get("count", 0)) for e in st.get("inventory") or []),
                "placed_total": 0, "missing_total": sum(int(e.get("count", 0)) for e in st.get("inventory") or []),
                "matched_total": 0}
        health = {"ok": None, "note": "no model session"}
    else:
        diff = reference.inventory_diff(st.get("inventory") or [], s.bom())
        health = _health(s)
        health.update(_snapshot(d, s))
    views_out = {}
    for v, m in views.items():
        img_key = "ortho" if m.get("active") == "ortho" and m.get("ortho") else "clean"
        fn = m.get(img_key) or ""
        views_out[v] = {
            "image": str((d / fn).resolve()) if fn else "",
            "width": m.get("width"), "height": m.get("height"),
            "rectified": bool(m.get("rectified")),
            "calibrated": bool(m.get("calibration")),
            "calibration": m.get("calibration"),
            "grid": str((d / m["grid"]).resolve()) if m.get("grid") else None,
        }
    return {
        "name": st.get("name") or reference.slug(name),
        "reference_dir": str(d.resolve()),
        "views": views_out,
        "calibrated": calibrated,
        "inventory": diff,
        "model": health,
        "stages": _stage_rows(st, diff, health, calibrated),
        "last_verify": st.get("last_verify"),
        "finished": bool(st.get("finished")),
        "finished_at": st.get("finished_at"),
        "waivers": st.get("waivers") or [],
        "last_refusal": last_refusal(),
        "next": _recommend(st, diff, health, calibrated),
    }


def next_steps(root: Path, name: str, s) -> dict:
    st_ = status(root, name, s)
    return dict(name=st_["name"], next=st_["next"], stages=st_["stages"],
                missing_total=st_["inventory"].get("missing_total"),
                extras=len(st_["inventory"].get("extras") or []),
                model=st_["model"])


def verify(root: Path, name: str, s, view: str = "front", render_fn=None, lat: float = 0.0, lon: float = 0.0,
           min_iou: float = 0.55) -> dict:
    st = reference.load_state(root, name)
    img_p, mask_p, meta = reference.active_files(root, name, view)
    if render_fn is None:
        raise ValueError("verify needs render_fn (session render)")
    d = reference.ref_dir(root, name)
    rp = d / f"{reference.slug(view)}_render.png"
    w = int(max(400, min(1000, int(meta.get("width") or 600))))
    h = int(max(400, min(1000, int(meta.get("height") or 600))))
    render_fn(s, str(rp), lat=float(lat), lon=float(lon), size=(w, h), perspective=False, others="normal")
    out_png = d / f"{reference.slug(view)}_compare.png"
    cmp = reference.compare(img_p, mask_p, rp, out_png, min_iou=min_iou,
                            balance=meta.get("illuminant_gain"))
    lv = dict(view=view, at=time.time(), model_render=str(rp.resolve()),
              reference_image=str(img_p.resolve()), **cmp)
    lv.update(_snapshot(d, s))
    st["last_verify"] = lv
    if not lv.get("passed") and st.get("finished"):
        # (a closed reproduction that now fails its check is no longer closed: report.md is stale)
        st["finished"] = False
        st["finished_at"] = None
        lv["reopened"] = "this comparison failed: the reproduction is no longer marked finished"
    reference.save_state(root, name, st)
    return lv


def _issues(st: dict, diff: dict, health: dict) -> list[str]:
    lv = st.get("last_verify") or {}
    issues = []
    if not st.get("inventory"):
        issues.append("no target inventory recorded: call reference_inventory first")
    if diff.get("missing_total", 0) > 0:
        miss = [f"{r['part']} {r['color']} x{r['missing']}" for r in diff.get("rows", []) if r.get("missing")]
        issues.append("missing from the model: " + ", ".join(miss[:8]))
    if diff.get("extras"):
        ext = [f"{r['part']} x{r['placed']}" for r in diff.get("extras", [])[:8]]
        issues.append("placed but not in the inventory: " + ", ".join(ext))
    if not health.get("ok"):
        issues.append(f"model health not ok: collisions={health.get('collisions')} "
                      f"pieces={health.get('pieces')} loose={health.get('loose')}")
    if not lv:
        issues.append("no reference comparison yet: call reference_verify / reproduce_verify")
    elif not lv.get("passed"):
        issues.append(f"reference comparison did not pass: silhouette_iou={lv.get('silhouette_iou')} "
                      f"(min {lv.get('min_iou')})")
    return issues


def write_report(root: Path, name: str, st: dict, diff: dict, health: dict, lv: dict) -> Path:
    d = reference.ref_dir(root, name)
    rep = d / "report.md"
    lines = [f"# Reproduction report: {st.get('name') or name}", "", f"Reference: {d}", ""]
    lines += ["## Inventory", "", "| part | colour | target | placed | missing | evidence |", "|---|---|---|---|---|---|"]
    for r in diff.get("rows", []):
        lines.append(f"| {r.get('part')} | {r.get('color')} | {r.get('target')} | {r.get('placed')} | "
                     f"{r.get('missing')} | {str(r.get('evidence') or '').replace('|', '/')} |")
    if diff.get("extras"):
        lines += ["", "Extras (placed but not in the inventory): " +
                  ", ".join(f"{e['part']} x{e['placed']}" for e in diff["extras"])]
    lines += ["", "## Model", "", f"- parts: {health.get('parts')}, joints: {health.get('joints')}, ok: {health.get('ok')}",
              f"- collisions: {health.get('collisions')}, pieces: {health.get('pieces')}, loose: {health.get('loose')}"]
    if lv:
        lines += ["", "## Reference comparison", "",
                  f"- view: {lv.get('view')}, silhouette IoU: {lv.get('silhouette_iou')} (min {lv.get('min_iou')}), "
                  f"colour MAE: {lv.get('colour_mae')}, aspect diff: {lv.get('aspect_diff')}",
                  f"- image: {lv.get('image')}"]
    if st.get("waivers"):
        lines += ["", "## Accepted deviations", ""] + [f"- {w.get('reason')}: {'; '.join(w.get('issues') or [])}"
                                                       for w in st["waivers"]]
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep


def finish(root: Path, name: str, s, accept_deviations: str = "") -> dict:
    st = reference.load_state(root, name)
    diff = reference.inventory_diff(st.get("inventory") or [], s.bom())
    health = _health(s)
    lv = st.get("last_verify") or {}
    issues = _issues(st, diff, health)
    if issues and not str(accept_deviations or "").strip():
        return dict(ok=False, issues=issues, inventory=diff, model=health, last_verify=lv or None,
                    note="fix the issues above, or call reproduce_finish(accept_deviations='<reason>') to "
                         "record them as accepted deviations")
    if issues:
        st.setdefault("waivers", []).append(dict(at=time.time(), reason=str(accept_deviations), issues=issues))
    st["finished"] = True
    st["finished_at"] = time.time()
    reference.save_state(root, name, st)
    rep = write_report(root, name, st, diff, health, lv)
    health.update(_snapshot(reference.ref_dir(root, name), s))
    return dict(ok=True, report=str(rep.resolve()), inventory=diff, model=health, last_verify=lv or None,
                waivers=st.get("waivers") or [],
                note="reproduction complete; the report is written next to the reference")


def report(root: Path, name: str, s) -> dict:
    """(Re)write report.md from the current state without closing or reopening the reproduction."""
    st = reference.load_state(root, name)
    diff = reference.inventory_diff(st.get("inventory") or [], s.bom())
    health = _health(s)
    health.update(_snapshot(reference.ref_dir(root, name), s))
    lv = st.get("last_verify") or {}
    rep = write_report(root, name, st, diff, health, lv)
    return dict(ok=True, report=str(rep.resolve()), finished=bool(st.get("finished")),
                issues=_issues(st, diff, health), inventory=diff, model=health, last_verify=lv or None,
                note="report rewritten; the reproduction's finished state is unchanged")
