"""Experiment: rank a step's new part's seats by how well the step then matches the book's picture.
Official 42044 B (tail.ldr dealt to booklet steps 11-17 by the book's counts). For each new part of steps 11-14:
take it off, list its seats on the rest, render each at the step's camera, rank by outline (and colour) fit,
report the official seat's rank. Read-only."""
import sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np
from PIL import Image
from brickcad.session import Session, render
from brickcad.booklet import booklet_steps, compare_step, step_picture, _mask_of_picture, _norm, _iou
from colour_fit_exp import lab, classes, crop_scale  # noqa: E402  (reuses the experiment's helpers)

SP = sys.argv[1]
pdf = SP + "/dogfood/42044/instructions-1.pdf"
book = booklet_steps(pdf)
cnt = {s["step"]: s["pieces"] for s in book["steps"]}
o = Session.open("corpus/omr/42044-1.mpd")
tail = o.models["42044 - tail.ldr"].refs
plan, k = [], 0
for st in range(11, 18):
    for _ in range(cnt[st]):
        plan.append((tail[k], st)); k += 1

ranks = []
for step in range(12, 18):
    s = Session.new("b")
    ids = {}
    for r, st in plan:
        if st <= step:
            ids[s.add(r.name, r.color, m=r.m, step=st)] = (r, st)
    c = compare_step(s, pdf, book, step, SP + "/rs")
    lat, lon = c["lat"], c["lon"]
    pic, *_ = step_picture(pdf, book, step, SP + "/rs/book")
    target = _norm(_mask_of_picture(pic))
    for rid, (r, st) in list(ids.items()):
        if st != step:
            continue
        others = [x for x in ids if x != rid]
        s2 = Session.new("c")
        for x in others:
            rr, stt = ids[x]; s2.add(rr.name, rr.color, m=rr.m, step=stt)
        try:
            ss = s2.seats(r.name, color=r.color, limit=60)
        except Exception as e:
            print(step, r.name, "seats error", e); continue
        cands = []
        for q in ss:
            poses = [m_ for _, _, m_ in q.members] or [q]
            if getattr(q, "free_spin", False) or getattr(q, "free_slide", False):
                poses = poses + [q.closest_to(r.m)]
            for m_ in poses:
                cands.append(m_.m)
        if not any(np.allclose(M[:3, 3], r.m[:3, 3], atol=1) and np.allclose(M[:3, :3], r.m[:3, :3], atol=0.02)
                   for M in cands):
            cands.append(r.m)                       # make sure the official pose is among them
            print(step, r.name, "(official pose not among seats; added)")
        scores = []
        for M in cands:
            nid = s2.add(r.name, r.color, m=M, step=step)
            render(s2, SP + "/rs/r.png", lat=lat, lon=lon, size=(240, 180), step=step, others="normal")
            m = np.asarray(Image.open(SP + "/rs/r.png").convert("RGB"), float).min(-1) < 235
            scores.append(_iou(_norm(m), target))
            s2.remove(nid)
        off_i = next(i for i, M in enumerate(cands) if np.allclose(M[:3, 3], r.m[:3, 3], atol=1)
                     and np.allclose(M[:3, :3], r.m[:3, :3], atol=0.02))
        better = sum(1 for x in scores if x > scores[off_i] + 1e-4)
        ties = sum(1 for x in scores if abs(x - scores[off_i]) <= 1e-4) - 1
        ranks.append((step, r.name, better + 1, ties, len(cands)))
        print(step, r.name, "official rank", better + 1, "ties", ties, "of", len(cands), "fit", round(scores[off_i], 3),
              "best", round(max(scores), 3))
print("rank 1 (no better):", sum(1 for x in ranks if x[2] == 1), "of", len(ranks))
