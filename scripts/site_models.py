#!/usr/bin/env python3
"""The 3D models of the project's page (docs/): a model file -> one small binary the page's viewer reads.

    python scripts/site_models.py            # every model of the page, into docs/assets/models
    python scripts/site_models.py windmill   # one of them

A file holds each part's mesh once (positions as 16-bit fractions of its box, normals as bytes), where every part
stands, the building steps with the way each part goes in (both from the kernel, studio/scene.py), and the motions
the kernel found (studio/motions.py), kept for each rigid body rather than for each part. It is gzipped; the page
unpacks it with DecompressionStream."""
from __future__ import annotations

import base64
import gzip
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from brickcad import mcp_server
from brickcad.ldraw import paths
from brickcad.session import Session
from brickcad.studio.meshes import mesh_bytes, texture_png, unpack
from brickcad.studio.motions import list_motions, motion_frames
from brickcad.studio.scene import build_plan, colour_table, scene

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "models"
# name on the page (its model file is <name>.mpd in the same folder): motions to bring along
MODELS = {
    "windmill": ["m0"],
    "ferris": ["m0"],
    "bird": ["m0"],
    "scissorlift": ["m0"],
    "clock": ["m0"],
    "carousel": ["m0"],
    "excavator": ["m0", "m1"],
    "ropebridge": ["m0"],
    "supercar": [],
    "bookshop": [],
    "rover": ["m0", "m1"],
    "fighter": [],
    "treehouse": [],
    "bouquet": [],
    "pagoda": [],
    "castle": [],
    "ramen": [],
    "cabin": [],
    "firestation": [],
    "tower": [],
    "train": [],
}
GAP = 0.25          # LDU taken off every side of a part, so the line between two bricks shows
MAX_FRAMES = 160


def quat(R):
    """Unit quaternion (x, y, z, w) of a rotation."""
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    w, v = np.linalg.eigh(K)
    return v[:, np.argmax(w)]


def bodies_of(mats):
    """Frames (f, parts, 3, 4) -> the rigid bodies: (body of each part, frames of each body as [q x y z w, t])."""
    f, n = mats.shape[:2]
    at0 = mats[0]
    inv = np.linalg.inv(at0[:, :, :3])
    D = np.zeros_like(mats)                       # each part's way from where it was at the first frame
    D[..., :3] = np.einsum("fnij,njk->fnik", mats[..., :3], inv)
    D[..., 3] = mats[..., 3] - np.einsum("fnij,nj->fni", D[..., :3], at0[:, :, 3])
    body, reps = np.full(n, -1), []
    centre = at0[:, :, 3].mean(0)
    moved = np.einsum("fnij,j->fni", D[..., :3], centre) + D[..., 3]
    for i in range(n):
        for b, r in enumerate(reps):
            if np.abs(D[:, i, :, :3] - D[:, r, :, :3]).max() < 2e-3 and np.abs(moved[:, i] - moved[:, r]).max() < .25:
                body[i] = b
                break
        else:
            body[i] = len(reps)
            reps.append(i)
    out = np.zeros((len(reps), f, 7), np.float32)
    for b, r in enumerate(reps):
        last = None
        for k in range(f):
            q = quat(D[k, r, :, :3])
            if last is not None and q @ last < 0:
                q = -q
            last = q
            out[b, k, :4] = q
            out[b, k, 4:] = D[k, r, :, 3]
    return body, out


def export(name: str) -> None:
    keys = MODELS[name]
    path = OUT / f"{name}.mpd"
    s = Session.open(str(path))
    plan = build_plan(s)
    if len(plan["steps"]) < 3:                    # saved without building steps: brickcad's own order for it
        with tempfile.TemporaryDirectory() as tmp:
            mcp_server.open_model(path=str(path))
            mcp_server.plan_steps(max_parts=12, bring_forward_hidden=False)
            mcp_server.save_model(path=f"{tmp}/{name}.mpd")
            s = Session.open(f"{tmp}/{name}.mpd")
            plan = build_plan(s)
    sc = scene(s)
    scope = s.doc().scope
    table = colour_table(s.lib)
    cols, col_at = [], {}

    def colour(code):
        k = str(code)
        if k not in col_at:
            c = table.get(k) or dict(rgb=[.8, .2, .8], alpha=1.0, material="")
            col_at[k] = len(cols)
            cols.append([*[round(float(x), 4) for x in c["rgb"]], c["alpha"], c.get("material") or ""])
        return col_at[k]

    meshes, at, pos, nrm, idx = [], {}, [], [], []
    pics, pic_at, pic_bytes, tpos, tuv = [], {}, [], [], []     # printed parts and stickers: their pictures, their faces
    nv = ni = nt = 0
    rows = []
    for r in sc["instances"]:
        own = r.get("paint", r["color"])
        k = r["key"] if at.get(r["key"]) != -2 else (r["key"], own)
        if k not in at:
            head, A = unpack(mesh_bytes(scope, r["key"], "smooth", cache_dir=paths().cache / "studio"))
            if head.get("missing") or not (len(A.get("pos", ())) or len(A.get("tpos", ()))):
                at[k] = -1
                continue
            tex = []
            if head.get("tex"):                   # its picture may show the colour the part is in: a mesh for each
                at[r["key"]] = -2
                k = (r["key"], own)
                for g in head["tex"]:
                    code = own if g["color"] == 16 else g["color"]
                    pk = (g["name"], g.get("digest"), code)
                    if pk not in pic_at:
                        png = texture_png(scope, s.lib, g["name"], int(code))
                        pic_at[pk] = len(pics)
                        pics.append(len(png))
                        pic_bytes.append(png)
                    tex.append([pic_at[pk], nt + g["start"], g["count"]])
                tpos.append(A["tpos"] + A["tnrm"][:, :3] / 127 * .06)
                tuv.append(A["tuv"])
                nt += len(A["tpos"])
            if not len(A.get("pos", ())):
                A = dict(A, pos=np.zeros((1, 3), np.float32), nrm=np.zeros((1, 3), np.int8), idx=np.zeros(0, np.uint32))
            lo, hi = A["pos"].min(0).astype(float), A["pos"].max(0).astype(float)
            c, e = (lo + hi) / 2, hi - lo
            fit = np.where(e > 8 * GAP, (e - 2 * GAP) / np.maximum(e, 1e-9), 1)
            P = c + (A["pos"] - c) * fit
            lo, hi = P.min(0), P.max(0)
            e = np.maximum(hi - lo, 1e-6)
            assert len(P) < 65536, k
            pos.append(np.hstack([np.round((P - lo) / e * 65535), np.zeros((len(P), 1))]).astype("<u2"))
            nrm.append(np.hstack([A["nrm"][:, :3], np.zeros((len(P), 1), np.int8)]).astype(np.int8))
            I = A["idx"].astype("<u2").reshape(-1)
            idx.append(I)
            at[k] = len(meshes)
            meshes.append(dict(v=nv, nv=len(P), i=ni, ni=len(I), lo=lo.round(3).tolist(), e=e.round(3).tolist(),
                               double=bool(head.get("double")), tex=tex,
                               groups=[[-1 if g["color"] == 16 else colour(g["color"]), g["start"], g["count"]]
                                       for g in head["groups"]]))
            nv += len(P)
            ni += len(I)
        if at[k] < 0:
            continue
        rows.append((r["i"], at[k], colour(own), r["id"], np.array(r["m"], float).reshape(4, 4).T[:3]))
    place = {i: n for n, (i, *_) in enumerate(rows)}
    units = list(plan["units"])
    unit_at = {u: n for n, u in enumerate(units)}

    def unit_of(path: str) -> int:                # the plan opens a submodel that has steps of its own: p1.p5, not p1
        while path not in unit_at:
            path = path.rpartition(".")[0]
        return unit_at[path]

    mats = np.array([r[4] for r in rows], np.float32)
    motions, frames, belongs = [], [], []
    for key in keys:
        m = next(r for r in list_motions(s)["motions"] if r["key"] == key)
        r = motion_frames(s, m["part"], m["about"], m["mode"])
        M = np.frombuffer(base64.b64decode(r["mats"]), np.float32).reshape(len(r["q"]), len(r["moving"]), 4, 3)
        M = M.transpose(0, 1, 3, 2).astype(float)
        q, rods = np.array(r["q"], float), r.get("rods")
        most = max(MAX_FRAMES, int((q[-1] - q[0]) / 60) if r["unit"] == "degrees" else 0)   # 60 degrees a frame at most
        if len(q) > most:
            keep = np.unique(np.linspace(0, len(q) - 1, most).round().astype(int))
            q, M, rods = q[keep], M[keep], [rods[i] for i in keep] if rods else rods
        body, way = bodies_of(M)
        # a step of a half turn or more would be drawn the short way round: those motions keep their steps small
        turn = 2 * np.arccos(np.clip(np.abs(np.einsum("bfk,bfk->bf", way[:, 1:, :4], way[:, :-1, :4])), 0, 1))
        assert turn.max() < np.radians(150), (name, key, np.degrees(turn.max()))
        b = np.full(len(rows), 255, np.uint8)
        for j, i in enumerate(r["moving"]):
            if i in place:
                b[place[i]] = body[j]
        base = M[0]
        for j, i in enumerate(r["moving"]):       # the motion's first frame may not be the model as it was drawn
            if i in place:
                r0 = rows[place[i]]
                rows[place[i]] = (*r0[:4], r0[4], base[j])
        motions.append(dict(key=key, unit=r["unit"], free=bool(r["free"]), range=[float(q[0]), float(q[-1])],
                            q=[round(float(x), 2) for x in q], bodies=len(way), parts=len(r["moving"]),
                            rods=[[[round(float(x), 2) for x in a] for a in f] for f in rods] if rods else None,
                            start=round(float(r.get("at", 0) or 0), 2)))
        first = np.array([row[5] if len(row) > 5 else row[4] for row in rows], np.float32)
        frames.append((way.astype("<f4"), first.astype("<f4")))
        rows = [row[:5] for row in rows]
        belongs.append(b)
    lo, hi = sc["bbox"]
    arrays = [("pos", np.concatenate(pos)), ("nrm", np.concatenate(nrm)), ("idx", np.concatenate(idx)),
              ("mat", mats.astype("<f4")),
              ("inst", np.array([[r[1], r[2], unit_of(r[3])] for r in rows], "<u2"))]
    if nt:
        arrays += [("tpos", np.concatenate(tpos).astype("<f4")), ("tuv", np.concatenate(tuv).astype("<f4")),
                   ("pics", np.frombuffer(b"".join(pic_bytes), np.uint8))]
    for n, (w, f) in enumerate(frames):
        arrays += [(f"way{n}", w), (f"first{n}", f), (f"body{n}", belongs[n])]
    head = dict(name=name, parts=sc["n_parts"], box=[lo, hi], floor=sc["floor_y"], colours=cols, pics=pics, meshes=meshes,
                steps=[[unit_at[u] for u in st["units"] if u in unit_at] for st in plan["steps"]],
                units=[[round(float(x), 3) for x in plan["units"][u]["frm"]] for u in units], motions=motions,
                strings=sc.get("strings") or [])
    table_, blobs, off = [], [], 0
    for n, a in arrays:
        raw = np.ascontiguousarray(a).tobytes()
        raw += b"\0" * (-len(raw) % 4)
        table_.append([n, str(a.dtype), list(a.shape), off])
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(dict(head, arrays=table_), separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 4)
    data = gzip.compress(struct.pack("<I", len(hj)) + hj + b"".join(blobs), 9, mtime=0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.bin").write_bytes(data)
    print(f"{name}: {sc['n_parts']} parts, {len(meshes)} shapes, {ni // 3} triangles, "
          f"{[(m['key'], m['bodies'], len(m['q'])) for m in motions]}, {len(data) / 1024:.0f} KB", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or MODELS:
        export(n)
