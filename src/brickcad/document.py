"""LDraw documents (LDR/MPD): submodels, part instances in world space, steps."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ldraw import MAIN, Library, LFile, Scope, norm_name, role, split_data, split_mpd


@dataclass
class Instance:
    part: str               # normalised part file name, e.g. "3001.dat"
    color: int
    m: np.ndarray           # 4x4 world matrix
    path: tuple             # ((model, ref index), ...) from the main model down to this part
    step: int               # step in the main model at which this instance (or its submodel) appears
    line: int               # line of the part reference in its own model file
    flex: bool = False      # segment of a flexible element (hose, cable, chain, tread...) or a bare primitive
    role: str = "part"      # part | flex | decor

    @property
    def model(self) -> str:
        return self.path[-1][0]


class Document:
    def __init__(self, lib: Library, scope: Scope, main: str, source: str = ""):
        self.lib = lib
        self.scope = scope
        self.main = main
        self.source = source
        self.missing: dict[str, int] = {}

    @classmethod
    def load(cls, lib: Library, path: str | Path) -> "Document":
        path = Path(path)
        text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
        blocks = split_mpd(text)
        if not blocks:
            raise ValueError(f"{path}: empty")
        if len(blocks) == 1 and blocks[0][0] == "main.ldr":
            blocks = [(path.name, blocks[0][1], blocks[0][2])]
        scope = Scope(lib, blocks, str(path), dirs=[path.parent], data=split_data(text) if "!DATA" in text else None)
        return cls(lib, scope, norm_name(blocks[0][0]), str(path))

    @classmethod
    def from_text(cls, lib: Library, text: str, name: str = "model.ldr", dirs=None) -> "Document":
        text = text.lstrip("\ufeff")
        blocks = split_mpd(text)
        if len(blocks) == 1 and blocks[0][0] == "main.ldr":
            blocks = [(name, blocks[0][1], blocks[0][2])]
        scope = Scope(lib, blocks, "<text>", dirs=dirs, data=split_data(text) if "!DATA" in text else None)
        return cls(lib, scope, norm_name(blocks[0][0]))

    def file(self, name: str) -> LFile | None:
        return self.scope.file(name)

    def is_part(self, name: str) -> bool:
        return self.scope.is_part(norm_name(name))

    def instances(self, model: str | None = None) -> list[Instance]:
        out: list[Instance] = []
        self.missing = {}
        root = norm_name(model or self.main)
        f = self.scope.file(root)
        if f is not None and (len(f.tris) or len(f.lines)) and model is None:
            # geometry drawn directly in the model (e.g. converted meshes) counts as one piece
            out.append(Instance(root, MAIN, np.eye(4), ((root, -1),), 0, 0, False, "part"))
        self._walk(root, np.eye(4), MAIN, (), None, out, set(), False)
        return out

    def _walk(self, name, m, color, path, step, out, stack, flex):
        f = self.scope.file(name)
        if f is None:
            return
        flex = flex or f.flex
        if name in stack:
            return
        stack = stack | {name}
        caps = f.caps
        if caps or f.path_caps:
            # (an end named by a number the part has since been moved from: LDCad writes the new one in the
            # lines it generates - 8448's damped shock absorbers name 32183c01 and place 32183c02)
            caps = getattr(f, "_caps_all", None)
            if caps is None:
                # A path's end is a part when parts are built onto it - a motor at the head of its own cable
                # (42043's, drawn in its cable's submodel, was a piece of cable: joined to nothing, it drove
                # nothing), a sensor, a receiver. The end of a hose, of a string or of a chain, and a plug,
                # stay what they were: the survey of the 117 official files with such ends had 46 more
                # collisions and 28 files with more loose pieces when all of them were parts.
                keep = getattr(self, "cap_is_part", None) or self._cap_is_part

                def names(c_):                  # the end as named, and the numbers it has been moved to
                    out_, cf, n_ = [c_], self.scope.file(c_), 0
                    while cf is not None and cf.alias_of and n_ < 4:
                        a_ = norm_name(cf.alias_of)
                        out_.append(a_ if a_.endswith((".dat", ".ldr")) else a_ + ".dat")
                        cf, n_ = self.scope.file(cf.alias_of), n_ + 1
                    return out_
                caps = set(f.caps) | {c_ for c_ in f.path_caps if any(keep(x_) for x_ in names(c_))}
                for c_ in list(caps):
                    cf, n_ = self.scope.file(c_), 0
                    while cf is not None and cf.alias_of and n_ < 4:
                        a_ = norm_name(cf.alias_of)
                        caps.add(a_ if a_.endswith((".dat", ".ldr")) else a_ + ".dat")
                        cf, n_ = self.scope.file(cf.alias_of), n_ + 1
                f._caps_all = caps
        # (whether a name is a part, and its role, asked once per name in a walk: a scene of 375,000 parts asked
        # them for every placed part - round 36)
        isp = self.__dict__.setdefault("_isp", {})
        rol = self.__dict__.setdefault("_rol", {})
        for i, r in enumerate(f.refs):
            c = color if r.color == MAIN else r.color
            mm = m @ r.m
            st = r.step if step is None else step
            p = path + ((name, i),)
            ip = isp.get(r.name)
            if ip is None:
                ip = isp[r.name] = self.is_part(r.name)
            if ip:
                # (the ends of an LDCad spring are its shock absorber's cylinder and rod: 47 official files draw
                # their shock absorbers so, and with the two taken for part of the coil no car had a strut)
                if (flex or r.flex) and r.name.lower().replace("\\", "/") not in caps:
                    ro = "flex"
                else:
                    ro = rol.get(r.name)
                    if ro is None:
                        ro = rol[r.name] = role(r.name, self.scope.file(r.name), self.lib)
                out.append(Instance(r.name, c, mm, p, st, r.line, ro in ("flex", "decor"), ro))
            elif r.name in self.scope.files or self.scope.file(r.name) is not None:
                self._walk(r.name, mm, c, p, st, out, stack, flex or r.flex)
            else:
                self.missing[r.name] = self.missing.get(r.name, 0) + 1

    def _cap_is_part(self, name: str) -> bool:
        """Has what stands at the end of a path a pin hole or an axle hole? (A session gives its own
        `cap_is_part`, with the connectors it has read already; this is for a document on its own.)"""
        try:
            from .session import _what
            from .snap import Connectors
            cdb = getattr(self.lib, "_cap_cdb", None)
            if cdb is None:
                cdb = Connectors(self.lib)
                try:
                    self.lib._cap_cdb = cdb
                except Exception:
                    pass
            return any(_what(c) in ("pin hole", "axle hole") for c in cdb.of(name, self.scope))
        except Exception:
            return False

    def submodels(self) -> list[str]:
        return [n for n in self.scope.order if not self.scope.is_part(n)]
