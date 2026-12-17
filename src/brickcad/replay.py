"""A build script run again: the calls it makes as it made them before are not worked out again.

A designer builds a large scene with a script that starts from an empty model and makes every call itself (5,000
parts: two minutes and more), mends what the checks found, and runs the script again - most of its calls the same
as the time before. Each call's answer is kept on disk (BRICKCAD_OUT/.brickcad-cache/replay.sqlite) under what
decides it: all the calls made before it in the same process, in order, with their arguments (a file named in one
by its content), and brickcad's own files and the parts library (diskmemo.version). A script that makes the same
calls again gets the same answers back without their being worked out, and the model is not built up meanwhile.
At its first call that is not the same - or one that writes a file (save_model, render_model, make_instructions
...), or one that needs the undo history - the model is put back as it stood at that point: from the state kept
on disk at the last point before it (one is kept every two seconds of work, and before and after each call that
writes a file), and the calls made since then are made again.

From there on the calls are worked out, and kept for the next time - until the session stands as it stood before
the same call in a run before: a probe put in that changes nothing (list_parts, describe_model, review, a
picture), another edit that comes to the same model in as many changes. Before each call worked out, all the
session holds that an answer can hang on - its models to the bit, its counters, what one call leaves for the next
(seats_info, what was said once), but not its caches nor its undo history - is written into a digest (3 ms for
2,664 parts); where a run before kept the answer of the same call on a session that stood so, that answer is
taken, and that run's answers from there on (a restaurant's 366 calls with three probes put in after its second
stage: 10.6 s, not the 95 of working them out; round 35). A dry run moves the revision on by two, which every
answer after it says: one put in or taken out is not caught up with. undo, redo and changes hang on the undo
history, which may not be that run's: they are keyed by this run's own calls, and so are the calls after them,
until the session stands as in a run before again.

What a call gets back is what was worked out before for the very same call on a session that stood the very same,
so the answers are the ones working them out again gives. The undo history goes back to the point the model was
put back from: an undo() past it (or changes() since a revision before it) has the model put back from a state
kept further back first - each time further, at the last built from the start, as without this. Scripts run at
once in one folder share the file; an answer that cannot be read (the file busy past its 30 s, a disk full) is
worked out. BRICKCAD_REPLAY=0 turns it off; the MCP server (one long process, nothing run twice) does not use it.
"""
from __future__ import annotations

import atexit
import copy
import hashlib
import json
import marshal
import os
import pickle
import sqlite3
import sys
import threading
import time
import zlib
from pathlib import Path

SNAP_EVERY = 2.0                 # seconds of work between two states kept on disk
DB_MOST = 2_000_000_000          # bytes: past this the states used longest ago go
# calls that write a file or read what is outside the model and its arguments: always made, the model put back first
WRITES = {"save_model", "render_model", "make_instructions", "bom", "sticker_sheet", "animate_turn", "stickers",
          "seats_by_book", "booklet_steps", "check_steps", "parts_box", "compare_step", "drive", "travel"}
# calls that write a file when asked for a picture: the word that asks. (seats draws its candidates with preview=True
# - and was always made, the model brought up to it each time: a restaurant's script run again unchanged spent 6.5
# of its 9 seconds on its seven seats calls. Round 35)
WRITES_WITH_PICTURE = {"part_info": "picture", "linkage": "picture", "sweep": "picture", "hole_map": "picture",
                       "seats": "preview"}
OFF = {"open_viewer", "open_studio", "studio_selection"}                 # (a person edits it from then on)
# the session's own caches: not kept with its state (worked out again when asked for), nor part of what tells one
# state from another. (The pairs plan_steps found pressed together - 2.4 MB at a restaurant's end, pickled again
# into every state kept, a fifth of a rebuild's time - each part's box, a sticker's faces; and the renderer, whose
# buffers on the graphics card cannot be kept: after a script's first picture no state was kept at all, and every
# call tried again. Round 35)
CACHES = {"lib", "an", "_doc_cache", "_mech_cache", "_mech_cache_road", "_mech_cache_slide", "_parts_cache",
          "_kept_for", "_kept_lru", "_docs_by_text", "_cat", "_undo", "_redo", "_hist", "_rend", "_pressed_memo",
          "_local_boxes", "_sticker_kept", "_faces_kept", "_bend_kept", "_room_tester", "_holding_kept"}
S_CACHES = {"s", "cat", "studio", "books"}
# calls whose answer hangs on the undo history (not on the model as it stands): never answered by the state alone
HISTORY = {"undo", "redo", "changes"}


class _NoKey(Exception):
    pass


def _canon(x, files):
    """The argument as plain JSON that tells apart what the call could tell apart (a tuple from a list, an array's
    type), and the files named in it, by their content."""
    import numpy as np
    if x is None or isinstance(x, (bool, int, float)):
        return x
    if isinstance(x, str):
        files.append(x)
        return x
    if isinstance(x, list):
        return [_canon(v, files) for v in x]
    if isinstance(x, tuple):
        return {"(t)": [_canon(v, files) for v in x]}
    if isinstance(x, dict):
        return {"(d)": [[_canon(k, files), _canon(v, files)] for k, v in x.items()]}
    if isinstance(x, (set, frozenset)):
        return {"(s)": sorted(json.dumps(_canon(v, files)) for v in x)}
    if isinstance(x, np.ndarray):
        return {"(a)": [str(x.dtype), list(x.shape), x.tolist()]}
    if isinstance(x, np.generic):
        return {"(n)": [str(x.dtype), x.item()]}
    if isinstance(x, Path):
        files.append(str(x))
        return {"(p)": str(x)}
    raise _NoKey(type(x).__name__)


class _NoState(Exception):
    pass


_REF_FIELDS = ("id", "name", "color", "m", "step", "note", "pre", "raw", "orig")


def _enc(h, x, models_of=None):
    """x written into the hash h so that two values alike give the very same bytes and two that differ do not: a
    tuple from a list, 1 from 1.0 and True, an array by its type, shape and every bit, an object by its class and
    its fields. What cannot be written so (a function, a handle) raises _NoState. models_of: the digest of a dict
    of models kept in the undo history (each worked out once)."""
    import numpy as np
    t = type(x)
    if x is None or t is bool or t is int or t is float or t is str:
        h.update(b"%s:%s\x00" % (t.__name__.encode(), repr(x).encode()))
    elif t is bytes:
        h.update(b"bytes:%d:" % len(x))
        h.update(x)
    elif t is list or t is tuple:
        h.update(b"%s:%d[" % (t.__name__.encode(), len(x)))
        for v in x:
            _enc(h, v, models_of)
        h.update(b"]")
    elif t is dict:
        from .session import Model
        if models_of is not None and x and all(type(v) is Model for v in x.values()):
            h.update(b"models:")
            h.update(models_of(x))
            return
        h.update(b"dict:%d{" % len(x))
        for k, v in x.items():
            _enc(h, k, models_of)
            _enc(h, v, models_of)
        h.update(b"}")
    elif t is set or t is frozenset:
        ds = []
        for v in x:
            h2 = hashlib.blake2b(digest_size=20)
            _enc(h2, v, models_of)
            ds.append(h2.digest())
        h.update(b"%s:%d{" % (t.__name__.encode(), len(ds)))
        for d in sorted(ds):
            h.update(d)
        h.update(b"}")
    elif isinstance(x, np.ndarray):
        if x.dtype == object:
            raise _NoState("an array of objects")
        h.update(b"array:%s:%s:" % (x.dtype.str.encode(), repr(x.shape).encode()))
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, np.generic):
        h.update(b"num:%s:%s\x00" % (x.dtype.str.encode(), repr(x.item()).encode()))
    elif isinstance(x, Path):
        h.update(b"path:%s\x00" % str(x).encode())
    else:
        from .session import Model, Ref
        if t is Ref:
            _refs(h, [x], models_of)
        elif t is Model:
            h.update(b"Model{")
            for k, v in x.__dict__.items():
                if k != "refs":
                    _enc(h, k, models_of)
                    _enc(h, v, models_of)
            _refs(h, x.refs, models_of)
            h.update(b"}")
        elif getattr(t, "__module__", "").startswith("brickcad.") and hasattr(x, "__dict__") and \
                not callable(x):
            h.update(b"obj:%s.%s{" % (t.__module__.encode(), t.__qualname__.encode()))
            _enc(h, dict(x.__dict__), models_of)
            h.update(b"}")
        else:
            raise _NoState(t.__name__)


def _refs(h, refs, models_of=None):
    """A model's parts, every field of each (its matrix to the bit), in their order, in one go: marshal's version 2
    writes equal values alike however they are shared, and a value of a type it does not take is written field by
    field instead. 20,586 parts in 21 ms (40 ms field by field)."""
    import numpy as np
    rows, mats = [], []
    try:
        for r in refs:
            d = r.__dict__
            m = d["m"]
            if len(d) != len(_REF_FIELDS) or type(m) is not np.ndarray or m.dtype == object:
                raise ValueError
            rows.append((d["id"], d["name"], d["color"], d["step"], d["note"], d["pre"], d["raw"], d["orig"],
                         m.dtype.str, m.shape))
            mats.append(m.tobytes())
        blob = marshal.dumps(rows, 2)
    except (ValueError, TypeError, KeyError):
        blob = None
    if blob is not None:
        h.update(b"refs2:%d:%d:" % (len(refs), len(blob)))
        h.update(blob)
        h.update(b"".join(mats))
        return
    words, mats = [], []
    for r in refs:
        d = r.__dict__
        m = d["m"]
        if type(m) is not np.ndarray or m.dtype == object:
            raise _NoState("a part's matrix")
        words.append(f"|{d['id']!r}|{d['name']!r}|{d['color']!r}|{d['step']!r}|{d['note']!r}|{d['pre']!r}|"
                     f"{d['raw']!r}|{d['orig']!r}|{m.dtype.str}{m.shape}")
        mats.append(np.ascontiguousarray(m).tobytes())
        if len(d) != len(_REF_FIELDS):
            # (a field set on a part beside the usual ones)
            h2 = hashlib.blake2b(digest_size=20)
            _enc(h2, {k: v for k, v in d.items() if k not in _REF_FIELDS}, models_of)
            words.append(h2.hexdigest())
    h.update(b"refs:%d:" % len(refs))
    h.update("".join(words).encode())
    h.update(b"".join(mats))


class Journal:
    def __init__(self, mod):
        self.mod = mod                       # the MCP server's module: its session and what it keeps with it
        self.on = os.environ.get("BRICKCAD_REPLAY", "1") != "0"
        self.depth = 0
        self.calls: list = []                # this process's calls: [name, args, kwargs, key after, answer]
        self.pos = -1                        # the call the script has had the answer of (-1: none yet)
        self.real = -1                       # the call the session in memory stands after
        self.root = None                     # the key before the first call
        self.truncated = False               # the session was put back from a state kept: its undo history starts there
        self.put_at = -1                     # (the call it was put back after)
        self.work = 0.0                      # seconds of work since the last state kept
        self.db = None
        self.rows: list = []                 # answers not yet written
        self.snaps: dict = {}                # key -> whether a state is kept for it
        self.replayed = 0
        self.made = 0
        self.differ = 0
        self.files: dict = {}
        self.first_miss = None               # (its number, its name): the first call no run before had made so
        self.synced = 0                      # calls answered where the model stood as in a run before
        self.sync_at = None                  # the call the last of those was: the undo history differs from there
        self._fp_memo: dict = {}             # id -> (a dict of models kept in the history, its digest)
        self._exit = False

    # ------------------------------------------------------------ the disk
    def _open(self):
        if self.db is None:
            out = Path(os.environ.get("BRICKCAD_OUT", "brickcad_out"))
            d = out / ".brickcad-cache"
            d.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(d / "replay.sqlite"), timeout=30, isolation_level=None,
                                      check_same_thread=False)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, answer BLOB, used REAL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS snaps (key TEXT PRIMARY KEY, state BLOB, used REAL)")
            # (the session as it stood before a call, and the call: the key its answer is kept under in the run
            # that made it - where a run whose session stands the same before the same call goes on from)
            self.db.execute("CREATE TABLE IF NOT EXISTS states (key TEXT PRIMARY KEY, at TEXT, used REAL)")
            if not self._exit:
                atexit.register(self.close)
                self._exit = True
        return self.db

    def _answer(self, key):
        # (a file that cannot be read now - two scripts at once in one folder, a disk full: worked out instead)
        try:
            row = self._open().execute("SELECT answer FROM calls WHERE key=?", (key,)).fetchone()
            return zlib.decompress(row[0]).decode("utf-8") if row else None
        except (sqlite3.Error, zlib.error, UnicodeDecodeError, OSError):
            return None

    def _state_at(self, skey):
        try:
            row = self._open().execute("SELECT at FROM states WHERE key=?", (skey,)).fetchone()
            return row[0] if row else None
        except (sqlite3.Error, OSError):
            return None

    def _has_snap(self, key) -> bool:
        if key not in self.snaps:
            try:
                self.snaps[key] = self._open().execute("SELECT 1 FROM snaps WHERE key=?", (key,)).fetchone() is not None
            except (sqlite3.Error, OSError):
                return False
        return self.snaps[key]

    def flush(self):
        if not self.rows:
            return
        db = self._open()
        try:
            db.execute("BEGIN")
            for table, key, blob in self.rows:
                db.execute(f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?)", (key, blob, time.time()))
            db.execute("COMMIT")
        except sqlite3.Error:
            try:
                db.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        self.rows = []

    def close(self):
        try:
            if self.on and self.real == self.pos and self.work > 0.2 and self.pos >= 0:
                self._keep(self.calls[self.pos][3])             # (where the next run that goes on from here starts)
            self.flush()
            if self.db is not None:
                path = Path(self.db.execute("PRAGMA database_list").fetchone()[2])
                if path.stat().st_size > DB_MOST:
                    self.db.execute("DELETE FROM snaps WHERE key IN (SELECT key FROM snaps ORDER BY used "
                                    "LIMIT (SELECT COUNT(*) / 2 FROM snaps))")
                self.db.close()
                self.db = None
            if self.replayed:
                # (where the script first went another way, said: an ice-cream shop's designer read "42 of 208" as
                # its probes having taken the last run's answers away - round 34)
                miss_ = ""
                if self.first_miss:
                    miss_ = (f"; call {self.first_miss[0]} ({self.first_miss[1]}) was the first that was not - the "
                             f"calls after one that changed are worked out again, until the model stands as it "
                             f"stood in a run before")
                    if self.synced:
                        # (a probe or a picture put in early, a dry run taken out: round 35)
                        miss_ += (f" (it stood so again {self.synced} time{'s' if self.synced != 1 else ''}: "
                                  f"the calls from there on were answered)")
                    miss_ += ", and runs of other scripts in this folder take nothing away"
                print(f"brickcad: {self.replayed} of {self.replayed + self.made} calls were answered from the runs "
                      f"before{miss_} (BRICKCAD_REPLAY=0 works them all out again)", file=sys.stderr)
            if self.differ:
                print(f"brickcad: {self.differ} calls made again gave another answer than the one kept",
                      file=sys.stderr)
        except Exception:
            pass

    # ------------------------------------------------------------ keys
    def _root(self) -> str:
        if self.root is None:
            from . import diskmemo
            self.depth += 1
            try:
                lib = self.mod._sess().lib
            finally:
                self.depth -= 1
            env = sorted((k, v) for k, v in os.environ.items() if k.startswith("BRICKCAD_") and k != "BRICKCAD_REPLAY")
            h = hashlib.sha1()
            for x in ("replay 1", diskmemo.version(lib), os.getcwd(), sys.executable, json.dumps(env)):
                h.update(str(x).encode())
                h.update(b"\0")
            self.root = h.hexdigest()
        return self.root

    def _file(self, s: str):
        """A file a string names (as it is, from the folder the script runs in or the output folder): its content."""
        if len(s) > 1024 or "\n" in s or "\0" in s:
            return None
        if not ("." in s or "/" in s or (s.replace("-", "").replace("_", "").isalnum() and len(s) < 64)):
            return None
        out = os.environ.get("BRICKCAD_OUT", "brickcad_out")
        cands = [s] if os.path.isabs(s) else [s, os.path.join(out, s)]
        if "." not in os.path.basename(s):
            cands += [c + ".dat" for c in cands]
        got = []
        for c in cands:
            try:
                st = os.stat(c)
            except (OSError, ValueError):
                continue
            if not os.path.isfile(c):
                continue
            k = (os.path.abspath(c), st.st_size, st.st_mtime_ns)
            if k not in self.files:
                with open(c, "rb") as f:
                    self.files[k] = hashlib.sha1(f.read()).hexdigest()
            got.append([c, self.files[k]])
        return got or None

    def _body(self, name: str, a, k, files_read: bool = True) -> bytes:
        """The call itself - its name, its arguments, the content of the files they name - as bytes."""
        files: list = []
        body = json.dumps([name, _canon(list(a), files), _canon(dict(sorted(k.items())), files)],
                          separators=(",", ":"), allow_nan=True)
        # (a file a call writes is not what it reads: save_model("block_C.mpd") three stages into a script keyed by
        # what the file held before - the last run's end - matched no run before once anything had changed, and
        # every call after it was worked out again: 46 of 370 calls of an inn's script answered, 25 of 363 of a
        # restaurant's, round 34. A call that writes a file changes nothing of the model by a file's content)
        seen = [[f, h] for f in dict.fromkeys(files) for h in [self._file(f)] if h] if files_read else []
        return body.encode() + (json.dumps(seen).encode() if seen else b"")

    def _key(self, prev: str, body: bytes) -> str:
        h = hashlib.sha1(prev.encode())
        h.update(body)
        return h.hexdigest()

    def _skey(self, body: bytes) -> str | None:
        """The session as it stands and the call: what the answer hangs on but for the undo history - None where
        something in the session cannot be told by its value."""
        fp = self._fingerprint()
        if fp is None:
            return None
        h = hashlib.sha1(b"state 1\0")
        h.update(self._root().encode())
        h.update(fp)
        h.update(body)
        return h.hexdigest()

    def _fingerprint(self) -> bytes | None:
        """All the session holds that a call's answer and what it does can hang on - what a state kept holds: the
        models, the counters, what one call leaves for the next (`seats_info`, what was said once) - but not its
        caches, nor the undo history (undo, redo and changes are never answered by the state). 3 ms for a
        restaurant of 2,664 parts, 27 ms for a town of 20,586."""
        s = self.mod._S.get("s")
        h = hashlib.blake2b(digest_size=20)
        try:
            if s is None:
                h.update(b"no session")
            else:
                d = s.__dict__
                for k in sorted(d):
                    if k in CACHES:
                        continue
                    _enc(h, k)
                    # (the model as it was opened - what its faults are told apart from - is a copy nothing
                    # edits: worked out once; a file named instead, by its content)
                    _enc(h, d[k], self._models_of if k == "_ref" else None)
                    if k == "_ref" and isinstance(d[k], dict) and d[k].get("path") is not None:
                        h.update(json.dumps(self._file(str(d[k]["path"]))).encode())
            S = self.mod._S
            h.update(b"S")
            for k in sorted(S):
                if k not in S_CACHES:
                    _enc(h, k)
                    _enc(h, S[k])
            h.update(b"BATCH")
            _enc(h, self.mod._BATCH)
        except (_NoState, RecursionError, TypeError, ValueError, KeyError, AttributeError):
            return None
        return h.digest()

    def _models_of(self, models) -> bytes:
        """The model as it was opened (kept as it was, read only): worked out once."""
        hit = self._fp_memo.get(id(models))
        if hit is not None and hit[0] is models:
            return hit[1]
        h = hashlib.blake2b(digest_size=20)
        _enc(h, dict(models), None)
        if len(self._fp_memo) > 64:
            self._fp_memo.clear()
        self._fp_memo[id(models)] = (models, h.digest())
        return h.digest()

    # ------------------------------------------------------------ the state
    def _state(self):
        s = self.mod._S.get("s")
        st = dict(S={k: v for k, v in self.mod._S.items() if k not in S_CACHES}, BATCH=self.mod._BATCH,
                  sess=None if s is None else {k: v for k, v in s.__dict__.items() if k not in CACHES})
        return zlib.compress(pickle.dumps(st, protocol=5), 1)

    def _keep(self, key):
        if self._has_snap(key):
            return
        try:
            blob = self._state()
        except Exception:
            # (something in it that does not keep: put back by making the calls - and not tried again at once, at
            # every call after it)
            self.work = 0.0
            return
        self.rows.append(("snaps", key, blob))
        self.snaps[key] = True
        self.work = 0.0
        self.flush()

    def _put_back(self, key):
        from .session import Session
        row = self._open().execute("SELECT state FROM snaps WHERE key=?", (key,)).fetchone()
        st = pickle.loads(zlib.decompress(row[0]))
        old = self.mod._S.get("s")
        keep = {k: v for k, v in self.mod._S.items() if k in S_CACHES and k != "s"}
        self.mod._S.clear()
        self.mod._S.update(keep)
        self.mod._S.update(st["S"])
        if st["sess"] is not None:
            s = Session(lib=old.lib if old else None, analyzer=old.an if old else None)
            s.__dict__.update(st["sess"])
            s._undo, s._redo, s._hist = [], [], {}
            self.mod._S["s"] = s
        self.mod._BATCH = st["BATCH"]
        self.truncated = True

    def _fresh(self):
        old = self.mod._S.get("s")
        keep = {k: v for k, v in self.mod._S.items() if k in S_CACHES and k != "s"}
        self.mod._S.clear()
        self.mod._S.update(keep)
        if old is not None:
            from .session import Session
            self.mod._S["s"] = Session.new("model", lib=old.lib, analyzer=old.an)
        self.mod._BATCH = None
        self.truncated = False
        self.put_at = -1
        self.real = -1

    def bring_up(self, whole: bool = False, further: bool = False):
        """The session in memory brought to where the script is: put back from the last state kept on the way, then
        the calls since made again. `further`: from a state kept before the one it was last put back from - the
        calls made again from there give the undo history back to it - or from nothing if none was kept before it;
        `whole`: from nothing, with all its undo history."""
        from_nothing = whole and self.truncated
        if self.real == self.pos and not from_nothing and not further:
            return
        if from_nothing:
            self._fresh()
        start = self.real
        if not from_nothing:
            lo, hi = (-1, self.put_at - 1) if further else (start, self.pos)
            for i in range(hi, lo, -1):
                if self._has_snap(self.calls[i][3]):
                    try:
                        self._put_back(self.calls[i][3])
                        start = self.put_at = i
                    except Exception:
                        self._fresh()
                        start = -1
                    break
            else:
                if further:
                    self._fresh()
                    start = -1
        self.depth += 1
        try:
            for i in range(start + 1, self.pos + 1):
                name, a, k, key, ans = self.calls[i][:5]
                t = time.time()
                got = getattr(self.mod, name)(*copy.deepcopy(a), **copy.deepcopy(k))
                self.work += time.time() - t
                if ans is not None and got != ans:
                    self.differ += 1
                self.real = i
        finally:
            self.depth -= 1
        self.real = self.pos

    # ------------------------------------------------------------ a call
    def active(self) -> bool:
        return self.on and self.depth == 0 and threading.current_thread() is threading.main_thread()

    def _took(self, name, args, key, own, ans):
        """A call answered from a run before: the session in memory is not brought along (made when needed)."""
        self.calls.append([name, args[0], args[1], key, ans, own])
        self.pos += 1
        self.replayed += 1
        return ans

    def call(self, name, inner, a, k):
        if name in OFF:
            self.bring_up()
            self.on = False
            return inner(*a, **k)
        # Each call has two keys. `own`: this run's calls from the first, in order. `key`: the same, but where a run
        # before found the session standing as another run had it before the same call, that run's key from there
        # on - its answers are taken from then on, as it went on. The undo history is not in what was found the
        # same: undo, redo and changes are keyed by this run's own calls again (and the keys after them).
        top = self.calls[self.pos] if self.pos >= 0 else None
        pic = WRITES_WITH_PICTURE.get(name)
        writes = name in WRITES or (pic is not None and (bool(k.get(pic)) or any(x is True for x in a[1:])))
        try:
            body = self._body(name, a, k, files_read=not writes)
            args = copy.deepcopy((a, k))
        except Exception:
            # (an argument that cannot be told by its value: from here on all is worked out, nothing kept)
            self.bring_up()
            self.on = False
            return inner(*a, **k)
        own = self._key(top[5] if top else self._root(), body)
        key = own if top is None or name in HISTORY else self._key(top[3], body)
        if not writes:
            ans = self._answer(key)
            if ans is not None:
                return self._took(name, args, key, own, ans)
            if name not in HISTORY:
                at = self._state_at(key)              # (the same call where a run before went on from)
                if at is not None:
                    ans = self._answer(at)
                    if ans is not None:
                        self.synced += 1
                        return self._took(name, args, at, own, ans)
            if self.first_miss is None:
                self.first_miss = (self.pos + 2, name)
        # worked out: the session brought to where the script is first (with all its undo history, if it reaches
        # further back than the state it was put back from)
        self.bring_up()
        steps = 0
        while self._needs_history(name, a, k):
            # (the undo history back to a state kept further back, each time further, and at the last from
            # nothing: built whole from nothing for one undo(), a restaurant's script run again with three probes
            # put in spent 40 of its 48 seconds on it - round 35)
            steps += 1
            self.bring_up(whole=steps > 4, further=steps <= 4)
        skey = None
        if not writes and name not in HISTORY:
            # the session standing as it stood before the same call in a run before (a probe put in before this,
            # a dry run taken out, an edit that came to the same): that run's answer, and its keys from here on
            skey = self._skey(body)
            at = self._state_at(skey) if skey is not None else None
            if at is not None and at != key:
                ans = self._answer(at)
                if ans is not None:
                    self.rows.append(("states", key, at))      # (a run of this script again goes on there at once)
                    self.synced += 1
                    return self._took(name, args, at, own, ans)
        if writes and self.pos >= 0 and self.work > 0.0:
            self._keep(self.calls[self.pos][3])     # (the next run puts the session back here, not further back)
        self.depth += 1
        t = time.time()
        try:
            out = inner(*a, **k)
        except BaseException:
            self.on = False                         # (the state it left is not known: nothing more is kept)
            raise
        finally:
            self.depth -= 1
        self.work += time.time() - t
        self.made += 1
        self.calls.append([name, args[0], args[1], key, out if isinstance(out, str) else None, own])
        self.pos += 1
        self.real = self.pos
        if isinstance(out, str) and not writes:
            self.rows.append(("calls", key, zlib.compress(out.encode("utf-8"), 1)))
            if skey is not None:
                self.rows.append(("states", skey, key))
        if self.work >= SNAP_EVERY or writes:
            # (and after a call that writes a file: a later run put back past it does not write it again)
            self._keep(key)
        elif len(self.rows) > 2000:
            self.flush()
        return out

    def _needs_history(self, name, a, k) -> bool:
        """Whether the call reaches into the undo history further back than the session in memory has it."""
        if not self.truncated or name not in HISTORY:
            return False
        if self.real != self.pos:
            return True                             # (not known yet: as if it does)
        s = self.mod._S.get("s")
        if s is None:
            return True
        if name == "undo":
            return not s._undo
        if name == "redo":
            return not s._redo
        since = k.get("since", a[0] if a else None)
        try:
            since = int(since)
        except (TypeError, ValueError):
            return True
        return since != s.rev and since not in s._hist


J: Journal | None = None


def attach(mod) -> Journal:
    global J
    J = Journal(mod)
    return J
