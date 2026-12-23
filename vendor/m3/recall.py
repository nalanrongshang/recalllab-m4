"""Local, read-on-request evidence locator. It never executes, submits, or injects text."""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import numpy as np

from archive import counts, Index, PublicEvents

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "run"


@dataclass(frozen=True)
class Source:
    key: str
    session: str
    pointer: str
    anchor: str
    rank: int
    index_rank: int
    matched_terms: int


def stamp(value):
    result = int(time.time()) if value is None else value
    if type(result) is not int or not 0 <= result < 2**53:
        raise ValueError("expected UTC seconds")
    return result


def valid_text(item):
    if type(item) is not str or not item.strip() or "\0" in item or len(item) > 8192:
        raise ValueError("nonempty string required, at most 8192 characters")
    return item


def tokenize_zh(text):
    return re.sub(r"([\u3400-\u9fff])", r" \1 ", text)


class Reader:
    def __init__(self, mode="text", seed=1823, folder=DEFAULT):
        if mode not in ("full", "text", "no_event") or seed not in (1823, 2593, 3329):
            raise ValueError("unknown neural reader")
        path = Path(folder) / f"{mode}-{seed}.npz"
        info = json.loads(path.with_suffix(".json").read_bytes())
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["digest"]:
            raise ValueError("changed checkpoint")
        with np.load(path, allow_pickle=False) as model:
            if model["mode"].item() != mode:
                raise ValueError("mode mismatch")
            self.weights = {key:model[key] for key in model.files if key != "mode"}
        if any(not np.isfinite(array).all() for array in self.weights.values()):
            raise ValueError("nonfinite parameters")
        self.mode = mode

    def layer(self, data, key):
        return data @ self.weights[key + ".weight"].T + self.weights[key + ".bias"]

    def logits(self, idf, matches, length, age, messages):
        weights = np.asarray(idf, dtype=np.float32)
        keep = (weights >= 0).astype("f")
        term = self.layer(np.tanh(self.layer(weights[..., None], "term.0")), "term.2") * keep[..., None]
        shared = matches.astype("f") @ term
        query = term.sum(1)
        expand = np.broadcast_to(query[:, None], shared.shape)
        size = keep.sum(1, keepdims=True)
        if self.mode == "full":
            mask = messages[..., 1:].sum(-1)
            events = (np.tanh(self.layer(messages, "message.0")) * mask[..., None]).sum(2)
        else:
            events = np.zeros_like(shared)
        clock = np.zeros_like(age) if self.mode == "text" else age
        pair = np.stack((length, np.broadcast_to(size, length.shape), clock), axis=2)
        cues = np.concatenate((shared, expand, pair, events), axis=2)
        hidden = np.tanh(self.layer(cues, "read.0"))
        scores = self.layer(np.tanh(self.layer(hidden, "read.2")), "read.4")[..., 0]
        empty = self.layer(np.tanh(self.layer(np.column_stack((query, size)), "empty.0")), "empty.2")
        return np.column_stack((empty, scores))


class Shelf:
    """One caller-authorized scope. Treat the database as trusted local storage."""
    def __init__(self, path, scope, mode="text", seed=1823, chinese=False):
        self.reader = Reader(mode, seed)
        self._scope = valid_text(scope)
        self._normalize = tokenize_zh if chinese else str
        self._version = None
        self.db = sqlite3.connect(path, timeout=5)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS m3_source(
                scope TEXT NOT NULL, key TEXT NOT NULL, born INTEGER NOT NULL,
                session TEXT NOT NULL, pointer TEXT NOT NULL, anchor TEXT NOT NULL,
                closed INTEGER, PRIMARY KEY(scope, key));
            CREATE INDEX IF NOT EXISTS m3_source_chronology ON m3_source(scope, born);
            CREATE TABLE IF NOT EXISTS m3_reference(
                scope TEXT NOT NULL, key TEXT NOT NULL, event TEXT NOT NULL, stamp INTEGER NOT NULL,
                PRIMARY KEY(scope, key, event),
                FOREIGN KEY(scope,key) REFERENCES m3_source(scope,key) ON DELETE CASCADE);
        """)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def remember(self, key, session, pointer, anchor, *, at=None):
        when = stamp(at)
        with self.db:
            self.db.execute("INSERT INTO m3_source VALUES(?,?,?,?,?,?,NULL)",
                            (self._scope, valid_text(key), when, valid_text(session),
                             valid_text(pointer), valid_text(anchor)))
        if self._version is not None and self.times and self.times[-1] <= when:
            actual = (self.db.total_changes, self.db.execute("PRAGMA data_version").fetchone()[0])
            if (actual[0] - 1, actual[1]) == self._version:
                self._version = None
                self._append(key, when, anchor)
                self._version = actual

    def _append(self, key, when, anchor):
        terms = counts(self._normalize(anchor))
        row = len(self.keys)
        self.keys.append(key)
        self.times.append(when)
        index = self.index
        index.words.append(tuple(terms))
        length = np.float32(sum(terms.values()))
        index.lengths = np.append(index.lengths, length)
        index.prefix = np.append(index.prefix, index.prefix[-1] + length)
        for term, freq in terms.items():
            existing = index.postings.get(term)
            if existing is None:
                index.postings[term] = (np.array([row], dtype="i"), np.array([freq], dtype="i"))
            else:
                index.postings[term] = (np.append(existing[0], np.int32(row)),
                                        np.append(existing[1], np.int32(freq)))
        store = self.events
        store.born = np.append(store.born, np.int64(when))
        store.stop = np.append(store.stop, np.iinfo(np.int64).max)
        store.amount = np.append(store.amount, np.int64(0))
        store.start = np.append(store.start, np.int64(len(store.stamps) - 1))

    def reference(self, key, event, *, at=None):
        when = stamp(at)
        with self.db:
            changed = self.db.execute("""INSERT INTO m3_reference
                SELECT scope,key,?,? FROM m3_source WHERE scope=? AND key=? AND born<=?""",
                (valid_text(event), when, self._scope, valid_text(key), when))
            if changed.rowcount != 1:
                raise KeyError("reference target absent or event too early")

    def settle(self, key, *, at=None):
        when = stamp(at)
        with self.db:
            changed = self.db.execute("""UPDATE m3_source SET closed=?
                WHERE scope=? AND key=? AND born<=? AND closed IS NULL""",
                (when, self._scope, valid_text(key), when))
            if changed.rowcount != 1:
                raise KeyError("absent, prematurely settled or duplicate event")

    def forget(self, key):
        with self.db:
            changed = self.db.execute("DELETE FROM m3_source WHERE scope=? AND key=?",
                                      (self._scope, valid_text(key)))
        return changed.rowcount == 1

    def _refresh(self):
        version = (self.db.total_changes, self.db.execute("PRAGMA data_version").fetchone()[0])
        if version == self._version:
            return
        records = self.db.execute("""SELECT key, born, anchor, closed FROM m3_source
                            WHERE scope=? ORDER BY born,rowid""", (self._scope,)).fetchall()
        lookup = {row[0]:number for number,row in enumerate(records)}
        self.keys = [row[0] for row in records]
        self.times = [row[1] for row in records]
        self.index = Index(self._normalize(row[2]) for row in records)
        born = np.array(self.times, dtype=np.int64)
        closed = np.array([-1 if row[3] is None else row[3] for row in records], dtype=np.int64)
        notices = defaultdict(list)
        for key, moment in self.db.execute("SELECT key,stamp FROM m3_reference WHERE scope=?", (self._scope,)):
            notices[lookup[key]].append((moment, 1))
        self.events = PublicEvents(born, closed, notices)
        self._version = version

    def find(self, query, *, at=None, limit=4):
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("limit must be 1..256")
        moment = stamp(at)
        terms = tuple(counts(self._normalize(valid_text(query))))
        with self.db:
            self.db.execute("BEGIN")
            self._refresh()
            stop = bisect_left(self.times, moment)
            if not stop or not terms:
                return []
            pool, _, weights, matched, _ = self.index.search(terms, stop)
            age, events = self.events.observe(pool[None], np.array([moment], dtype=np.int64))
            scores = self.reader.logits(weights[None], matched[None], np.log1p(self.index.lengths[pool])[None],
                                        age, events)[0, 1:]
            order = np.argsort(-scores, kind="stable")[:limit]
            result = []
            for rank, item in enumerate(order, 1):
                key = self.keys[pool[item]]
                row = self.db.execute("""SELECT session,pointer,anchor FROM m3_source
                                          WHERE scope=? AND key=?""", (self._scope, key)).fetchone()
                if row is None:
                    raise RuntimeError("stale address")
                result.append(Source(key, *row, rank, int(item)+1, int(matched[item].sum())))
            return result
