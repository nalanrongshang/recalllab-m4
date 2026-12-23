"""A local evidence book with scoped, revocable keys and no side effects outside SQLite."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from recall import valid_text
from transfer.keys import text_key,features,layer

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE/"transfer"/"run"
LABELS = ("有用","不相关","无用")
MODES = ("lexical","neural","average")


def parameters(mode="neural",seed=1823):
    if seed not in (1823,2593,3329) or mode not in ("neural","average"):
        raise ValueError("unknown reader")
    path = WEIGHTS/f"reader-{seed}.npz"
    expected = json.loads((WEIGHTS/"trained.json").read_bytes())[path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("checkpoint mismatch")
    prefix = "1." if mode=="neural" else "0."
    with np.load(path,allow_pickle=False) as source:
        values = {name[2:]:source[name] for name in source if name.startswith(prefix)}
    if not values or any(not np.isfinite(value).all() for value in values.values()):
        raise ValueError("invalid weights")
    return values


def phrase(text):
    result=text_key(valid_text(text))
    if not result:
        raise ValueError("no retrievable terms")
    return result


@dataclass(frozen=True)
class Entry:
    uid: str
    session: str
    pointer: str
    anchor: str


@dataclass(frozen=True)
class Recall:
    entry: Entry
    rank: int
    lexical_rank: int
    learned_keys: int
    matched: tuple
    related_feedback: str | None


class AssociationIndex:
    """Store actual keys only; never pad every entry to the length of the longest."""
    def __init__(self,groups):
        if not groups or not all(groups):
            raise ValueError("empty index")
        self.count=len(groups)
        self.sizes=np.array(list(map(len,groups)),dtype="i")
        self.start=np.cumsum(self.sizes)-self.sizes
        self.owner=np.repeat(np.arange(self.count),self.sizes)
        self.total=len(self.owner)
        slots=defaultdict(list)
        self.length=np.zeros(self.total,"f")
        for group,keys in enumerate(groups):
            for local,sequence in enumerate(keys):
                address=self.start[group]+local
                profile=Counter(features(sequence))
                self.length[address]=sum(profile.values())
                for term,value in profile.items():
                    slots[term].append((address,value))
        self.postings={}
        self.full_length=np.add.reduceat(self.length,self.start)
        self.normal=.3+.9*self.full_length/max(self.full_length.mean(),1.e-6)
        for term,rows in slots.items():
            keys,frequency=np.array(rows,dtype="i").T
            targets=self.owner[keys]
            offsets=np.flatnonzero(np.r_[True,targets[1:]!=targets[:-1]])
            present=targets[offsets]
            mass=np.add.reduceat(frequency,offsets)
            term_weight=np.log((self.count+1.)/(len(present)+.5))
            self.postings[term]=(keys.copy(),present,term_weight*2.2*mass/(mass+self.normal[present]))

    def score(self,query,weights=None,attention=True):
        unique=tuple(dict.fromkeys(features(query)))
        lexical=np.zeros(self.count,"f")
        evidence=np.zeros(self.total,"i")
        terms=np.zeros((len(unique),2),"f")
        presence=[]
        for position,word in enumerate(unique):
            posting=self.postings.get(word)
            size=0
            if posting is not None:
                hits,addresses,contribution=posting
                lexical[addresses]+=contribution.astype("f")
                evidence[hits]+=1
                presence.append((hits,position))
                size=len(hits)
            terms[position]=(np.log((self.total+1.)/(size+.5)),isinstance(word,tuple))
        if weights is None:
            return lexical,lexical,evidence
        projections=layer(np.tanh(layer(terms,weights,"word.0")),weights,"word.2")
        shared=np.zeros((self.total,8),"f")
        for items,position in presence:
            shared[items]+=projections[position]
        expanded=np.broadcast_to(projections.sum(0),shared.shape)
        size=np.full((self.total,1),np.log1p(len(unique)),"f")
        values=np.concatenate((shared,expanded,size,np.log1p(self.length)[:,None]),axis=1)
        hidden=np.tanh(layer(np.tanh(layer(values,weights,"key.0")),weights,"key.2"))
        activations=layer(hidden,weights,"attention")[:,0]
        if not attention:
            activations[:]=0.
        peaks=np.maximum.reduceat(activations,self.start)
        positive=np.exp(activations-peaks[self.owner])
        mass=positive/np.add.reduceat(positive,self.start)[self.owner]
        pooled=np.add.reduceat(hidden*mass[:,None],self.start,axis=0)
        logits=layer(np.tanh(layer(pooled,weights,"read.0")),weights,"read.2")[:,0]
        return logits,lexical,evidence


class Book:
    """One caller-authorized project; take an atomic, read-only snapshot for a lookup."""
    def __init__(self,path,project,mode="lexical",seed=1823):
        if mode not in MODES:
            raise ValueError("unknown mode")
        self.mode=mode
        self.project=valid_text(project)
        self.weights=None if mode=="lexical" else parameters(mode,seed)
        self.version=None
        self.db=sqlite3.connect(path,timeout=5)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS book_entry(
              project TEXT NOT NULL, uid TEXT NOT NULL, session TEXT NOT NULL,
              pointer TEXT NOT NULL, anchor TEXT NOT NULL, hidden INTEGER NOT NULL DEFAULT 0,
              PRIMARY KEY(project,uid));
          CREATE TABLE IF NOT EXISTS book_judgment(
              project TEXT NOT NULL, uid TEXT NOT NULL, question TEXT NOT NULL,
              label TEXT NOT NULL, PRIMARY KEY(project,uid,question),
              FOREIGN KEY(project,uid) REFERENCES book_entry(project,uid) ON DELETE CASCADE);
        """)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        self.db.close()

    def remember(self,uid,session,pointer,anchor):
        phrase(anchor)
        with self.db:
            self.db.execute("INSERT INTO book_entry(project,uid,session,pointer,anchor) VALUES(?,?,?,?,?)",
                (self.project,valid_text(uid),valid_text(session),valid_text(pointer),anchor))

    def feedback(self,uid,question,label):
        phrase(question)
        if label not in (*LABELS,None):
            raise ValueError("expected 有用, 不相关, 无用 or None")
        key=(self.project,valid_text(uid),question.strip())
        with self.db:
            if label is None:
                self.db.execute("DELETE FROM book_judgment WHERE project=? AND uid=? AND question=?",key)
            else:
                self.db.execute("""INSERT INTO book_judgment VALUES(?,?,?,?)
                  ON CONFLICT(project,uid,question) DO UPDATE SET label=excluded.label""",(*key,label))

    def deprecate(self,uid,hidden=True):
        if type(hidden) is not bool:
            raise ValueError("hidden must be boolean")
        with self.db:
            result=self.db.execute("UPDATE book_entry SET hidden=? WHERE project=? AND uid=?",
                                   (int(hidden),self.project,valid_text(uid)))
            if result.rowcount!=1:
                raise KeyError(uid)

    def forget(self,uid):
        with self.db:
            result=self.db.execute("DELETE FROM book_entry WHERE project=? AND uid=?",
                                   (self.project,valid_text(uid)))
            return result.rowcount==1

    def history(self,uid):
        return self.db.execute("""SELECT question,label FROM book_judgment
              WHERE project=? AND uid=? ORDER BY rowid""",(self.project,valid_text(uid))).fetchall()

    def _refresh(self):
        version=self.db.total_changes,self.db.execute("PRAGMA data_version").fetchone()[0]
        if version==self.version:
            return
        self.version=None
        self.entries=[Entry(*row) for row in self.db.execute("""SELECT uid,session,pointer,anchor
            FROM book_entry WHERE project=? AND hidden=0 ORDER BY rowid""",(self.project,))]
        additions=defaultdict(list)
        for uid,query in self.db.execute("""SELECT uid,question FROM book_judgment
            WHERE project=? AND label='有用' ORDER BY rowid""",(self.project,)):
            additions[uid].append(query)
        groups=[]
        self.descriptions=[]
        self.words=[]
        for entry in self.entries:
            distinct={}
            for text in [entry.anchor,*additions[entry.uid]]:
                distinct.setdefault(phrase(text),text)
            groups.append(list(distinct))
            self.words.extend(distinct.keys())
            self.descriptions.extend(distinct.values())
        self.index=AssociationIndex(groups) if groups else None
        self.version=version

    def find(self,query,*,limit=4,include_unmatched=False):
        if type(limit) is not int or not 1<=limit<=256:
            raise ValueError("limit must be 1..256")
        words=phrase(query)
        with self.db:
            self.db.execute("BEGIN")
            self._refresh()
        if self.index is None:
            return []
        scores,lexical,evidence=self.index.score(words,self.weights,self.mode=="neural")
        eligible=np.arange(len(self.entries))
        if not include_unmatched:
            eligible=eligible[np.maximum.reduceat(evidence,self.index.start)>0]
        order=eligible[np.argsort(-scores[eligible],kind="stable")][:limit]
        baseline=eligible[np.argsort(-lexical[eligible],kind="stable")]
        positions={item:position for position,item in enumerate(baseline,1)}
        rows=[]
        for rank,owner in enumerate(order,1):
            start=self.index.start[owner]
            size=self.index.sizes[owner]
            choice=start+int(evidence[start:start+size].argmax())
            common=tuple(dict.fromkeys(word for word in words if word in self.words[choice]))
            teaching=self.descriptions[choice] if choice!=start else None
            rows.append(Recall(self.entries[owner],rank,positions[owner],int(size-1),common,teaching))
        return rows
