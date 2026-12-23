"""Frozen address sets. No answer content, labels or titles enter a similarity model."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import sys

import numpy as np

from sources import BASE, M3_ROOT, PREVIOUS, CACHE, digest, read

M3 = M3_ROOT
sys.path.insert(0, str(M3 / "transfer"))
sys.path.insert(1, str(M3))
from keys import text_key
from splits import distinct, testing, raw, support, SEEDS

PRIMARY = ("cic", "doc", "cmrc")
REFERENCE = ("banking", "massive")
LANGUAGE = {"fit": "en", "dev": "en", "cic": "zh", "doc": "en",
            "cmrc": "zh", "banking": "en", "massive": "zh"}


@dataclass
class Episodes:
    name: str
    groups: list
    queries: list
    truth: np.ndarray
    removed: dict

    @property
    def bank(self):
        return [key for group in self.groups for key in group] + self.queries

    def signature(self):
        return hashlib.sha256(json.dumps([self.groups, self.queries, self.truth.tolist(), self.removed],
                              separators=(",", ":"), ensure_ascii=False).encode("utf8")).hexdigest()

    def history(self, seed):
        chosen, addresses = support(self.groups, seed, 5)
        return chosen, addresses

    def describe(self):
        all_keys = self.bank
        counts = list(map(len, self.groups))
        if len(set(all_keys)) != len(all_keys) or any(not key for key in all_keys):
            raise ValueError("duplicate or empty request")
        if len(self.queries) != len(self.truth) or (len(self.truth) and
                (self.truth.min() < 0 or self.truth.max() >= len(self.groups))):
            raise ValueError("unaligned queries")
        return dict(name=self.name, groups=len(counts), keys=sum(counts),
                    min_keys=min(counts), max_keys=max(counts), queries=len(self.queries),
                    covered=len(set(self.truth)), excluded=self.removed, signature=self.signature())


def cleaned(name, history, queries):
    known = defaultdict(set)
    blocked = distinct("clinc")[1]
    removed = Counter()
    for query, address in history:
        tokens = text_key(query)
        if not tokens or tokens in blocked:
            removed["history_empty_or_fit"] += 1
            continue
        known[tokens].add(address)
    stored = defaultdict(list)
    for tokens, targets in known.items():
        if len(targets) == 1:
            stored[next(iter(targets))].append(tokens)
        else:
            removed["history_ambiguous_keys"] += 1
    removed["history_rows"] = len(history)
    addresses = sorted(stored)
    lookup = {address: pos for pos, address in enumerate(addresses)}
    unique = set()
    tests, targets = [], []
    for query, address in queries:
        tokens = text_key(query)
        if not tokens or tokens in blocked:
            removed["empty_or_fit"] += 1
        elif tokens in known:
            removed["support"] += 1
        elif tokens in unique:
            removed["duplicate"] += 1
        elif address not in lookup:
            removed["no_existing_address"] += 1
        else:
            tests.append(tokens)
            unique.add(tokens)
            targets.append(lookup[address])
    removed["raw_queries"] = len(queries)
    return Episodes(name, [stored[address] for address in addresses], tests,
                    np.array(targets, dtype="i"), dict(removed))


def doc_rows(part):
    data = json.loads(read("doc-" + part + ".json"))["dial_data"]
    calls = []
    ids = set()
    for domain, documents in data.items():
        for document, dialogs in documents.items():
            for session in dialogs:
                first = session["turns"][0]
                if first["role"] != "user" or session["dial_id"] in ids:
                    raise ValueError("dialogue structure")
                ids.add(session["dial_id"])
                calls.append((first["utterance"], (domain, document)))
    return calls, ids


def missing_docs():
    history, _ = doc_rows("train")
    queries, _ = doc_rows("dev")
    blocked = set(distinct("clinc")[1])
    known = defaultdict(set)
    for question, target in history:
        key = text_key(question)
        if key and key not in blocked:
            known[key].add(target)
    available = {next(iter(items)) for items in known.values() if len(items) == 1}
    avoid = blocked | set(known) | set(load("doc").queries)
    groups = {}
    unique = {}
    for question, target in queries:
        key = text_key(question)
        if key and key not in avoid and target not in available:
            unique.setdefault(key, groups.setdefault(target, len(groups)))
    return list(unique), np.array(list(unique.values()), dtype="i")


def load(name):
    previous = json.loads((M3 / "transfer/run/lock.json").read_bytes())
    for filename, expected in previous["corpus"].items():
        if digest(PREVIOUS / filename) != expected:
            raise ValueError("prior data changed")
    if name in REFERENCE:
        return Episodes(name, *testing(name))
    if name in ("fit", "dev"):
        entries, train_keys, labels = distinct("clinc")
        sequence = np.random.default_rng(7319).permutation(len(entries))
        chosen = sequence[:120] if name == "fit" else sequence[120:]
        if name == "fit":
            return Episodes(name, [entries[key] for key in chosen], [], np.array([], dtype="i"), {})
        order = {labels[index]: pos for pos, index in enumerate(chosen)}
        questions = {}
        for text, label in raw("clinc", "val"):
            tokens = text_key(text)
            if tokens and label in order and tokens not in train_keys:
                questions.setdefault(tokens, order[label])
        return Episodes(name, [entries[key] for key in chosen], list(questions),
                        np.array(list(questions.values()), dtype="i"), {})
    if name == "cic":
        def pairs(part):
            rows = (json.loads(line) for line in read(f"cic-{part}.json").splitlines())
            return [(row["sentence"], row["label"]) for row in rows]
        return cleaned(name, pairs("train"), pairs("test"))
    if name == "doc":
        first, train_ids = doc_rows("train")
        last, dev_ids = doc_rows("dev")
        if train_ids & dev_ids:
            raise ValueError("same conversation occurs twice")
        return cleaned(name, first, last)
    if name == "cmrc":
        first, last = [], []
        paragraphs = [part for item in json.loads(read("cmrc-dev.json"))["data"] for part in item["paragraphs"]]
        if len({part["context"] for part in paragraphs}) != len(paragraphs):
            raise ValueError("ambiguous origin")
        for number, paragraph in enumerate(paragraphs):
            keys = [(item["question"], number) for item in paragraph["qas"]]
            if len(keys) > 1:
                first.extend(keys[:-1])
                last.append(keys[-1])
            else:
                first.extend(keys)
        return cleaned(name, first, last)
    raise ValueError(name)


def index_for(dataset):
    return {key: pos for pos, key in enumerate(dataset.bank)}


if __name__ == "__main__":
    for source in LANGUAGE:
        print(load(source).describe())
