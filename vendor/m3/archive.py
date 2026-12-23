"""Causal sparse address index. Each query sees a strictly earlier prefix."""
from collections import Counter, defaultdict
import re
import unicodedata

import numpy as np

WIDTH, WORDS, MESSAGES = 256, 32, 4


def tokens(text):
    regular = unicodedata.normalize("NFKC", text)
    separated = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", regular)
    return re.findall(r"[^\W_]+|[^\s\w]", separated.casefold())


def counts(text, limit=WORDS):
    terms = Counter(tokens(text))
    return {word: terms[word] for word in list(terms)[:limit]}


def best(scores, size):
    amount = min(size, len(scores))
    if not amount:
        return np.empty(0, dtype=np.int32)
    if amount == len(scores):
        chosen = np.arange(amount)
    else:
        boundary = np.partition(scores, -amount)[-amount]
        higher = np.flatnonzero(scores > boundary)
        tied = np.flatnonzero(scores == boundary)
        chosen = np.concatenate((higher, tied[-(amount - len(higher)):]))
    return chosen[np.lexsort((chosen, scores[chosen]))[::-1]].astype(np.int32)


class Index:
    def __init__(self, texts, limit=WORDS):
        postings = defaultdict(list)
        self.words = []
        self.lengths = []
        for number, text in enumerate(texts):
            terms = counts(text, limit)
            self.words.append(tuple(terms))
            self.lengths.append(sum(terms.values()))
            for word, count in terms.items():
                postings[word].append((number, count))
        self.postings = {}
        for word, items in postings.items():
            ids, freq = np.asarray(items, dtype=np.int32).T
            self.postings[word] = ids.copy(), freq.copy()
        self.lengths = np.asarray(self.lengths, dtype=np.float32)
        self.prefix = np.r_[0., np.cumsum(self.lengths, dtype=np.float64)]

    def search(self, words, stop, size=WIDTH, inactive=None):
        if not (0 < stop <= len(self.words)):
            raise ValueError("no valid historical prefix")
        rank = np.zeros(stop, dtype=np.float32)
        freq = np.full(len(words), -1., dtype=np.float32)
        mean = max(self.prefix[stop] / stop, 1.e-6)
        postings = []
        for offset, word in enumerate(words):
            pair = self.postings.get(word)
            count = 0 if pair is None else int(pair[0].searchsorted(stop))
            weight = np.log((1. + stop) / (.5 + count))
            freq[offset] = weight
            if count:
                sequence = pair[0][:count]
                times = pair[1][:count].astype(np.float32)
                norm = .3 + np.float32(.9 / mean) * self.lengths[sequence]
                rank[sequence] += np.float32(weight * 2.2) * times / (times + norm)
                postings.append((offset, sequence))
        chosen = best(rank, size)
        matches = np.zeros((len(chosen), len(words)), dtype=np.uint8)
        reverse = np.full(stop, -1, dtype=np.int32)
        reverse[chosen] = np.arange(len(chosen), dtype=np.int32)
        for offset, sequence in postings:
            inside = reverse[sequence]
            matches[inside[inside >= 0], offset] = 1
        alternate = None
        if inactive is not None:
            if len(inactive) != stop:
                raise ValueError("wrong status length")
            open_ids = np.flatnonzero(~inactive)
            alternate = open_ids[best(rank[open_ids], min(5, size))]
            if len(alternate) < min(5, size):
                closed_ids = np.flatnonzero(inactive)
                extra = closed_ids[best(rank[closed_ids], min(5, size) - len(alternate))]
                alternate = np.r_[alternate, extra]
        return chosen, rank[chosen], freq, matches, alternate


def elapsed(seconds):
    return np.log1p(np.maximum(seconds, 0) / 86400.).astype(np.float32)


class PublicEvents:
    def __init__(self, born, closed, notices):
        self.born = born
        self.stop = np.where(closed >= born, closed, np.iinfo(np.int64).max)
        links = [[] for _ in born]
        for recipient, events in notices.items():
            links[recipient] = sorted(stamp for stamp, kind in events if kind == 1)
        self.amount = np.array([len(items) for items in links])
        self.start = np.cumsum(self.amount) - self.amount
        self.stamps = np.array([stamp for items in links for stamp in items] + [0], dtype=np.int64)

    def observe(self, chosen, stamps):
        born = self.born[chosen]
        limit = stamps[:, None]
        if not (born < limit).all():
            raise ValueError("same-time or future candidate")
        closed = self.stop[chosen]
        valid = closed < limit
        events = np.zeros((*chosen.shape, MESSAGES, 3), dtype=np.float32)
        events[:, :, 0, 0] = elapsed(np.where(valid, closed, born) - born)
        events[:, :, 0, 1] = valid
        first = self.start[chosen]
        low = np.zeros_like(first)
        high = self.amount[chosen].copy()
        for _ in range(int(high.max()).bit_length()):
            middle = (low + high) // 2
            before = (low < high) & (self.stamps[first + middle] < limit)
            low = np.where(before, middle + 1, low)
            high = np.where(before, high, middle)
        if not np.array_equal(low, high):
            raise ValueError("inconsistent event cursor")
        for offset in range(1, MESSAGES):
            moment = self.stamps[np.maximum(0, first + low - offset)]
            present = low >= offset
            events[:, :, offset, 0] = elapsed(np.where(present, moment, born) - born)
            events[:, :, offset, 2] = present
        return elapsed(limit - born), events
