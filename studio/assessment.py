"""Local grouped replay. Hide the evaluated question everywhere before building either view."""
from collections import defaultdict
import hashlib

import numpy as np

from adaptive.reader import evidence, rerank
from retention.reader import pin
from selective.reader import Memory, rank

READERS = ("initial", "equal", "affine", "retention", "pin_affine")


def folds_for(groups):
    initial = {group[0] for group in groups}
    owners = defaultdict(set)
    for address, group in enumerate(groups):
        for key in group[1:]:
            owners[key].add(address)
    folds = defaultdict(list)
    skipped = 0
    for key, labels in owners.items():
        if key in initial or len(labels) != 1:
            skipped += 1
            continue
        code = int(hashlib.sha256(" ".join(key).encode("utf8")).hexdigest(), 16) % 5
        folds[code].append((key, next(iter(labels))))
    return folds, skipped


def assess(book):
    book._snapshot()
    groups = book.groups
    folds, skipped = folds_for(groups)
    output = dict(count=0, excluded=skipped, sources=len(groups), folds=len(folds), outcomes={}, missed=[])
    if len(groups) < 2 or not folds:
        return output
    encoder = book.models.get(book.language)
    book._index(encoder)
    readers = {name:book._model(name) for name in ("affine", "retention")}
    tracking = {name:dict(first=0, four=0, gained=0, lost=0) for name in READERS}
    for tests in folds.values():
        withheld = {key for key, _ in tests}
        visible = [[key for key in group if key not in withheld] for group in groups]
        keys = [key for group in visible for key in group]
        if set(keys) & withheld or not all(visible):
            raise ValueError("holdout failure")
        bank = Memory(visible, np.stack([book.cached[key] for key in keys]))
        for offset in range(0, len(tests), 64):
            batch = tests[offset:offset+64]
            queries = [key for key, _ in batch]
            target = np.array([label for _, label in batch])
            context = bank.compare(queries, np.stack([book.cached[key] for key in queries]))
            candidates, observations = evidence(context)
            orders = dict(initial=rank(context.old.equal), equal=candidates[:, :4])
            for name, reader in readers.items():
                orders[name] = rerank(candidates, reader(observations))
            orders["pin_affine"] = pin(orders["equal"], orders["affine"], bank.now.sizes)
            original = orders["initial"][:, 0] == target
            for name, order in orders.items():
                hit = order[:, 0] == target
                metrics = tracking[name]
                metrics["first"] += int(hit.sum())
                metrics["four"] += int((order == target[:, None]).any(1).sum())
                metrics["gained"] += int((~original & hit).sum())
                metrics["lost"] += int((original & ~hit).sum())
            output["count"] += len(batch)
            for position in np.flatnonzero(orders["equal"][:, 0] != target):
                if len(output["missed"]) == 4:
                    break
                owner = target[position]
                query = book.descriptions[owner][groups[owner].index(queries[position])]
                output["missed"].append(dict(query=query, expected=book.entries[owner].session,
                                             proposed=book.entries[orders["equal"][position, 0]].session))
    output["outcomes"] = tracking
    return output
