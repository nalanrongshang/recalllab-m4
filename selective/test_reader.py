import unittest

import numpy as np

from history import IncrementalBM25
from network import predict
from observe import observe, unit
from selective.reader import Memory, first_reader, promote, rank


def example():
    random = np.random.default_rng(59)
    groups = [[tuple(random.integers(36, size=random.integers(2, 22))) for _ in range(size)]
              for size in (1, 4, 1, 7, 1, 2, 4, 6, 2, 3)]
    query = [tuple(random.integers(38, size=15)) for _ in range(39)]
    keys = unit(random.normal(size=(sum(map(len, groups)), 384)).astype("f"))
    vectors = unit(random.normal(size=(len(query), 384)).astype("f"))
    return groups, query, keys, vectors


class TestViews(unittest.TestCase):
    def test_promote(self):
        for count in range(1, 6):
            ordered = np.tile(np.arange(count), (count+2, 1))
            selected = np.arange(len(ordered))
            expected = [[item, *[other for other in range(count) if other != item]][:count] for item in selected]
            np.testing.assert_array_equal(promote(ordered, selected, True), expected)
            np.testing.assert_array_equal(promote(ordered, selected, False), ordered)

    def test_equivalence(self):
        groups, query, keys, vectors = example()
        book = Memory(groups, keys)
        result = book.compare(query, vectors)
        data, valid, control = observe(groups, query, keys, vectors)
        for tag, score in (("centered", result.new.dense), ("word", result.new.word), ("equal", result.new.equal),
                           ("initial", result.old.dense)):
            np.testing.assert_allclose(control[tag], score, atol=2.e-6)
        for tag in ("plain", "guard"):
            weights = first_reader(tag, 1823)
            expected = predict(data, valid, weights, tag)
            packed = result.plain(weights)
            np.testing.assert_allclose(expected, packed, atol=5.e-5)
            np.testing.assert_array_equal(rank(expected), rank(packed))
        baseline = IncrementalBM25(groups)
        for item in query:
            np.testing.assert_array_equal(book.bm.top(item), baseline.top(item))

    def test_prefix(self):
        groups, query, keys, vectors = example()
        memory = Memory(groups, keys)
        result = memory.compare(query, vectors)
        anchors = [[group[0]] for group in groups]
        source = Memory(anchors, keys[memory.now.starts])
        old = source.compare(query, vectors)
        np.testing.assert_array_equal(result.old.equal, old.new.equal)
        self.assertFalse(old.conflict.any())
        self.assertEqual(old.features().shape, (0, 44))
        for index, item in enumerate(query):
            single = memory.compare([item], vectors[index:index+1])
            np.testing.assert_array_equal(single.new.equal, result.new.equal[index:index+1])
            if single.conflict[0]:
                offset = result.conflict[:index].sum()
                np.testing.assert_array_equal(single.features(), result.features()[offset:offset+1])

    def test_extremes(self):
        single = Memory([[("key",)]], np.ones((1, 8), "f"))
        result = single.compare([("unseen",)], np.ones((1, 8), "f"))
        self.assertEqual(result.new.equal[0, 0], 0)
        self.assertFalse(result.conflict[0])
        self.assertEqual(single.bm.top(("unseen",))[0], -1)


if __name__ == "__main__":
    unittest.main()
