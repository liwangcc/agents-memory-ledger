"""CPU-only checks for the broader development run."""
import unittest
from collections import Counter

from stories import STORIES, build
from context_write import enrich
from score_round2 import details, truncate


class FollowupTests(unittest.TestCase):
    def test_inventory_and_order(self):
        counts = Counter()
        questions = set()
        for n in range(len(STORIES)):
            records, probes = build(n)
            self.assertEqual(len(records), 52)
            self.assertEqual(len(set(records.values())), len(records))
            self.assertEqual(build(n), (records, probes))
            for row in probes:
                questions.add(row["q"])
                self.assertEqual(not row["refs"], row["kind"] == "empty")
                self.assertEqual(len(set(row["refs"])), len(row["refs"]))
                self.assertTrue(set(row["refs"]) <= records.keys())
                counts[row["kind"], len(row["refs"])] += 1
                if row["kind"] == "update":
                    before, after = row["refs"]
                    self.assertLess(records[before][:10], records[after][:10])
        self.assertEqual(len(questions), 108)
        self.assertEqual(counts, {("empty", 0): 36, ("bridge", 2): 12, ("bridge", 3): 12,
                                  ("alias", 1): 12, ("direct", 1): 12, ("coref", 2): 12, ("update", 2): 12})

    def test_write_has_no_lookahead(self):
        for n in range(len(STORIES)):
            texts, _ = build(n)
            all_tags = enrich(texts)
            prefix = {}
            for key, body in texts.items():
                prefix[key] = body
                self.assertEqual(enrich(prefix)[key], all_tags[key])

    def test_subject_boundary(self):
        src = ['2025-02-01 Kit: My new boat is "swift".', '2025-02-02 Bo: It is heavy.',
               '2025-02-03 Kit: It floats well.', '2025-02-04 Kit: It sat out all winter.',
               '2025-02-05 Kit: I repaired "reed" and "rush".', '2025-02-06 Kit: It was tricky.',
               '2025-02-07 Kit: I found "swift".', '2025-02-11 Kit: It is heavy.']
        self.assertEqual(enrich(dict(enumerate(src))), {i: ["swift"] if i == 2 else [] for i in range(len(src))})

    def test_cutoffs_do_not_see_gold(self):
        r = dict(native=[], final=["a", "b", "c", "d"], tokens=10)
        sizes = dict(a=1, b=2, c=3, d=4)
        self.assertEqual(truncate(r, sizes, "require_native")["tokens"], 0)
        self.assertEqual(truncate(r, sizes, "prefix_3")["tokens"], 6)
        self.assertEqual(truncate(dict(r, native=["a"]), sizes, "native_only")["final"], ["a"])
        self.assertEqual(truncate(r, sizes, "full")["tokens"], 10)

    def test_clue_is_not_completion(self):
        r = dict(final=["a"], first=["a"], native=["a"], second=[], lexical=[], semantic=[],
                 added=[], eligible=["a"], ms=5, tokens=5, truncated=False)
        for kind in ("bridge", "update"):
            result = details([(dict(kind=kind, refs=["a", "b"]), r, r)])
            self.assertEqual((result["hit"], result["full"], result["leaf"]), (1, 0, 0))
            if kind == "update":
                self.assertEqual(result["stale_only"], 1)


if __name__ == "__main__":
    unittest.main()
