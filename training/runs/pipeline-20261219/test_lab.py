"""The offline building blocks on made-up ranks: pools, fusion, display rules and scoring against gold."""
import unittest

from lab import cut, diverse, fused, judge, order, paired, pool, reach, total

R = dict(dense=[["a", .9], ["b", .8], ["c", .7]], sparse=[["c", 5.0], ["d", 4.0], ["a", 1.0]])
GOLD = dict(targets={"b", "d"}, latest="d")


class Lab(unittest.TestCase):
    def test_pool_and_fusion(self):
        self.assertEqual(pool(R, 2, 2), ["a", "b", "c", "d"])
        self.assertEqual(pool(R, 3, 0), ["a", "b", "c"])
        self.assertEqual(fused(R, 2), ["a", "c"])  # a is first and third, c third and first: the tie goes by key
        self.assertEqual(fused(R, 2, weights=(1.0, 2.0)), ["c", "a"])

    def test_order_breaks_ties_by_key(self):
        self.assertEqual(order(["b", "a", "c"], dict(a=1.0, b=1.0, c=2.0)), ["c", "a", "b"])

    def test_display_rules(self):
        ids, scores = ["a", "b", "c", "d"], dict(a=5.0, b=3.5, c=2.0, d=-2.0)
        self.assertEqual(cut(ids, scores, "fill", 2), ["a", "b"])
        self.assertEqual(cut(ids, scores, "floor", 2.0), ["a", "b", "c"])
        self.assertEqual(cut(ids, scores, "first+floor", 6.0), ["a"])
        self.assertEqual(cut(ids, scores, "gap", 2.0), ["a", "b"])
        self.assertEqual(cut(ids, scores, "gap+floor", (9.0, 0.0)), ["a", "b", "c"])
        self.assertEqual(len(cut(list("abcdefg"), dict.fromkeys("abcdefg", 1.0), "gap", 1.0)), 5)

    def test_judging(self):
        got = judge("locomo", GOLD, ["a", "d", "c"])
        self.assertEqual((got["hit1"], got["hit"], got["rr"], got["full"], got["found"], got["extra"], got["latest"]),
                         (0, 1, .5, 0, 1, 2, 1))
        self.assertEqual(judge("locomo", GOLD, [])["hit"], 0)
        self.assertEqual(judge("lme", dict(targets={"S1T2"}, latest="S1T2"), ["S1T2P0", "S1T2P1"])["extra"], 1)
        self.assertEqual(reach("locomo", GOLD, ["b"]), dict(hit=1, full=0, inside=1))
        rows = [judge("locomo", GOLD, ["b", "d"]), judge("locomo", GOLD, ["a"])]
        self.assertEqual((total(rows)["hit"], total(rows)["full"], total(rows)["mrr"]), (1, 1, .5))
        self.assertEqual(paired(dict(q=rows[0]), dict(q=rows[1])), dict(gained=1, lost=0, p=1.0))

    def test_choosing_for_difference(self):
        alike = lambda a, b: 1.0 if {a, b} == {"a", "b"} else 0.0  # noqa: E731
        scores = dict(a=5.0, b=4.9, c=4.0)
        self.assertEqual(diverse(["a", "b", "c"], scores, alike, 0.0), ["a", "b", "c"])
        self.assertEqual(diverse(["a", "b", "c"], scores, alike, 2.0), ["a", "c", "b"])




class Expand(unittest.TestCase):
    def test_second_keyword_round(self):
        from expand import Store
        store = Store(dict(facts=dict(a="Anna paints sunsets", b="sunsets over the lake", c="the lake house",
                                      d="Anna sold a car")))
        self.assertEqual(store.keywords("a", {"anna"}, 3), ["sunsets"])  # paints is in no other body, anna was asked
        self.assertEqual(store.keys("what does Anna do", ["a"], {"a", "d"}, 3, 5), ["b"])


if __name__ == "__main__":
    unittest.main()
