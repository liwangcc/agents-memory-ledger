"""Policy invariants on invented IDs. No external data required."""
import unittest
from challenge import supplement
from evaluate_20261218 import evidence


class ChallengeTest(unittest.TestCase):
    def choose(self, **kwargs):
        args = dict(shown=[], pointers=[], first=[], lexical=[], allowed=set(range(1, 10)), ask=True,
                    floor=.02, weak_limit=3)
        return supplement(**{**args, **kwargs})

    def test_preserve_native_and_second_hop(self):
        self.assertEqual(self.choose(shown=[4, 2, 8, 6, 1], pointers=[3, 5], lexical=[(7, 20)])[0],
                         [4, 2, 8, 6, 1])

    def test_ineligible_fact_is_never_added(self):
        self.assertEqual(self.choose(pointers=[1], first=[1, 2], lexical=[(1, 50)], allowed={2})[0], [])

    def test_no_expansion_when_query_disallowed(self):
        self.assertEqual(self.choose(shown=[4], pointers=[2], first=[3], lexical=[(1, 10)], ask=False)[0], [4])

    def test_abstain_on_weak_match(self):
        self.assertEqual(self.choose(first=[2], lexical=[(2, -20)])[0], [])

    def test_pointer_order_and_deduplication(self):
        self.assertEqual(self.choose(shown=[3], pointers=[3, 4, 4, 2], first=[3, 4, 2, 1]),
                         ([3, 4, 2], ["native", "pointer", "pointer"]))

    def test_weak_limit_and_strong_fifth(self):
        self.assertEqual(self.choose(shown=[3], first=[1, 2, 4, 5, 6])[0], [3, 1, 2])
        self.assertEqual(self.choose(shown=[3, 1, 2, 4], lexical=[(5, 10)])[0], [3, 1, 2, 4, 5])

    def test_weak_but_agreed_tail(self):
        self.assertEqual(self.choose(shown=[3, 1, 2], first=[6, 7], lexical=[(7, -20)])[0], [3, 1, 2, 7])

    def test_distinct_turns_empty_and_unaligned(self):
        sample = [dict(key="q", targets=["a", "b"], latest="b"), dict(key="e", targets=[])]
        s = evidence(sample, {"q": ["aP1", "aP2", "bP0"], "e": ["x"]}, "lme")
        self.assertEqual([s[k] for k in ("n", "hit", "found", "extra", "noise_rows", "latest_hit")],
                         [2, 1, 2, 2, 1, 1])
        s = evidence(sample, {"q": ["a", "b"], "e": ["x"]}, "locomo")
        self.assertEqual([s[k] for k in ("n", "unlabelled", "unlabelled_with_text", "extra")], [1, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()
