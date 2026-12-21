"""Synthetic CPU tests for long-20261221 batching and L2 KL objective."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, ROOT / "training/runs/group-20261220", ROOT / "training", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fit_long  # noqa: E402
import plan_long  # noqa: E402
import torch  # noqa: E402


class LongTests(unittest.TestCase):
    def test_batches_long_new_source_is_exact_batch_16(self):
        rows = [SimpleNamespace(key=f"long-20261221/s01/q1/S01:{i:02d}", target=int(i == 0)) for i in range(16)]
        rows += [SimpleNamespace(key=f"long-20261221/s01/q2/S01:{i:02d}", target=0) for i in range(16)]
        for ep in range(3):
            pl = plan_long.batches_long(rows, ep)
            self.assertEqual(len(pl), 2)
            self.assertTrue(all(len(b) == 1 and len(b[0]) == 16 for b in pl))
            self.assertEqual(sorted(i for b in pl for u in b for i in u), list(range(32)))

    def test_chunk_base_top_is_pos(self):
        self.assertTrue(plan_long.chunk_base_top_is_pos([1, 0, 0], [5.0, 2.0, -1.0]))
        self.assertFalse(plan_long.chunk_base_top_is_pos([1, 0, 0], [2.0, 5.0, -1.0]))
        # Tie between pos and neg at max -> False (order-invariant)
        self.assertFalse(plan_long.chunk_base_top_is_pos([1, 0, 0], [5.0, 5.0, -1.0]))
        # Tie between two pos at max -> True
        self.assertTrue(plan_long.chunk_base_top_is_pos([1, 1, 0], [5.0, 5.0, -1.0]))
        # All neg -> False
        self.assertFalse(plan_long.chunk_base_top_is_pos([0, 0], [5.0, 1.0]))

    def test_objective_long_kl_term(self):
        logits = torch.tensor(
            [[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 3.0, 0.0]],
            requires_grad=True,
        )
        answers = SimpleNamespace(ids=[0, 1])
        labels = [1, 0, 1, 0]
        units = [[0, 1], [2, 3]]
        # Group 0: base=[4, 0] -> top is pos (active). Group 1: base=[0, 4] -> top is neg (inactive).
        base_vals = [4.0, 0.0, 0.0, 4.0]
        r_l1 = dict(w_group=0.25, w_pair=0.0, margin=1.0, w_kl=0.0)
        r_l2 = dict(w_group=0.25, w_pair=0.0, margin=1.0, w_kl=0.25)
        l1 = fit_long.objective_long(logits, answers, labels, units, r_l1, base_vals)
        l2 = fit_long.objective_long(logits, answers, labels, units, r_l2, base_vals)
        b = torch.tensor([4.0, 0.0])
        s = torch.tensor([2.0, 0.0])
        expected_kl = torch.nn.functional.kl_div(s.log_softmax(0), b.log_softmax(0), reduction="sum", log_target=True)
        self.assertAlmostEqual((l2 - l1).item(), 0.25 * expected_kl.item(), places=6)

        # When adapter matches base exactly on active group, KL == 0
        logits_match = torch.tensor([[0.0, 4.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)
        l1m = fit_long.objective_long(logits_match, answers, [1, 0], [[0, 1]], r_l1, [4.0, 0.0])
        l2m = fit_long.objective_long(logits_match, answers, [1, 0], [[0, 1]], r_l2, [4.0, 0.0])
        self.assertAlmostEqual((l2m - l1m).item(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
