"""Synthetic CPU tests in the training environment. No local weights, fixtures or GPU required."""
import math
from types import SimpleNamespace
import unittest

from fit_group import objective, torch
from plan import batches, groups
from summary import gates, gap_stats


class GroupedTests(unittest.TestCase):
    def test_each_pair_once_without_cross_query_negatives(self):
        rows = [SimpleNamespace(key=f"lib_01/question/{i}", target=int(i < 2)) for i in range(24)]
        rows += [SimpleNamespace(key=f"task-v2/family/{i}", target=i) for i in range(2)]
        rows += [SimpleNamespace(key=f"new-20261218/example/{k}", target=int(k == "fact"))
                 for k in ("fact", "other", "bridge")]
        self.assertEqual(sorted(map(len, groups(rows).values())), [1, 1, 1, 2, 24])
        for epoch in range(3):
            plan = batches(rows, epoch)
            self.assertEqual(plan, batches(rows, epoch))
            self.assertTrue(all(sum(map(len, batch)) <= 16 for batch in plan))
            pieces = [unit for batch in plan for unit in batch]
            self.assertEqual(sorted(i for p in pieces for i in p), list(range(29)))
            self.assertEqual(sorted(map(len, pieces)), [1, 1, 1, 2, 8, 16])
            for p in pieces:
                self.assertTrue(any(set(p) <= set(g) for g in groups(rows).values()))
                if len(p) > 1:
                    self.assertEqual({rows[i].target for i in p}, {0, 1})

    def test_loss_mixed_groups_only(self):
        logits = torch.zeros((6, 3), requires_grad=True)
        answers = SimpleNamespace(ids=[0, 1])
        labels = [1, 0, 1, 1, 0, 0]
        chunks = [[0, 1], [2, 3, 4], [5]]
        for weight in (0., .1):
            recipe = dict(w_group=.25, w_pair=weight, margin=1.)
            loss = objective(logits, answers, labels, chunks, recipe)
            self.assertAlmostEqual(loss.item(), math.log(3) + .125 * math.log(6) + weight, places=6)
            grad, = torch.autograd.grad(loss, logits)
            self.assertAlmostEqual(grad[5, 1].item(), 1 / 18, places=6)
            self.assertLess(grad[0, 1].item(), -1 / 9)
            singles = objective(logits, answers, labels, [[i] for i in range(6)], recipe)
            self.assertAlmostEqual(singles.item(), math.log(3), places=6)

    def test_gap_chosen_only_on_first_five_conversations(self):
        gold = {str(i): dict(conv=str(i), targets={"b"}, latest=None) for i in range(10)}
        pool = {q: ["a", "b", "c", "d", "e"] for q in gold}
        scores = {q: [3., 2. if int(q) < 5 else 1., 0., -1., -2.] for q in gold}
        result = gap_stats(gold, pool, scores)
        self.assertEqual(result["gap"], 1.)
        self.assertEqual(result["dev"]["hit5"], 5)
        self.assertEqual(result["test"]["hit5"], 0)
        self.assertEqual(result["fraction"], .25)

    def test_inclusive_gates_and_both_pools(self):
        stages = {}
        for stage in ("fixed", "wide"):
            pair = dict(hit1=dict(net=-15), hit5=dict(net=-8), mrr=[0., -.005, .01])
            stages[stage] = dict(locomo=dict(bf16=dict(vs_base=pair, gap=dict(attained=True, fraction=.59))),
                                 lme=dict(bf16=dict(top=dict(auroc=.93))))
        test = dict(hit5=143, wrong_full_answerable=21, nontarget_full=32, noise_rows=14)
        hist = dict(bf16=dict(test=test, tasks=dict(targets_in_full=12)))
        self.assertEqual(gates(stages, hist, "bf16")["passed"], [True] * 4)
        stages["wide"]["locomo"]["bf16"]["vs_base"]["mrr"][1] = -.00501
        stages["wide"]["locomo"]["bf16"]["gap"]["fraction"] = .5901
        stages["fixed"]["lme"]["bf16"]["top"]["auroc"] = .9299
        test["noise_rows"] += 1
        self.assertEqual(gates(stages, hist, "bf16")["passed"], [False] * 4)


if __name__ == "__main__":
    unittest.main()
