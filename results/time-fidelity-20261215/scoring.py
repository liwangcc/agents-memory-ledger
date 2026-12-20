"""Pure scoring and classification for the time-fidelity stations. `python scoring.py` runs the self-check."""
from math import comb
from statistics import median
import random

TOP = 5  # the body's first five facts count as shown
HIT = ('only_right', 'both_right_first')  # fidelity hit
WRONG_TIME = ('both_wrong_first', 'only_wrong')
OUTCOMES = (*HIT, *WRONG_TIME, 'pointer_only', 'neither')
SINGLE = ('shown', 'pointer', 'absent')  # a group left with one fact in the store (C8p, C9)


def outcome(shown, pointers, target, other):
    """Where a question's target and its twin ended up in one recall. *shown*: the body's facts in order,
    *pointers*: the facts only listed."""
    top = list(shown)[:TOP]
    if target in top and other in top:
        return 'both_right_first' if top.index(target) < top.index(other) else 'both_wrong_first'
    if target in top:
        return 'only_right'
    if other in top:
        return 'only_wrong'
    return 'pointer_only' if target in pointers else 'neither'


def single(shown, pointers, fact):
    return 'shown' if fact in list(shown)[:TOP] else 'pointer' if fact in pointers else 'absent'


def direction(target_score, other_score):
    """The judge's reading of one question: a tie is not right."""
    return 'right' if target_score > other_score else 'tie' if target_score == other_score else 'wrong'


def pull(qa, qb):
    """How far the date in the question moves the judge: [s(qa,a) - s(qa,b)] - [s(qb,a) - s(qb,b)]."""
    return (qa[0] - qa[1]) - (qb[0] - qb[1])


def mcnemar(only_first, only_second):
    """Exact two-sided McNemar p for the discordant pairs."""
    n, k = only_first + only_second, min(only_first, only_second)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def kept(line, marks):
    """Every date string of a fact is still in the line that shows it, character for character."""
    return all(mark in line for mark in marks)


def rate(part, whole):
    return round(100 * part / whole, 2) if whole else None


def middle(values):
    values = list(values)
    return round(median(values), 4) if values else None


def interval(groups, draws=2000, seed=20261215):
    """95% interval of a per-question rate, resampling whole groups: *groups* is [(right, asked)] per group."""
    if not groups:
        return None
    rng, rates = random.Random(seed), []
    for _ in range(draws):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        rates.append(sum(r for r, _ in pick) / sum(n for _, n in pick))
    rates.sort()
    return [round(100 * rates[int(.025 * draws)], 2), round(100 * rates[int(.975 * draws) - 1], 2)]


def read_verdict(percent):
    return 'reads' if percent >= 95 else 'partly' if percent >= 75 else 'does_not_read'


def check():
    assert outcome([3, 9, 4], [], 3, 4) == 'both_right_first' and outcome([4, 3], [], 3, 4) == 'both_wrong_first'
    assert outcome([3], [4], 3, 4) == 'only_right' and outcome([4], [3], 3, 4) == 'only_wrong'
    assert outcome([], [3, 4], 3, 4) == 'pointer_only' and outcome([7], [4], 3, 4) == 'neither'
    assert outcome([1, 2, 5, 6, 7, 3], [], 3, 4) == 'neither'  # sixth place is not shown
    assert single([8], [], 8) == 'shown' and single([], [8], 8) == 'pointer' and single([1], [2], 8) == 'absent'
    assert direction(2.5, 2.0) == 'right' and direction(2.0, 2.0) == 'tie' and direction(-1.0, 0.5) == 'wrong'
    assert pull((3.0, 1.0), (1.0, 3.0)) == 4.0 and pull((2.0, 2.0), (2.0, 2.0)) == 0.0
    assert mcnemar(0, 0) == 1.0 and abs(mcnemar(1, 9) - 0.021484375) < 1e-12 and mcnemar(5, 5) == 1.0
    assert abs(mcnemar(0, 6) - 0.03125) < 1e-12
    assert kept('- #3 [0.6] 2023-05-02 note', ['2023-05-02']) and not kept('#3=2023-05…', ['2023-05-02'])
    assert rate(3, 4) == 75.0 and rate(0, 0) is None and middle([1, 5, 3]) == 3
    assert read_verdict(95) == 'reads' and read_verdict(94.99) == 'partly' and read_verdict(74.9) == 'does_not_read'
    low, high = interval([(2, 2)] * 30 + [(0, 2)] * 10)
    assert 55 < low < 75 < high < 92, (low, high)
    assert interval([(1, 2)] * 8) == [50.0, 50.0]


if __name__ == '__main__':
    check()
    print('ok')
