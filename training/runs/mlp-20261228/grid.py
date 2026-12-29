"""The limits this run may pick from, and where main's stand. The same for every weight."""
import random
START = dict(less=0.0, lam=0, act=0.0, after=.40, piece=.40, two=.50, beside=.90, cut=.10, sure=3.0, low=-4.0, far=(8.0, 5.0))  # main, 8a05142
GRID = dict(less=[-.5, -.25, 0., .25, .5, .75, 1., 1.5, 2., 3.], act=[-.5, 0., .5, 1., 1.5], after=[.3, .35, .4, .45, .5, .6], piece=[.3, .35, .4, .45, .5, .6], two=[.4, .5, .6, .7], beside=[.8, .85, .9, .95],
            cut=[.05, .07, .085, .1, .12, .15, .2], sure=[2., 2.5, 3., 4.], low=[-6., -5., -4., -3., -2., -1.], far=[(6., 4.), (7., 4.5), (8., 5.), (10., 6.)])
def drawn(n, seed): rng = random.Random(seed); return [{**START, **{k: rng.choice(v) for k, v in GRID.items()}} for _ in range(n)]
LOOSEST = {**START, "less": -.5, "act": -.5, "after": .3, "piece": .3, "two": .4, "beside": .8, "cut": .05, "sure": 2., "low": -6., "far": (10., 6.)}
