"""NSGA-II with bounded blend crossover and Gaussian mutation."""
import numpy as np
from .models import LO, HI


def mrr(x):
    return x[:, 0]*x[:, 1]*x[:, 2]  # cm3/min


def ranks(cost):
    dominates = ((cost[:, None, :] <= cost).all(2) &
                 (cost[:, None, :] < cost).any(2))
    counts = dominates.sum(0)
    rank = np.zeros(len(cost), int)
    distance = np.zeros(len(cost))
    level = 0
    while (counts == 0).any():
        front = np.flatnonzero(counts == 0)
        rank[front] = level
        for c in cost.T:
            order = front[c[front].argsort()]
            span = np.ptp(c[order])
            if span > 0:
                distance[order[[0, -1]]] = np.inf
                distance[order[1:-1]] += (c[order[2:]]-c[order[:-2]])/span
        counts[front] = -1
        counts -= dominates[front].sum(0)
        level += 1
    return rank, distance


def optimize(predict, seed=7, size=96, generations=70):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(LO, HI, (size, 4))

    def evaluate(x):
        return ranks(np.column_stack([predict(x), -mrr(x)]))

    for _ in range(generations):
        rank, crowd = evaluate(pop)
        a, b = rng.integers(size, size=(2, 2*size))
        win = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] >= crowd[b]))
        p, q = np.split(pop[np.where(win, a, b)], 2)
        mix = rng.uniform(-.2, 1.2, p.shape)
        noise = rng.normal(size=p.shape)*.07*(HI-LO)*(rng.random(p.shape) < .25)
        children = np.clip(p+mix*(q-p)+noise, LO, HI)
        pool = np.unique(np.vstack([pop, children]), axis=0)
        rank, crowd = evaluate(pool)
        pop = pool[np.lexsort((-crowd, rank))[:size]]
    front = pop[evaluate(pop)[0] == 0]
    return front[mrr(front).argsort()]
