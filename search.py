"""Search for drops of P(T_h <= t) when h is increased by one. Floating point; certificates.py confirms the results that the
article quotes in exact arithmetic.

    python3 search.py k first last hmax

For every n from first to last, every initial configuration of n nodes with at most k opinions, every h < hmax and every
t <= 10, the program compares P(T_{h+1} <= t) with P(T_h <= t). It prints the number of configurations with a drop of more
than 1e-11 and the four largest drops as (configuration, drop, h, t). search.txt contains the output of

    python3 search.py 3 3 8 300;  python3 search.py 3 9 16 400;  python3 search.py 4 4 9 110;  python3 search.py 5 5 6 40

and, for the statement on h <= 2n, of  python3 search.py k n n 2n+1  for k = 3, n = 3 to 18 and k = 4, n = 4 to 9.
"""
import math
import sys
import time

import numpy as np

LOG_FACTORIAL = np.array([math.lgamma(i + 1) for i in range(2000)])


def partitions(n, k, largest=None):
    """Configurations of n nodes with k opinions, in nonincreasing order."""
    if k == 0:
        if n == 0:
            yield ()
        return
    for a in range(n if largest is None else min(n, largest), -1, -1):
        if a * k < n:
            break
        for rest in partitions(n - a, k - 1, a):
            yield (a,) + rest


def vectors(n, k):
    """All vectors of k nonnegative integers with sum n."""
    if k == 1:
        return np.array([[n]])
    parts = []
    for a in range(n + 1):
        rest = vectors(n - a, k - 1)
        parts.append(np.hstack([np.full((len(rest), 1), a), rest]))
    return np.vstack(parts)


def multinomial(v, log_coefficient, p):
    """Probabilities of the rows of v for the cell probabilities p."""
    e = log_coefficient.copy()
    possible = np.ones(len(v), bool)
    for i, q in enumerate(p):
        if q > 0:
            e = e + v[:, i] * math.log(q)
        else:
            possible &= v[:, i] == 0
    return np.where(possible, np.exp(e), 0)


def drops(n, k, hmax, tmax=10):
    states = list(partitions(n, k))
    index = {s: i for i, s in enumerate(states)}
    after = vectors(n, k)
    after_log = LOG_FACTORIAL[n] - LOG_FACTORIAL[after].sum(1)
    target = np.array([index[tuple(sorted(c, reverse=True))] for c in after.tolist()])
    best, previous = {}, None
    for h in range(1, hmax + 1):
        votes = vectors(h, k)
        votes_log = LOG_FACTORIAL[h] - LOG_FACTORIAL[votes].sum(1)
        wins = (votes == votes.max(1, keepdims=True)).astype(float)
        wins /= wins.sum(1, keepdims=True)
        step = np.zeros((len(states), len(states)))
        for i, s in enumerate(states):
            f = multinomial(votes, votes_log, [x / n for x in s]) @ wins
            step[i] = np.bincount(target, weights=multinomial(after, after_log, f / f.sum()), minlength=len(states))
        x = np.zeros(len(states))
        x[index[(n,) + (0,) * (k - 1)]] = 1
        agreed = []
        for _ in range(tmax):
            x = step @ x
            agreed.append(x.copy())
        agreed = np.array(agreed)
        if previous is not None:
            difference = previous - agreed
            for i, s in enumerate(states):
                t = int(difference[:, i].argmax())
                value = difference[t, i]
                if value > 1e-11 and value > best.get(s, (0,))[0]:
                    best[s] = (value, h - 1, t + 1)
        previous = agreed
    return sorted(best.items(), key=lambda item: -item[1][0])


if __name__ == "__main__":
    k, first, last, hmax = map(int, sys.argv[1:])
    for n in range(first, last + 1):
        start = time.time()
        found = drops(n, k, hmax)
        shown = [(s, "%.3e" % value, h, t) for s, (value, h, t) in found[:4]]
        print("n", n, "opinions", k, "h <", hmax, "configurations with a drop:", len(found), shown, "%.0f s" % (time.time() - start), flush=True)
