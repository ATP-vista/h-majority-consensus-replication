"""Exact values of P(T_h <= t) for h-majority with few nodes. Pure Python, integer arithmetic only.

Model: n nodes, synchronous rounds. Every node draws h nodes uniformly with replacement (itself allowed)
and adopts the most frequent opinion of the sample; ties are broken uniformly at random.
T_h is the first round after which only one opinion is left.

    python3 certificates.py            prints certificates.txt (a few seconds)
    python3 certificates.py --large    prints certificates_large.txt: 30 nodes, h = 181 (about one minute)
"""
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial


def samples(h, k):
    """All vectors of k nonnegative integers with sum h."""
    if k == 1:
        yield (h,)
        return
    for first in range(h + 1):
        for rest in samples(h - first, k - 1):
            yield (first,) + rest


@lru_cache(maxsize=None)
def winner_law(state, h):
    """Integers W_i and the common denominator: a node adopts opinion i with probability W_i / den."""
    k, n = len(state), sum(state)
    scale = factorial(k)
    power = [[c ** e for e in range(h + 1)] for c in state]
    weight = [0] * k
    for v in samples(h, k):
        term, left = scale, h
        for i, e in enumerate(v):
            term *= comb(left, e) * power[i][e]
            left -= e
        if term:
            top = max(v)
            tied = [i for i in range(k) if v[i] == top]
            for i in tied:
                weight[i] += term // len(tied)
    den = scale * n ** h
    if sum(weight) != den:
        raise ArithmeticError("winner law does not sum to one")
    return tuple(weight), den


def reduce(state):
    """Opinions are exchangeable: sort the counts and drop zeros."""
    return tuple(sorted((c for c in state if c), reverse=True))


@lru_cache(maxsize=None)
def transition(state, h):
    """Law of the next (reduced) state: integers over den ** n."""
    n = sum(state)
    weight, den = winner_law(state, h)
    law = {}
    for v in samples(n, len(state)):
        term, left = 1, n
        for w, c in zip(weight, v):
            term *= comb(left, c) * w ** c
            left -= c
        key = reduce(v)
        law[key] = law.get(key, 0) + term
    if sum(law.values()) != den ** n:
        raise ArithmeticError("transition law does not sum to one")
    return law, den ** n


@lru_cache(maxsize=None)
def success(state, h, t):
    """P(T_h <= t) from the given counts."""
    if len(state) == 1:
        return Fraction(1)
    if t == 0:
        return Fraction(0)
    law, den = transition(state, h)
    return sum(p * success(s, h, t - 1) for s, p in law.items()) / den


def mean_time(state, h):
    """E[T_h], by Gaussian elimination in exact fractions."""
    states, todo = [], [state]
    while todo:
        s = todo.pop()
        if len(s) > 1 and s not in states:
            states.append(s)
            todo += list(transition(s, h)[0])
    m = len(states)
    rows = []
    for s in states:
        law, den = transition(s, h)
        rows.append([Fraction(int(s == r)) - Fraction(law.get(r, 0), den) for r in states] + [Fraction(1)])
    for c in range(m):
        pivot = next(r for r in range(c, m) if rows[r][c] != 0)
        rows[c], rows[pivot] = rows[pivot], rows[c]
        rows[c] = [x / rows[c][c] for x in rows[c]]
        for r in range(m):
            if r != c and rows[r][c] != 0:
                f = rows[r][c]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[c])]
    return rows[states.index(state)][m]


def given_survivors(state, leaders, h, t, d):
    """P(T_h <= t | exactly d nodes hold an opinion outside the first `leaders` ones after round one)."""
    weight, den = winner_law(state, h)
    n = sum(state)
    total, good = 0, Fraction(0)
    for v in samples(n, len(state)):
        if sum(v[leaders:]) == d:
            term, left = 1, n
            for w, c in zip(weight, v):
                term *= comb(left, c) * w ** c
                left -= c
            total += term
            good += term * success(reduce(v), h, t - 1)
    return good / total


def digits(x, places):
    """Decimal expansion of a fraction, cut off (not rounded) after the given number of places."""
    sign = "-" if x < 0 else " "
    x = abs(x)
    whole = x.numerator * 10 ** places // x.denominator
    text = str(whole).rjust(places + 1, "0")
    return sign + text[:-places] + "." + text[-places:]


def scientific(x):
    from decimal import Decimal, getcontext
    getcontext().prec = 40
    return "%.4e" % (Decimal(x.numerator) / Decimal(x.denominator))


def one_round_other_rule(state, h):
    """Section 3, other conventions: after a tie a random member of the whole sample decides. P(agreement after one round)."""
    n, k = sum(state), len(state)
    f = [Fraction(0)] * k
    for v in samples(h, k):
        p = Fraction(factorial(h))
        for e, c in zip(v, state):
            p *= Fraction(c, n) ** e / factorial(e)
        top = max(v)
        if v.count(top) == 1:
            f[v.index(top)] += p
        else:
            for i in range(k):
                f[i] += p * Fraction(v[i], h)
    if sum(f) != 1:
        raise ArithmeticError("winner law does not sum to one")
    return sum(x ** n for x in f)


def large():
    a, b = success((11, 11, 8), 181, 3), success((11, 11, 8), 182, 3)
    if not b < a:
        raise ArithmeticError("no violation")
    print("(11, 11, 8) h 181 -> 182 t 3", digits(a, 12), digits(b, 12), "difference", scientific(b - a))


if __name__ == "__main__":
    import sys
    if "--large" in sys.argv:
        large()
        sys.exit()
    print("Violations: P(T_{h+1} <= t) < P(T_h <= t). Decimals are cut off, signs are exact.")
    for state, h, t in [((2, 2, 1, 1), 29, 4), ((3, 3, 1), 33, 2), ((3, 3, 1, 1), 23, 4), ((3, 3, 2), 258, 2)]:
        a, b = success(state, h, t), success(state, h + 1, t)
        if not b < a:
            raise ArithmeticError("no violation")
        print(state, "h", h, "->", h + 1, "t", t, digits(a, 12), digits(b, 12), "difference", scientific(b - a),
              "| given 0 or 1 survivors, h samples:", digits(given_survivors(state, 2, h, t, 0), 4), digits(given_survivors(state, 2, h, t, 1), 4), flush=True)
    print("The two largest drops found by search.py, for four and for three opinions")
    for state, h, t in [((2, 2, 1, 1), 43, 3), ((3, 3, 2), 75, 3)]:
        a, b = success(state, h, t), success(state, h + 1, t)
        if not b < a:
            raise ArithmeticError("no violation")
        print(state, "h", h, "->", h + 1, "t", t, digits(a, 12), digits(b, 12), "difference", scientific(b - a), flush=True)
    print("Expected time")
    for state, h in [((2, 2, 1, 1), 53), ((3, 3, 1, 1), 43)]:
        a, b = mean_time(state, h), mean_time(state, h + 1)
        if not b > a:
            raise ArithmeticError("no violation")
        print(state, "h", h, "->", h + 1, digits(a, 9), digits(b, 9), "difference", scientific(b - a), flush=True)
    print("Controls that must show no violation")
    for state, h, t in [((3, 3, 2), 3, 2), ((3, 3, 1, 1), 24, 4), ((4, 4), 29, 4), ((4, 4), 30, 4), ((5, 3), 4, 3)]:
        a, b = success(state, h, t), success(state, h + 1, t)
        if b < a:
            raise ArithmeticError("control fails")
        print(state, "h", h, "->", h + 1, "t", t, digits(a, 12), digits(b, 12), "equal" if a == b else "larger")
    print("Other convention for ties, (2,2,1), one round, h = 4 and 5:", digits(one_round_other_rule((2, 2, 1), 4), 6), digits(one_round_other_rule((2, 2, 1), 5), 6))
    print("The limit 1 - (35/128)(127/128) for (3,3,2), two rounds:", digits(1 - Fraction(35 * 127, 128 * 128), 12))
