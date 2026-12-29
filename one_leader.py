"""Lemma 8 of the article: for three opinions and every h from 4 to 45 the six polynomials in conditions (10) and (11)
have only nonnegative coefficients as polynomials in the gaps u = p1 - p2, v = p2 - p3, w = p3.

Exact integer arithmetic with python-flint.    python3 one_leader.py [first last]    default 3 45, a few seconds
h = 3 is the control: there the first polynomial of (11) must have negative coefficients.
"""
import sys
from math import factorial
from flint import Ordering, fmpz_mpoly_ctx

ring = fmpz_mpoly_ctx.get(("u", "v", "w"), Ordering.lex)
u, v, w = ring.gens()
shares = [u + v + w, v + w, w]
s = shares[0] + shares[1] + shares[2]


def winner(h):
    """6 f_{h,i} for i = 1, 2, 3, by enumeration of all vectors of votes (the factor 6 clears the ties)."""
    power = []
    for p in shares:
        row = [ring.constant(1)]
        for _ in range(h):
            row.append(row[-1] * p)
        power.append(row)
    f = [ring.constant(0)] * 3
    for a in range(h + 1):
        inner = [ring.constant(0)] * 3
        for b in range(h - a + 1):
            c = h - a - b
            top = max(a, b, c)
            wins = [a == top, b == top, c == top]
            coefficient = factorial(h) // (factorial(a) * factorial(b) * factorial(c)) * 6 // sum(wins)
            term = coefficient * power[1][b] * power[2][c]
            for i in range(3):
                if wins[i]:
                    inner[i] += term
        for i in range(3):
            f[i] += power[0][a] * inner[i]
    if f[0] + f[1] + f[2] != 6 * s ** h:
        raise ArithmeticError("winner law does not sum to one")
    return f


def six(h, F, G):
    dw = lambda q: q.derivative(2)
    move = lambda q: 2 * q.derivative(1) - q.derivative(0) - q.derivative(2)
    alpha, beta = F[0] - F[1], F[1] - F[2]
    alpha1, beta1 = G[0] - G[1], G[1] - G[2]
    return [alpha * dw(beta) - beta * dw(alpha), 3 * h * F[0] - s * dw(F[0]),
            alpha * move(beta) - beta * move(alpha), -move(F[0]),
            beta * alpha1 - alpha * beta1, G[0] - s * F[0]]


if __name__ == "__main__":
    first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (3, 45)
    F = winner(first)
    for h in range(first, last + 1):
        G = winner(h + 1)
        lowest, number = [], []
        for q in six(h, F, G):
            c = [int(x) for x in q.coeffs()]
            if not c:
                raise ArithmeticError("a polynomial vanishes")
            lowest.append(min(c))
            number.append(len(c))
        good = [x > 0 for x in lowest]
        if h == 3 and good != [True, True, True, True, False, True] or h > 3 and not all(good):
            raise ArithmeticError("unexpected signs at h = %d: %s" % (h, good))
        print("h", h, "terms", number, "all coefficients positive" if all(good) else "fifth polynomial has negative coefficients (control)", flush=True)
        F = G
