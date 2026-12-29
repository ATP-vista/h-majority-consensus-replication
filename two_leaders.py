"""Lemma 14 of the article, V_h <= V_{h+1}: for the configuration (a, a, b), a = (1 - b)/2, 0 <= b <= 1/3, and odd h from 5 to 45,
a nonincreasing function S with M_h <= S <= M_{h+1} exists. M_h = g^2 a / (lambda^2 f_1); lambda is the same for h and h+1.

Signs are proved by nonnegative Bernstein coefficients in exact rationals.    python3 two_leaders.py [first last]    a few seconds
"""
import sys
from math import comb
from flint import fmpq, fmpq_poly

b = fmpq_poly([0, 1])
a = fmpq_poly([fmpq(1, 2), fmpq(-1, 2)])
ONE = fmpq_poly([1])
ZERO = fmpq_poly([0])


def polynomials(h):
    """f_1, g (derivative of f_1 - f_2 with respect to p_1 - p_2 at p_1 = p_2) and f_3 as polynomials in b."""
    pa, pb = [ONE], [ONE]
    for _ in range(h):
        pa.append(pa[-1] * a)
        pb.append(pb[-1] * b)
    f1, g, f3 = ZERO, ZERO, ZERO
    for k in range(h + 1):
        c1, cg, c3 = fmpq(0), fmpq(0), fmpq(0)
        for i in range(h - k + 1):
            j = h - k - i
            top = max(i, j, k)
            weight = fmpq(comb(h, k) * comb(h - k, i), (i == top) + (j == top) + (k == top))
            if i == top:
                c1 += weight
                cg += weight * (i - j)
            if k == top:
                c3 += weight
        f1 += c1 * pa[h - k] * pb[k]
        f3 += c3 * pa[h - k] * pb[k]
        if k < h:
            g += cg * pa[h - k - 1] * pb[k]
    if 2 * f1 + f3 != ONE:
        raise ArithmeticError("winner law does not sum to one")
    return f1, g, f3


def bernstein(p, lo, hi):
    q = p(fmpq_poly([lo, hi - lo]))
    n = max(q.degree(), 0)
    c = [q[i] for i in range(n + 1)]
    return [sum((c[i] * fmpq(comb(j, i), comb(n, i)) for i in range(j + 1)), fmpq(0)) for j in range(n + 1)]


def nonnegative(p, lo, hi, depth=0):
    """True if p >= 0 on [lo, hi] is proved, False if a negative value is found."""
    if depth == 0 and lo == 0:
        while p != ZERO and p[0] == 0:
            p = p // b
    c = bernstein(p, lo, hi)
    if all(x >= 0 for x in c):
        return True
    if c[0] < 0 or c[-1] < 0:
        return False
    if depth > 14:
        raise ArithmeticError("undecided")
    mid = (lo + hi) / 2
    return nonnegative(p, lo, mid, depth + 1) and nonnegative(p, mid, hi, depth + 1)


def decreasing(f1, g):
    """Nonnegative if and only if g^2 a / f_1 is nonincreasing (g, f_1 > 0)."""
    return -(2 * g.derivative() * a * f1 + g * (a.derivative() * f1 - a * f1.derivative()))


if __name__ == "__main__":
    first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (5, 45)
    zero, x1, x2, end = fmpq(0), fmpq(1, 12), fmpq(1, 5), fmpq(1, 3)
    for h in range(first, last + 1, 2):
        f1, g, f3 = polynomials(h)
        F1, G, F3 = polynomials(h + 1)
        need = [nonnegative(p, zero, end) for p in (f1, g, F1, G, f3.derivative(), f3 - F3, G * G * f1 - g * g * F1)]
        monotone = nonnegative(decreasing(f1, g), zero, end)
        if not monotone:
            level = g(x1) ** 2 * a(x1) / f1(x1)
            need += [nonnegative(decreasing(f1, g), zero, x1), nonnegative(decreasing(f1, g), x2, end),
                     nonnegative(level * f1 - g * g * a, x1, x2), nonnegative(G * G * a - level * F1, x1, x2)]
        if not all(need):
            raise ArithmeticError("a condition fails at h = %d" % h)
        controls = [nonnegative(g * g * F1 - G * G * f1, zero, end), nonnegative(decreasing(F1, G), zero, end)]
        if any(controls):
            raise ArithmeticError("a control passes at h = %d" % h)
        print("h", h, "S = M_h" if monotone else "S = M_h(1/12) on [1/12, 1/5], M_h elsewhere",
              "| controls fail as they must: roles of h and h+1 exchanged; M_{h+1} nonincreasing", flush=True)
