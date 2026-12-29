"""Second, independent program for two_leaders.py. The polynomials are built from the identity for one more vote, and the signs
are proved by rigorous isolation of all complex roots (python-flint) instead of Bernstein coefficients.

    python3 two_leaders_second.py    a few seconds; compares the polynomials with those of two_leaders.py
"""
from math import factorial
from flint import fmpq, fmpq_poly, fmpz_poly

b = fmpq_poly([0, 1])
a = fmpq_poly([fmpq(1, 2), fmpq(-1, 2)])
ONE, ZERO = fmpq_poly([1]), fmpq_poly([0])


def step(h, f1, g, f3):
    """From h to h + 1 samples at (a, a, b)."""
    F1, G, F3 = f1, g, f3
    for m in range(1, h // 2 + 1):
        c = h - 2 * m
        if c > m:
            continue
        if c == m:
            weight = factorial(h) // factorial(m) ** 3 * a ** (2 * m) * b ** m
            F1 += weight * (a - b) / 3
            F3 += weight * 2 * (b - a) / 3
            G += weight                                  # derivative of (1/3)(3 p1 - 1) - (1/3)(3 p2 - 1)
        else:
            count = factorial(h) // (factorial(m) ** 2 * factorial(c))
            G += count * a ** (2 * m) * b ** c           # tie of 1 and 2: (p1 - p2)/2 - (p2 - p1)/2
            # ties {1,3} and {2,3}; the weight of {1,3} is p1^m p3^m p2^c, that of {2,3} is p2^m p3^m p1^c
            weight = count * a ** (m + c) * b ** m
            F1 += weight * (a - b) / 2
            F3 += weight * (b - a)
            # half the difference of w13 (p1 - p3) and w23 (p2 - p3), differentiated along p1 = a + e/2, p2 = a - e/2
            G += count * b ** m * ((m - c) * a ** (m + c - 1) * (a - b) + a ** (m + c)) / 2
    return F1, G, F3


def positive(p, lo, hi):
    """p >= 0 on [lo, hi]: no root in the open interval, and a positive value in the middle."""
    for x in (lo, hi):
        while p != ZERO and p(x) == 0:
            p = p // (b - fmpq_poly([x]))
            if x == hi:
                p = -p
    if p == ZERO:
        return False
    z = fmpz_poly([int((p[i] * p.denom()).p) for i in range(p.degree() + 1)])
    if z.degree() > 0:
        for root, _ in z.complex_roots():
            if root.imag.contains(0) and not (root.real < lo or root.real > hi):
                return False
    return p((lo + hi) / 2) > 0


def decreasing(f1, g):
    return -(2 * g.derivative() * a * f1 + g * (a.derivative() * f1 - a * f1.derivative()))


if __name__ == "__main__":
    import two_leaders
    zero, x1, x2, end = fmpq(0), fmpq(1, 12), fmpq(1, 5), fmpq(1, 3)
    now = (a, ONE, b)
    for h in range(1, 46):
        after = step(h, *now)
        if h >= 5 and h % 2:
            if now != two_leaders.polynomials(h) or after != two_leaders.polynomials(h + 1):
                raise ArithmeticError("the two programs disagree at h = %d" % h)
            (f1, g, f3), (F1, G, F3) = now, after
            need = [positive(p, zero, end) for p in (f1, g, F1, G, f3.derivative(), f3 - F3, G * G * f1 - g * g * F1)]
            monotone = positive(decreasing(f1, g), zero, end)
            if not monotone:
                level = g(x1) ** 2 * a(x1) / f1(x1)
                need += [positive(decreasing(f1, g), zero, x1), positive(decreasing(f1, g), x2, end),
                         positive(level * f1 - g * g * a, x1, x2), positive(G * G * a - level * F1, x1, x2)]
            if not all(need):
                raise ArithmeticError("a condition fails at h = %d" % h)
            print("h", h, "same polynomials; conditions hold;", "S = M_h" if monotone else "S constant on [1/12, 1/5]", flush=True)
        now = after
