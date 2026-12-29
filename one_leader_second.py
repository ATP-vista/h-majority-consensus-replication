"""Second, independent program for one_leader.py. The polynomials are built from the identity for one more vote,

    f_{h+1,i} = s f_{h,i} + sum over tied samples of h votes with i in M of (probability) (1/|M|) sum_{l in M} (p_i - p_l),

without any enumeration of winners, and in another data structure (univariate polynomials into which the powers of u and v
are packed, with w = 1).

    python3 one_leader_second.py    a few seconds; compares the values with one_leader.py at random points
"""
import random
from math import factorial
from flint import fmpz_poly

SHIFT = 256


def monomial(i, j):
    return fmpz_poly([0] * (i + SHIFT * j) + [1])


p = [monomial(1, 0) + monomial(0, 1) + 1, monomial(0, 1) + 1, fmpz_poly([1])]
total = monomial(1, 0) + 2 * monomial(0, 1) + 3


def terms(q, degree):
    """(exponents of u, v, w, coefficient) of a homogeneous polynomial of the given degree."""
    for e in range(q.degree() + 1):
        c = int(q[e])
        if c:
            i, j = e % SHIFT, e // SHIFT
            if i + j > degree:
                raise ArithmeticError("packing overflow")
            yield i, j, degree - i - j, c


def derivative(q, degree, k):
    out = [0] * (max(q.degree(), 0) + 1)
    for i, j, l, c in terms(q, degree):
        e = (i, j, l)[k]
        if e:
            out[i - (k == 0) + SHIFT * (j - (k == 1))] += c * e
    return fmpz_poly(out)


def next_winner(f, h):
    """6 f_{h+1} from 6 f_h."""
    out = [total * q for q in f]
    for m in range(1, h // 2 + 1):
        c = h - 2 * m
        if c > m:
            continue
        if c == m:
            weight = factorial(h) // factorial(m) ** 3 * (p[0] * p[1] * p[2]) ** m
            for i in range(3):
                out[i] += 2 * weight * (3 * p[i] - total)
        else:
            for x, y, z in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                weight = factorial(h) // (factorial(m) ** 2 * factorial(c)) * (p[x] * p[y]) ** m * p[z] ** c
                out[x] += 3 * weight * (p[x] - p[y])
                out[y] += 3 * weight * (p[y] - p[x])
    return out


def six(h, F, G):
    al, be, al1, be1 = F[0] - F[1], F[1] - F[2], G[0] - G[1], G[1] - G[2]
    dw = lambda q: derivative(q, h, 2)
    move = lambda q: 2 * derivative(q, h, 1) - derivative(q, h, 0) - derivative(q, h, 2)
    return [(al * dw(be) - be * dw(al), 2 * h - 1), (3 * h * F[0] - total * dw(F[0]), h),
            (al * move(be) - be * move(al), 2 * h - 1), (-1 * move(F[0]), h - 1),
            (be * al1 - al * be1, 2 * h + 1), (G[0] - total * F[0], h + 1)]


if __name__ == "__main__":
    import one_leader
    rnd = random.Random(1)
    F = [6 * q for q in p]
    for h in range(1, 46):
        G = next_winner(F, h)
        if h >= 3:
            T = six(h, F, G)
            lowest = [min(c for *_, c in terms(q, d)) for q, d in T]
            good = [x > 0 for x in lowest]
            if h == 3 and good != [True, True, True, True, False, True] or h > 3 and not all(good):
                raise ArithmeticError("unexpected signs at h = %d" % h)
            text = ""
            if h in (3, 4, 17, 45):
                other = one_leader.six(h, one_leader.winner(h), one_leader.winner(h + 1))
                for _ in range(4):
                    x = [rnd.randint(1, 99) for _ in range(3)]
                    for (q, d), r in zip(T, other):
                        if sum(c * x[0] ** i * x[1] ** j * x[2] ** l for i, j, l, c in terms(q, d)) != int(r(*x)):
                            raise ArithmeticError("the two programs disagree")
                text = "same values as one_leader.py at 4 random points"
            print("h", h, "positive" if h > 3 else "control: fifth polynomial negative somewhere", text, flush=True)
        F = G
