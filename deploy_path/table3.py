"""Recompute phi and M (maximal-area state) for the rows of Table 3."""
import sys
import numpy as np
from test_linkage import run, pc, colour3, sq3

I = [[1, 0], [0, 1]]
D2 = [[1, 1], [1, -1]]              # checkerboard doubling (square lattices)


def orient(T, c, n):
    """orientation class of the n-gon with centroid c (angle of first edge mod 360/n)"""
    i = int(np.argmin(np.hypot(*(T.cen - (c + T.origin)).T)))
    P = T.polys[i]
    e = P[1] - P[0]
    per = 360 / n
    return round(round(np.degrees(np.arctan2(e[1], e[0])) % per, 3) % per, 3)


def ref_orient(T, n):
    i = min((k for k in range(len(T.n)) if T.n[k] == n),
            key=lambda k: np.hypot(*(T.cen[k] - T.origin)))
    return orient(T, T.cen[i] - T.origin, n)


none = lambda T, n, c: False
ROWS = {
 "1a": ("Row 1  (4,4,4,4) A",        (4, 4, 4, 4), D2, none),
 "1c": ("Row 1  (4,4,4,4) A, 2x2",   (4, 4, 4, 4), [[2, 0], [0, 2]], none),
 "1b": ("Row 1  (3,3,4,3,4) D->A",   (3, 3, 4, 3, 4), I, lambda T, n, c: n == 3),
 "2":  ("Row 2  (3^6) A",            (3,) * 6, I, none),
 "2b": ("Row 2  (3^6) A, 2x2",       (3,) * 6, [[2, 0], [0, 2]], none),
 "3":  ("Row 3  (3,6,3,6) A",        (3, 6, 3, 6), I, none),
 "7":  ("Row 7  (3,4,6b,4) C",       (3, 4, 6, 4), I, lambda T, n, c: n == 6),
 "8":  ("Row 8  (6b,6,6) C",         (6, 6, 6), sq3, lambda T, n, c: colour3(T, pc(T, c, 6)) == 2),
 "9":  ("Row 9  (4b,8,8) C",         (4, 8, 8), D2, lambda T, n, c: n == 4),
 "10": ("Row 10 (4,8b,8) C",         (4, 8, 8), D2, lambda T, n, c: n == 8 and sum(pc(T, c, 8)) % 2 == 1),
 "11": ("Row 11 (3,3,4b,3,4) C",     (3, 3, 4, 3, 4), I, lambda T, n, c: n == 4 and orient(T, c, 4) == ref_orient(T, 4)),
 "12": ("Row 12 (3,3,3,3,6b) C",     (3, 3, 3, 3, 6), I, lambda T, n, c: n == 6),
 "13": ("Row 13 (4b,6,12) C",        (4, 6, 12), I, lambda T, n, c: n == 4),
 "14": ("Row 14 (4,6b,12) C",        (4, 6, 12), I, lambda T, n, c: n == 6),
 "15": ("Row 15 (4,6,12b) C",        (4, 6, 12), I, lambda T, n, c: n == 12),
 "16": ("Row 16 (3,3,3,4b,4) C",     (3, 3, 3, 4, 4), [[2, 0], [0, 1]], lambda T, n, c: n == 4 and pc(T, c, 4)[0] % 2 == 1),
 "16b": ("Row 16 (3,3,3,4b,4) C, staggered", (3, 3, 3, 4, 4), [[2, 1], [0, 1]], lambda T, n, c: n == 4 and (pc(T, c, 4)[0] - pc(T, c, 4)[1]) % 2 == 1),
}
SEEDS = int(__import__("os").environ.get("SEEDS", "0"))
if __name__ == "__main__":
    for k in (sys.argv[1:] or ROWS):
        try:
            run(*ROWS[k], seeds=(None,) + tuple(range(SEEDS)))
        except Exception as e:
            print(k, "ERROR", repr(e), flush=True)
