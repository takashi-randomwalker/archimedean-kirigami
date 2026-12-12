"""Deployment path of (3,12,12) with all triangles and one third of the
dodecagons removed (the remaining dodecagons form a honeycomb; every shared
edge is cut, leaving a hinge at one of its endpoints).

Unit cell: two dodecagons A (fixed at the origin) and B; three hinges.
Unknowns: rotation tB, centre cB, lattice vectors L1 (direction fixed to
remove the global rotation) and L2.  Driver: rotation tA = theta.
All 2^3 hinge choices are examined.
"""
import itertools
import numpy as np
from scipy.optimize import fsolve

s15 = np.sin(np.pi / 12)
R12 = 1 / (2 * s15)                 # circumradius, unit edge
r12 = R12 * np.cos(np.pi / 12)      # inradius
d = 2 * r12                         # centre spacing, 2 + sqrt(3)
a1 = d * np.array([1.0, 0.0])
a2 = d * np.array([0.5, np.sqrt(3) / 2])
T1, T2 = a1 + a2, 2 * a1 - a2       # supercell (three dodecagon sites)
AREA12 = 3 * (2 + np.sqrt(3))       # area of a unit regular dodecagon
VERTS = np.array([[R12 * np.cos(np.radians(15 + 30 * k)),
                   R12 * np.sin(np.radians(15 + 30 * k))] for k in range(12)])

# B copies adjacent to A: (centre, lattice coefficients n wrt (T1, T2))
cB0 = a1
BONDS = [(a1, (0, 0)), (-a2, (-1, 0)), (-a1 + a2, (0, -1))]


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def hinges(choice):
    out = []
    for (cb, n), s in zip(BONDS, choice):
        ang = np.arctan2(cb[1], cb[0]) + s * np.pi / 12
        pA = R12 * np.array([np.cos(ang), np.sin(ang)])
        out.append((pA, pA - cb, n))
    return out


e1 = T1 / np.linalg.norm(T1)


def residual(x, tA, H):
    tB, bx, by, l1, L2x, L2y = x
    L1, L2 = l1 * e1, np.array([L2x, L2y])
    cB = np.array([bx, by])
    r = []
    for pA, pB, n in H:
        r.extend(rot(tA) @ pA - (cB + rot(tB) @ pB + n[0] * L1 + n[1] * L2))
    return r


def bodies(x, tA, span=2):
    tB, bx, by, l1, L2x, L2y = x
    L1, L2 = l1 * e1, np.array([L2x, L2y])
    cB = np.array([bx, by])
    out = []
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            sh = i * L1 + j * L2
            out.append((i, j, 'A', sh + VERTS @ rot(tA).T))
            out.append((i, j, 'B', sh + cB + VERTS @ rot(tB).T))
    return out, L1, L2


def overlap(P, Q, tol=1e-9):
    for poly in (P, Q):
        m = len(poly)
        for k in range(m):
            e = poly[(k + 1) % m] - poly[k]
            nrm = np.array([e[1], -e[0]])
            p, q = P @ nrm, Q @ nrm
            if p.max() <= q.min() + tol or q.max() <= p.min() + tol:
                return False
    return True


def any_overlap(x, tA):
    bs, _, _ = bodies(x, tA)
    base = [b for b in bs if b[0] == 0 and b[1] == 0]
    for _, _, _, P in base:
        cp = P.mean(0)
        for _, _, _, Q in bs:
            if Q is P:
                continue
            if np.linalg.norm(Q.mean(0) - cp) < 2 * R12 + 1e-6 and overlap(P, Q):
                return True
    return False


def path(choice, sign, dt=np.radians(0.25), tmax=np.radians(90)):
    H = hinges(choice)
    x = np.array([0.0, *cB0, np.linalg.norm(T1), *T2])
    assert np.allclose(residual(x, 0.0, H), 0)
    out = [(0.0, x.copy())]
    t = 0.0
    while abs(t) < tmax:
        t += sign * dt
        xn, info, ier, msg = fsolve(residual, x, args=(t, H), full_output=True)
        if ier != 1 or np.max(np.abs(residual(xn, t, H))) > 1e-9:
            return out, 'solver'
        if any_overlap(xn, t):
            return out, 'overlap'
        x = xn
        out.append((t, x.copy()))
    return out, 'tmax'


def area(x):
    _, _, _, l1, L2x, L2y = x
    L1 = l1 * e1
    return abs(L1[0] * L2y - L1[1] * L2x)


if __name__ == "__main__":
    S0 = abs(T1[0] * T2[1] - T1[1] * T2[0])
    print(f"compact cell area S0 = {S0:.4f} (= 3 x parent cell), "
          f"material = {2 * AREA12:.4f}")
    for choice in itertools.product((1, -1), repeat=3):
        for sign in (1, -1):
            out, why = path(choice, sign)
            t, x = out[-1]
            S = area(x)
            print(f"choice {choice} dir {sign:+d}: reached theta = "
                  f"{np.degrees(t):7.2f} deg ({why}); tB = {np.degrees(x[0]):7.2f}; "
                  f"M = {S / S0:.4f}, phi = {1 - 2 * AREA12 / S:.4f}")
