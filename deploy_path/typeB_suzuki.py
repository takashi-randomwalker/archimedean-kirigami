"""Type B rows (No.4-6) reproduced from Suzuki's hinge layouts (2026-12-21,
requests261212_fig/_suzuki/261221).

Input is only the set of hinged vertices read from his figures; every way of
placing the hinges at those vertices is enumerated (H1: one hinge per shared
edge, H2: each tile in at most one hinge per vertex) and deployed to maximal
area.  Results (2026-12-21):
  No.4 (4,4,4,4)  S=[[2,2],[-2,2]], 2 hinges at 6 of 8 vertices, degree 3
                  -> M = 2.5000, phi = 0.6000 (one layout; = 4444B.pdf rotated 90 deg)
  No.5 (6,6,6)    1 hinge at every vertex, degree 4 -> M = 1.3333, phi = 0.2500
  No.6 (4,8,8)    1 hinge at every vertex, degree 4 -> M = 1.3914, phi = 0.2813
The start from the compact state is degenerate for No.4 (area gradient zero
to first order): use h = 0.02; with h = 0.05 the ascent stops at M = 1.
Layouts whose links do not form one connected periodic sheet are skipped
(for (6,6,6) some fall apart and reach M ~ 15-53).
"""
import sys
import itertools
from collections import Counter
import numpy as np
from linkage import Tiling, Structure


def layouts(T, st, hinged_vertex, nh, deg=None):
    per_v = []
    for vc, v in st.vcls.items():
        if not hinged_vertex(v):
            continue
        tiles = [i for i, P in enumerate(T.polys) if np.min(np.hypot(*(P - v).T)) < 1e-6]
        pairs = [(a, b) for a, b in itertools.combinations(tiles, 2)
                 if sum(np.min(np.hypot(*(T.polys[b] - p).T)) < 1e-6 for p in T.polys[a]) == 2]
        ms = [m for m in itertools.combinations(pairs, nh) if len({t for p in m for t in p}) == 2 * nh]
        per_v.append([[(a, b, v) for a, b in m] for m in ms])
    for choice in itertools.product(*per_v):
        hl = [h for m in choice for h in m]
        ecl = [st.cls((T.cen[i] + T.cen[j]) / 2) for i, j, _ in hl]
        if len(set(ecl)) != len(ecl):
            continue
        d = Counter()
        for i, j, _ in hl:
            d[st.bidx[st.cls(T.cen[i])]] += 1
            d[st.bidx[st.cls(T.cen[j])]] += 1
        dg = tuple(d[b] for b in range(len(st.B)))
        if deg is not None and any(x != deg for x in dg):
            continue
        yield hl, dg


def connected(st, hl):
    """True if the hinged links form one connected periodic sheet: the
    quotient graph is connected and its cycle offsets span the lattice."""
    H = st.hinge_data(hl)
    nb = len(st.B)
    pos = {0: np.zeros(2, int)}
    stack, gens = [0], []
    adj = {}
    for a, _, na, b, _, nbb in H:
        adj.setdefault(a, []).append((b, nbb - na))
        adj.setdefault(b, []).append((a, na - nbb))
    while stack:
        u = stack.pop()
        for w, d in adj.get(u, []):
            if w not in pos:
                pos[w] = pos[u] + d
                stack.append(w)
            else:
                g = pos[u] + d - pos[w]
                if g.any():
                    gens.append(g)
    if len(pos) != nb or len(gens) < 2:
        return False
    G = np.array(gens)
    dets = {abs(int(round(np.linalg.det(G[[i, j]])))) for i in range(len(G)) for j in range(i + 1, len(G))}
    return np.gcd.reduce([d for d in dets if d] or [0]) == 1


def run(name, config, S, hinged_vertex, nh, deg=None, nmax=30000):
    T = Tiling(config)
    st = Structure(T, S, lambda n, c: False, "cut")
    S0, mat = st.compact_area(), st.material()
    best = None
    for hl, dg in layouts(T, st, hinged_vertex, nh, deg):
        if not connected(st, hl):
            continue
        traj, why, nul = st.deploy(hl, h=0.02, nmax=3000)
        if why == "nmax":
            traj, why, nul = st.deploy(hl, h=0.02, nmax=nmax)
        M = st.area(traj[-1]) / S0
        if why != "nmax" and (best is None or M > best[0]):
            best = (M, why, nul, dg)
    M, why, nul, dg = best
    print(f"{name}: M={M:.4f} phi={1 - mat / (M * S0):.4f} stop={why} nullity={nul} deg={dg}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["4", "5", "6"]
    if "4" in which:
        run("No.4 (4,4,4,4) B", (4, 4, 4, 4), [[2, 2], [-2, 2]],
            lambda v: not (int(round(v[0])) % 2 == 1 and int(round(v[1])) % 2 == 0), 2, deg=3)
    if "5" in which:
        run("No.5 (6,6,6) B", (6, 6, 6), [[2, 0], [0, 1]], lambda v: True, 1, deg=4)
    if "6" in which:
        run("No.6 (4,8,8) B", (4, 8, 8), [[1, 0], [0, 1]], lambda v: True, 1, deg=4)
