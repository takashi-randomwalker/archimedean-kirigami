"""Row 12: (3,3,3,3,6) with hexagons removed.  Enumerate hinge assignments
on the triangle-triangle edges (cut / hinge at one endpoint), periodic with
the primitive lattice, satisfying the matching condition (H2) at every vertex.
"""
import sys, itertools, math
import numpy as np
sys.path.insert(0, "../verify_3cycle")
from three_cycles import build, key, centroid

patch = build((3, 3, 3, 3, 6), 9.0)
polys = list(patch.polys.values())
hexc = [np.array(centroid(p)) for p in polys if len(p) == 6]
hexc.sort(key=lambda c: np.hypot(*c))
c0 = hexc[0]
diffs = sorted((c - c0 for c in hexc[1:]), key=lambda v: np.hypot(*v))
L1 = diffs[0]
L2 = next(v for v in diffs if abs(L1[0] * v[1] - L1[1] * v[0]) > 1e-6
          and abs(np.dot(L1, v) / np.hypot(*L1) / np.hypot(*v) - 0.5) < 1e-6)
Lm = np.array([L1, L2]).T
Li = np.linalg.inv(Lm)
print("|L| =", np.hypot(*L1), np.hypot(*L2), " (sqrt7 =", math.sqrt(7), ")")


def cls(p):
    f = Li @ (np.asarray(p) - c0)
    g = f - np.floor(f + 1e-6)
    return (round(g[0] * 1e5) % 100000, round(g[1] * 1e5) % 100000)


def cell(p):
    f = Li @ (np.asarray(p) - c0)
    return tuple(int(x) for x in np.floor(f + 1e-6))


near = lambda p: np.hypot(*(np.asarray(p) - c0)) < 5.0
tris = [p for p in polys if len(p) == 3]
# classes
tri_cls = {}
for p in tris:
    tri_cls.setdefault(cls(centroid(p)), p)
vert_cls = {}
for p in tris:
    for v in p:
        vert_cls.setdefault(cls(v), v)
# triangle-triangle edges
edges = {}
for i, P in enumerate(tris):
    for j, Q in enumerate(tris):
        if j <= i:
            continue
        s = {key(v) for v in P} & {key(v) for v in Q}
        if len(s) == 2:
            a, b = [patch.coord[k] for k in s]
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            edges.setdefault(cls(mid), (P, Q, a, b))
print("classes: triangles", len(tri_cls), "vertices", len(vert_cls),
      "tri-tri edges", len(edges))
TC = sorted(tri_cls)
VC = sorted(vert_cls)
EC = sorted(edges)
tidx = {c: i for i, c in enumerate(TC)}
vidx = {c: i for i, c in enumerate(VC)}

# hinge options per edge class: (vertex class, triA class, triB class, data)
opts = []
for e in EC:
    P, Q, a, b = edges[e]
    opts.append([None,
                 (vidx[cls(a)], tidx[cls(centroid(P))], tidx[cls(centroid(Q))], (P, Q, a)),
                 (vidx[cls(b)], tidx[cls(centroid(P))], tidx[cls(centroid(Q))], (P, Q, b))])

# at a vertex class, a triangle class may appear more than once (distinct
# translates); identify tiles at the vertex by actual tile, so check per
# actual vertex instance:  for each vertex class rep, which triangles share it.
def tile_id(P):
    return frozenset(key(v) for v in P)

valid = []
for choice in itertools.product(range(3), repeat=len(EC)):
    used = {}   # (vertex class) -> list of (tileP, tileQ) translated to the rep
    ok = True
    for e, c in zip(EC, choice):
        if c == 0:
            continue
        vcl, _, _, (P, Q, v) = opts[EC.index(e)][c]
        rep = vert_cls[VC[vcl]]
        sh = np.asarray(rep) - np.asarray(v)
        tp = frozenset(key((x + sh[0], y + sh[1])) for x, y in P)
        tq = frozenset(key((x + sh[0], y + sh[1])) for x, y in Q)
        lst = used.setdefault(vcl, set())
        if tp in lst or tq in lst:
            ok = False
            break
        lst |= {tp, tq}
    if not ok:
        continue
    # hinge count per triangle class
    cnt = [0] * len(TC)
    for e, c in zip(EC, choice):
        if c:
            _, ta, tb, _ = opts[EC.index(e)][c]
            cnt[ta] += 1
            cnt[tb] += 1
    valid.append((choice, tuple(cnt)))
print("valid assignments:", len(valid))
from collections import Counter
H = Counter(sum(1 for c in ch if c) for ch, _ in valid)
print("by number of hinges per cell:", dict(sorted(H.items())))
full = [v for v in valid if min(v[1]) >= 2]
print("every triangle with >=2 hinges:", len(full),
      Counter(sum(1 for c in ch if c) for ch, _ in full))
