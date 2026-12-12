import time, sys
from collections import Counter
import numpy as np
from linkage import Tiling, Structure

def pc(T, c, n):
    """integer primitive coordinates of an n-gon centroid c (relative to
    origin), measured from the n-gon nearest to the origin"""
    ref = min((T.cen[i] - T.origin for i in range(len(T.n)) if T.n[i] == n),
              key=lambda v: np.hypot(*v))
    f = np.linalg.solve(T.prim, c - ref)
    assert np.allclose(f, np.round(f), atol=1e-6)
    return np.round(f).astype(int)

def run(name, config, S, remove, mode="all", limit=None, seeds=(None,)):
    t0 = time.time()
    T = Tiling(config)
    if callable(S):
        S = S(T)
    st = Structure(T, S, (lambda n, c: remove(T, n, c)), mode)
    S0, mat = st.compact_area(), st.material()
    res = []
    hls = list(st.assignments())
    for k, hl in enumerate(hls):
        if limit and k >= limit: break
        best = None
        for sd in seeds:
            try:
                traj, why, nul = st.deploy(hl, seed=sd)
            except Exception:
                continue
            A = st.area(traj[-1])
            if best is None or A > best[0]:
                best = (A, why, nul, len(traj) > 1)
        res.append((round(best[0] / S0, 4),) + best[1:])
    print(f"{name}: bodies={len(st.B)} edges={len(st.E)} valid={len(hls)} "
          f"S0={S0:.4f} phi0={1-mat/S0:.3f} ({time.time()-t0:.0f}s)", flush=True)
    for (M, why, nul, moved), c in sorted(Counter(res).items(), key=lambda z: -z[0][0]):
        print(f"   M={M:.4f} phi={1-mat/(M*S0):.4f} stop={why} nullity={nul} x{c}", flush=True)
    return st, hls, res

def is60(T):
    a, b = T.prim.T
    return np.dot(a, b) > 0


def sq3(T):
    """sqrt3 x sqrt3 supercell of a hexagonal lattice"""
    return [[1, 2], [1, -1]] if is60(T) else [[1, 1], [-1, 2]]


def colour3(T, i):
    """3-colouring of the hexagonal lattice sites"""
    return (i[0] - i[1]) % 3 if is60(T) else (i[0] + i[1]) % 3


SQ3 = sq3
ROWS = {
 "31212": ("(3,12,12) tri + 1/3 dodec", (3,12,12), SQ3,
           lambda T,n,c: n == 3 or (n == 12 and colour3(T, pc(T, c, 12)) == 2)),
 "8":  ("Row 8 (6b,6,6)", (6,6,6), SQ3,
           lambda T,n,c: colour3(T, pc(T, c, 6)) == 2),
 "9":  ("Row 9 (4b,8,8)", (4,8,8), [[1,1],[1,-1]], lambda T,n,c: n == 4),
 "12": ("Row 12 (3,3,3,3,6b)", (3,3,3,3,6), [[1,0],[0,1]], lambda T,n,c: n == 6),
}
if __name__ == "__main__":
    for k in sys.argv[1:]:
        run(*ROWS[k])
