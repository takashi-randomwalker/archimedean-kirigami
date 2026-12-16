"""Row 16 (Fig.3 row 4 col 3): cut-mode candidates whose squares are hinged
at opposite corners ({4,1}); deploy them and print the hinge signature."""
import sys, json
from collections import Counter, defaultdict
import numpy as np
from linkage import Tiling, Structure
from table3 import ROWS

def canon(g):
    c = [tuple(g[i:] + g[:i]) for i in range(len(g))]
    r = [tuple(g[::-1][i:] + g[::-1][:i]) for i in range(len(g))]
    return min(c + r)

def signature(st, hl):
    corners = defaultdict(set)
    for bi, pi, ni, bj, pj, nj in st.hinge_data(hl):
        for b, p in ((bi, pi), (bj, pj)):
            R = st.rep[b] - st.repc[b]
            corners[b].add(int(np.argmin(np.hypot(*(R - p).T))))
    sig = []
    for b in range(len(st.B)):
        n = len(st.rep[b]); ks = sorted(corners[b])
        g = [(ks[(i + 1) % len(ks)] - ks[i]) % n - 1 for i in range(len(ks))] if len(ks) > 1 else [n - 1]
        sig.append((n, canon(g)))
    return sig

key = sys.argv[1]
import os; SQ = int(os.environ.get("SQGAP", "1"))   # 1: {4,1} (Row 16), 0: {4,0} (Row 11)
name, cfg, S, rem = ROWS[key]
T = Tiling(cfg)
if callable(S):
    S = S(T)
if len(sys.argv) > 2:
    S = json.loads(sys.argv[2])
st = Structure(T, S, lambda n, c: rem(T, n, c), "cut")
S0, mat = st.compact_area(), st.material()
cand = []
for hl in st.assignments():
    sig = signature(st, hl)
    if all(len(g) >= 1 and (n != 4 or SQ in g) and (n != 3 or len(g) >= 2) for n, g in sig):
        cand.append((hl, sig))
print(name, S, "candidates with a {4,1} side on every square, triangles >= 2 hinges:", len(cand), flush=True)
res = Counter()
for hl, sig in cand:
    best = None
    for sd in (None, 0, 1, 2):
        try:
            traj, why, nul = st.deploy(hl, seed=sd)
        except Exception:
            continue
        M = st.area(traj[-1]) / S0
        if best is None or M > best[0]:
            best = (M, why)
    if best is None:
        continue
    res[(round(best[0], 4), best[1], len(hl), tuple(sorted(sig)))] += 1
for (M, why, nh, sig), c in sorted(res.items(), key=lambda z: -z[0][0]):
    tag = "DISCONNECTED?" if M > 20 else ""
    print(f"  M={M:.4f} phi={1-mat/(M*S0):.4f} stop={why} hinges={nh} x{c} {tag}  ",
          " ".join(f"{n}:{g}" for n, g in sig), flush=True)
