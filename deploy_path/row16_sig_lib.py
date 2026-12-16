import numpy as np
from collections import defaultdict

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

