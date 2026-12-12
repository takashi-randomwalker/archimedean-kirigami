"""Row 12 deployment: steepest area ascent on the constraint manifold."""
import sys
import numpy as np
src = open("snub_enum.py").read()
exec(src.split("valid = []")[0])
exec("valid = []" + src.split("valid = []")[1].split('print("valid')[0])
full = [v for v in valid if min(v[1]) >= 2]

REP = [tri_cls[c] for c in TC]
CEN = [np.array(centroid(p)) for p in REP]
LOC = [np.array(p) - c for p, c in zip(REP, CEN)]
S0 = abs(np.linalg.det(Lm))
MAT = 8 * np.sqrt(3) / 4


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def hinge_list(choice):
    out = []
    for e, c in zip(EC, choice):
        _, ta, tb, (P, Q, v) = opts[EC.index(e)][c]
        cp, cq = np.array(centroid(P)), np.array(centroid(Q))
        na = np.array(cell(cp)) - np.array(cell(CEN[ta]))
        nb = np.array(cell(cq)) - np.array(cell(CEN[tb]))
        # local coordinates (body frame = reference orientation)
        out.append((ta, np.array(v) - cp, na, tb, np.array(v) - cq, nb))
    return out


def unpack(x):
    P = x[:24].reshape(8, 3)
    L = x[24:28].reshape(2, 2)          # rows: L1, L2
    return P, L


def F(x, H):
    P, L = unpack(x)
    r = []
    for ta, pa, na, tb, pb, nb in H:
        A = P[ta, :2] + rot(P[ta, 2]) @ pa + na @ L
        B = P[tb, :2] + rot(P[tb, 2]) @ pb + nb @ L
        r.extend(A - B)
    # gauge: body 0 position fixed, L1 direction fixed
    r.extend([P[0, 0] - x0g[0], P[0, 1] - x0g[1],
              L[0, 0] * L1dir[1] - L[0, 1] * L1dir[0]])
    return np.array(r)


def jac(f, x, H, h=1e-7):
    f0 = f(x, H)
    J = np.empty((len(f0), len(x)))
    for i in range(len(x)):
        xp = x.copy(); xp[i] += h
        J[:, i] = (f(xp, H) - f0) / h
    return J


def area(x):
    _, L = unpack(x)
    return abs(np.linalg.det(L))


def polys_of(x, span=1):
    P, L = unpack(x)
    out = []
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            sh = i * L[0] + j * L[1]
            for b in range(8):
                out.append((b, i, j, P[b, :2] + sh + LOC[b] @ rot(P[b, 2]).T))
    return out


def overlap(P, Q, tol=1e-7):
    for poly in (P, Q):
        m = len(poly)
        for k in range(m):
            e = poly[(k + 1) % m] - poly[k]
            n = np.array([e[1], -e[0]])
            p, q = P @ n, Q @ n
            if p.max() <= q.min() + tol or q.max() <= p.min() + tol:
                return False
    return True


def any_overlap(x):
    ps = polys_of(x)
    base = [p for p in ps if p[1] == 0 and p[2] == 0]
    for b, _, _, A in base:
        for c, i, j, B in ps:
            if (c, i, j) == (b, 0, 0):
                continue
            if np.linalg.norm(A.mean(0) - B.mean(0)) < 1.2 and overlap(A, B):
                return True
    return False


def correct(x, H):
    for _ in range(30):
        r = F(x, H)
        if np.max(np.abs(r)) < 1e-11:
            return x, True
        J = jac(F, x, H)
        x = x - np.linalg.lstsq(J, r, rcond=None)[0]
    return x, np.max(np.abs(F(x, H))) < 1e-9


def ascend(choice, h=0.01, nmax=4000):
    global x0g, L1dir
    H = hinge_list(choice)
    x = np.concatenate([np.concatenate([[c[0], c[1], 0.0] for c in CEN]),
                        Lm.T.reshape(-1)])
    x0g, L1dir = CEN[0].copy(), Lm[:, 0] / np.linalg.norm(Lm[:, 0])
    assert np.max(np.abs(F(x, H))) < 1e-9
    J = jac(F, x, H)
    nullity = J.shape[1] - np.linalg.matrix_rank(J, tol=1e-6)
    traj = [x.copy()]
    why = "nmax"
    for it in range(nmax):
        J = jac(F, x, H)
        U, s, Vt = np.linalg.svd(J)
        rank = (s > 1e-8 * s[0]).sum()
        N = Vt[rank:].T
        g = np.zeros_like(x)
        eps = 1e-6
        for i in range(24, 28):
            xp = x.copy(); xp[i] += eps
            g[i] = (area(xp) - area(x)) / eps
        d = N @ (N.T @ g)
        if np.linalg.norm(d) < 1e-6:
            why = "max"
            break
        xn, ok = correct(x + h * d / np.linalg.norm(d), H)
        if not ok:
            why = "solver"; break
        if any_overlap(xn):
            why = "overlap"; break
        x = xn
        traj.append(x.copy())
    return traj, why, nullity


if __name__ == "__main__":
    print("S0 =", S0, " material =", MAT)
    for k, (choice, cnt) in enumerate(full):
        traj, why, nul = ascend(choice)
        S = area(traj[-1])
        print(f"{k}: {choice} nullity(compact)={nul} steps={len(traj)-1} "
              f"stop={why} M={S/S0:.4f} phi={1-MAT/S:.4f}", flush=True)
