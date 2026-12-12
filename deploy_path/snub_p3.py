"""Row 12: p3-symmetric deployment path (hinge assignment 1)."""
import sys
import numpy as np
exec(open("snub_path.py").read().split('if __name__')[0])

G = rot(2 * np.pi / 3)
# body map under g: b -> (b', n) with  g(body b) = body b' + n.L
BMAP = []
for b in range(8):
    c2 = c0 + G @ (CEN[b] - c0)
    b2 = tidx[cls(c2)]
    n = np.array(cell(c2)) - np.array(cell(CEN[b2]))
    BMAP.append((b2, n))
# lattice map: G L_i = sum_j M_ij L_j
Mlat = np.round(np.linalg.solve(Lm, G @ Lm)).astype(int)   # columns
assert np.allclose(Lm @ Mlat, G @ Lm)


def Fsym(x, H):
    P, L = unpack(x)
    r = []
    for ta, pa, na, tb, pb, nb in H:
        A = P[ta, :2] + rot(P[ta, 2]) @ pa + na @ L
        B = P[tb, :2] + rot(P[tb, 2]) @ pb + nb @ L
        r.extend(A - B)
    for b, (b2, n) in enumerate(BMAP):
        r.extend(c0 + G @ (P[b, :2] - c0) - (P[b2, :2] + n @ L))
        r.append(np.sin(P[b2, 2] - P[b, 2]))
    Lc = L.T                                     # columns L1, L2
    r.extend((G @ Lc - Lc @ Mlat).reshape(-1))
    r.append(L[0, 0] * L1dir[1] - L[0, 1] * L1dir[0])
    return np.array(r)


def run(choice, h=0.01, nmax=4000):
    global x0g, L1dir
    H = hinge_list(choice)
    x = np.concatenate([np.concatenate([[c[0], c[1], 0.0] for c in CEN]),
                        Lm.T.reshape(-1)])
    x0g, L1dir = CEN[0].copy(), Lm[:, 0] / np.linalg.norm(Lm[:, 0])
    assert np.max(np.abs(Fsym(x, H))) < 1e-9
    J = jac(Fsym, x, H)
    s = np.linalg.svd(J, compute_uv=False)
    nul = J.shape[1] - (s > 1e-8 * s[0]).sum()
    traj, why = [x.copy()], "nmax"
    for it in range(nmax):
        J = jac(Fsym, x, H)
        U, s, Vt = np.linalg.svd(J)
        N = Vt[(s > 1e-8 * s[0]).sum():].T
        g = np.zeros_like(x)
        for i in range(24, 28):
            xp = x.copy(); xp[i] += 1e-6
            g[i] = (area(xp) - area(x)) / 1e-6
        d = N @ (N.T @ g)
        if np.linalg.norm(d) < 1e-6:
            why = "max"; break
        xn = x + h * d / np.linalg.norm(d)
        for _ in range(30):
            r = Fsym(xn, H)
            if np.max(np.abs(r)) < 1e-11:
                break
            xn = xn - np.linalg.lstsq(jac(Fsym, xn, H), r, rcond=None)[0]
        if np.max(np.abs(Fsym(xn, H))) > 1e-9:
            why = "solver"; break
        if any_overlap(xn):
            why = "overlap"; break
        x = xn
        traj.append(x.copy())
    return traj, why, nul


if __name__ == "__main__":
    traj, why, nul = run(full[1][0])
    np.save("snub_p3_traj.npy", np.array(traj))
    S = area(traj[-1])
    print(f"symmetric nullity={nul} steps={len(traj)-1} stop={why} "
          f"M={S/S0:.5f} (max {(16+8*np.sqrt(3))/7:.5f}) phi={1-MAT/S:.4f}")
