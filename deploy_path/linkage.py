"""Periodic rigid-polygon linkages derived from Archimedean tilings.

A structure is specified by
  * the vertex configuration of the parent tiling,
  * a supercell (integer matrix on the primitive lattice),
  * a removal rule (which tiles of the supercell are removed),
  * a hinge mode: 'all' (every edge shared by two remaining tiles is cut
    and keeps a hinge at one endpoint) or 'cut' (each such edge may also be
    cut completely).
All periodic hinge assignments satisfying the hinge conventions (H1),(H2)
are enumerated; for each, the structure is deployed from the compact state
by steepest ascent of the cell area on the constraint manifold (lattice
vectors free), stopping at a stationary point of the area or at the first
contact (overlap) between tiles.
"""
import itertools
import math
import sys
import os

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "verify_3cycle"))
from three_cycles import build, key, centroid  # noqa: E402


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def sat_overlap(P, Q, tol=1e-7):
    for poly in (P, Q):
        m = len(poly)
        for k in range(m):
            e = poly[(k + 1) % m] - poly[k]
            n = np.array([e[1], -e[0]])
            p, q = P @ n, Q @ n
            if p.max() <= q.min() + tol or q.max() <= p.min() + tol:
                return False
    return True


def separation(P, Q):
    """Signed SAT gap of convex polygons: > 0 separated, 0 touching,
    < 0 overlapping (minus the smallest penetration over the axes)."""
    best = -np.inf
    for poly in (P, Q):
        m = len(poly)
        for k in range(m):
            e = poly[(k + 1) % m] - poly[k]
            n = np.array([e[1], -e[0]]) / np.hypot(*e)
            p, q = P @ n, Q @ n
            best = max(best, q.min() - p.max(), p.min() - q.max())
    return best


class Tiling:
    def __init__(self, config, R=11.0):
        patch = build(config, R)
        self.polys = [np.array(p) for p in patch.polys.values()]
        self.keys = [frozenset(key(v) for v in p) for p in patch.polys.values()]
        self.keyset = set(self.keys)
        self.n = [len(p) for p in self.polys]
        self.cen = np.array([p.mean(0) for p in self.polys])
        self.origin = self.cen[np.argmin(np.hypot(*self.cen.T))]
        self.prim = self._primitive()

    def _is_translation(self, t):
        for P, c in zip(self.polys, self.cen):
            if np.hypot(*(c - self.origin)) > 4.0:
                continue
            d = np.hypot(*(self.cen - (c + t)).T)
            j = int(np.argmin(d))
            if d[j] > 1e-5 or self.n[j] != len(P):
                return False
            Q = self.polys[j]
            if np.min(np.hypot(*(Q - (P[0] + t)).T)) > 1e-5:
                return False
        return True

    def _primitive(self):
        seen, cands = set(), []
        for c in self.cen:
            t = c - self.origin
            k = tuple(np.round(t, 5))
            if 1e-6 < np.hypot(*t) < 6.0 and k not in seen:
                seen.add(k)
                cands.append(tuple(t))
        cands.sort(key=lambda v: np.hypot(*v))
        good = [np.array(t) for t in cands if self._is_translation(np.array(t))]
        t1 = good[0]
        t2 = next(t for t in good if abs(t1[0] * t[1] - t1[1] * t[0]) > 1e-6)
        return np.array([t1, t2]).T          # columns


class Structure:
    def __init__(self, tiling, S, remove, mode="all"):
        """S: 2x2 integer matrix, supercell columns = prim @ S.
        remove(n, frac) -> bool, frac = fractional supercell coordinates of
        the tile centroid (in [0,1))."""
        self.t = tiling
        self.L0 = tiling.prim @ np.array(S, dtype=float)
        self.Li = np.linalg.inv(self.L0)
        self.mode = mode
        T = tiling
        keep = []
        for i, c in enumerate(T.cen):
            if np.hypot(*(c - T.origin)) > 7.5:
                continue
            if not remove(T.n[i], c - T.origin):
                keep.append(i)
        self.keep = set(keep)
        # body classes
        self.bcls = {}
        for i in keep:
            self.bcls.setdefault(self.cls(T.cen[i]), i)
        self.B = sorted(self.bcls)
        self.bidx = {c: k for k, c in enumerate(self.B)}
        self.rep = [T.polys[self.bcls[c]] for c in self.B]
        self.repc = [T.cen[self.bcls[c]] for c in self.B]
        self.loc = [p - c for p, c in zip(self.rep, self.repc)]
        # shared edges between kept tiles (classes)
        vt = {}
        for i in keep:
            for v in T.polys[i]:
                vt.setdefault(key(v), []).append(i)
        ecls = {}
        for i in keep:
            P = T.polys[i]
            m = len(P)
            for a in range(m):
                va, vb = P[a], P[(a + 1) % m]
                others = set(vt[key(va)]) & set(vt[key(vb)]) - {i}
                for j in others:
                    mid = (va + vb) / 2
                    c = self.cls(mid)
                    if c not in ecls:
                        ecls[c] = (i, j, va, vb)
        self.E = [ecls[c] for c in sorted(ecls)]
        # tiles around each vertex class, in cyclic order (for (H1),(H2))
        self.vcls = {}
        for i in keep:
            for v in T.polys[i]:
                self.vcls.setdefault(self.cls(v), v)

    def frac(self, p):
        f = self.Li @ (np.asarray(p) - self.t.origin)
        return f - np.floor(f + 1e-6)

    def cls(self, p):
        f = self.frac(p)
        return (round(f[0] * 1e5) % 100000, round(f[1] * 1e5) % 100000)

    def cell(self, p):
        f = self.Li @ (np.asarray(p) - self.t.origin)
        return np.floor(f + 1e-6).astype(int)

    # ------------------------------------------------------------------
    def assignments(self):
        """Yield hinge lists satisfying (H2): per vertex instance, every
        tile in at most one hinge."""
        T = self.t
        opts = []
        for (i, j, va, vb) in self.E:
            o = [(i, j, va), (i, j, vb)]
            if self.mode == "cut":
                o = [None] + o
            opts.append(o)
        for choice in itertools.product(*opts):
            used = {}
            ok = True
            for h in choice:
                if h is None:
                    continue
                i, j, v = h
                vc = self.cls(v)
                sh = self.vcls[vc] - v
                ki = (self.cls(T.cen[i]), tuple(self.cell(T.cen[i] + sh)))
                kj = (self.cls(T.cen[j]), tuple(self.cell(T.cen[j] + sh)))
                s = used.setdefault(vc, set())
                if ki in s or kj in s:
                    ok = False
                    break
                s |= {ki, kj}
            if ok:
                yield [h for h in choice if h is not None]

    def assignments_deg(self, degree):
        """Backtracking enumeration for mode 'cut' with a prescribed number
        of hinges per body class (dict body index -> count)."""
        T = self.t
        E = self.E
        bi = [(self.bidx[self.cls(T.cen[i])], self.bidx[self.cls(T.cen[j])]) for i, j, _, _ in E]
        cnt = [0] * len(self.B)
        # remaining capacity check: edges left touching each body
        left = [0] * len(self.B)
        for a, b in bi:
            left[a] += 1
            left[b] += 1
        used = {}
        out = []
        chosen = []

        def ids(i, j, v):
            vc = self.cls(v)
            sh = self.vcls[vc] - v
            return vc, (self.cls(T.cen[i]), tuple(self.cell(T.cen[i] + sh))), \
                (self.cls(T.cen[j]), tuple(self.cell(T.cen[j] + sh)))

        def rec(k):
            if k == len(E):
                if all(cnt[b] == degree[b] for b in range(len(self.B))):
                    out.append(list(chosen))
                return
            a, b = bi[k]
            i, j, va, vb = E[k]
            left[a] -= 1
            left[b] -= 1
            # option: cut completely
            if cnt[a] + left[a] >= degree[a] and cnt[b] + left[b] >= degree[b]:
                rec(k + 1)
            for v in (va, vb):
                if cnt[a] + 1 > degree[a] or cnt[b] + 1 > degree[b] + (a == b) * 0:
                    continue
                if a == b and cnt[a] + 2 > degree[a]:
                    continue
                vc, ki, kj = ids(i, j, v)
                s = used.setdefault(vc, set())
                if ki in s or kj in s:
                    continue
                s |= {ki, kj}
                cnt[a] += 1
                cnt[b] += 1
                chosen.append((i, j, v))
                if cnt[a] + left[a] >= degree[a] and cnt[b] + left[b] >= degree[b]:
                    rec(k + 1)
                chosen.pop()
                cnt[a] -= 1
                cnt[b] -= 1
                s -= {ki, kj}
            left[a] += 1
            left[b] += 1

        rec(0)
        return out

    def hinge_data(self, hl):
        T = self.t
        out = []
        for i, j, v in hl:
            bi, bj = self.bidx[self.cls(T.cen[i])], self.bidx[self.cls(T.cen[j])]
            ni = self.cell(T.cen[i]) - self.cell(self.repc[bi])
            nj = self.cell(T.cen[j]) - self.cell(self.repc[bj])
            out.append((bi, v - T.cen[i], ni, bj, v - T.cen[j], nj))
        return out

    def opening(self, hl):
        """Linear non-penetration constraints of hinged edge pairs:
        sigma * (theta_i - theta_j) >= 0, sigma = +1 if tile i lies to the
        left of the shared edge directed away from the hinge."""
        T = self.t
        rows = []
        for i, j, v in hl:
            P = T.polys[i]
            k = int(np.argmin(np.hypot(*(P - v).T)))
            nb = [P[(k + 1) % len(P)], P[k - 1]]
            Q = T.polys[j]
            w = next(q for q in nb if np.min(np.hypot(*(Q - q).T)) < 1e-6)
            u = w - v
            c = T.cen[i] - v
            sigma = 1.0 if u[0] * c[1] - u[1] * c[0] > 0 else -1.0
            bi, bj = self.bidx[self.cls(T.cen[i])], self.bidx[self.cls(T.cen[j])]
            row = np.zeros(3 * len(self.B) + 4)
            row[3 * bi + 2] += sigma
            row[3 * bj + 2] -= sigma
            rows.append(row)
        return np.array(rows)

    # ------------------------------------------------------------------
    def x0(self):
        return np.concatenate([np.concatenate([[c[0], c[1], 0.0] for c in self.repc]),
                               self.L0.T.reshape(-1)])

    def unpack(self, x):
        nb = len(self.B)
        return x[:3 * nb].reshape(nb, 3), x[3 * nb:3 * nb + 4].reshape(2, 2)

    def F_J(self, x, H):
        """Residual and analytic Jacobian (hinges + gauge)."""
        P, L = self.unpack(x)
        nb = len(self.B)
        nr = 2 * len(H) + 3
        r = np.zeros(nr)
        J = np.zeros((nr, len(x)))
        for k, (a, pa, na, b, pb, nb_) in enumerate(H):
            Ra, Rb = rot(P[a, 2]), rot(P[b, 2])
            A = P[a, :2] + Ra @ pa + na @ L
            Bp = P[b, :2] + Rb @ pb + nb_ @ L
            r[2 * k:2 * k + 2] = A - Bp
            J[2 * k:2 * k + 2, 3 * a:3 * a + 2] += np.eye(2)
            J[2 * k:2 * k + 2, 3 * a + 2] += rot(P[a, 2] + np.pi / 2) @ pa
            J[2 * k:2 * k + 2, 3 * b:3 * b + 2] -= np.eye(2)
            J[2 * k:2 * k + 2, 3 * b + 2] -= rot(P[b, 2] + np.pi / 2) @ pb
            for m in range(2):
                J[2 * k:2 * k + 2, 3 * nb + 2 * m:3 * nb + 2 * m + 2] += (na[m] - nb_[m]) * np.eye(2)
        # gauge: body 0 fixed in position, L1 direction fixed
        r[-3:-1] = P[0, :2] - self.repc[0]
        J[-3, 0] = J[-2, 1] = 1.0
        d = self.L0[:, 0] / np.linalg.norm(self.L0[:, 0])
        r[-1] = L[0, 0] * d[1] - L[0, 1] * d[0]
        J[-1, 3 * nb] = d[1]
        J[-1, 3 * nb + 1] = -d[0]
        return r, J

    def area(self, x):
        _, L = self.unpack(x)
        return abs(np.linalg.det(L))

    def area_grad(self, x):
        _, L = self.unpack(x)
        nb = len(self.B)
        g = np.zeros_like(x)
        s = np.sign(np.linalg.det(L))
        g[3 * nb:3 * nb + 4] = s * np.array([L[1, 1], -L[1, 0], -L[0, 1], L[0, 0]])
        return g

    def bodies(self, x, span=1):
        P, L = self.unpack(x)
        out = []
        for i in range(-span, span + 1):
            for j in range(-span, span + 1):
                sh = i * L[0] + j * L[1]
                for b in range(len(self.B)):
                    out.append((b, i, j, P[b, :2] + sh + self.loc[b] @ rot(P[b, 2]).T))
        return out

    def overlap(self, x):
        bs = self.bodies(x)
        rmax = max(np.max(np.hypot(*l.T)) for l in self.loc)
        for b, i, j, A in bs:
            if i or j:
                continue
            ca = A.mean(0)
            for c, k, l, Bq in bs:
                if (c, k, l) == (b, 0, 0):
                    continue
                if np.hypot(*(Bq.mean(0) - ca)) < 2 * rmax + 1e-6 and sat_overlap(A, Bq):
                    return True
        return False

    def body(self, x, b, i, j):
        P, L = self.unpack(x)
        return P[b, :2] + i * L[0] + j * L[1] + self.loc[b] @ rot(P[b, 2]).T

    def contact_rows(self, x, hinged, eps=1e-3, fd=1e-7):
        """Gradients of the separations of nearly touching, non-hinged pairs."""
        rmax = max(np.max(np.hypot(*l.T)) for l in self.loc)
        P, L = self.unpack(x)
        rows = []
        nb = len(self.B)
        for b in range(nb):
            A = self.body(x, b, 0, 0)
            for c in range(nb):
                for i in (-1, 0, 1):
                    for j in (-1, 0, 1):
                        if (c, i, j) == (b, 0, 0) or (b, c, (i, j)) in hinged:
                            continue
                        Bq = self.body(x, c, i, j)
                        if np.hypot(*(A.mean(0) - Bq.mean(0))) > 2 * rmax + 1e-6:
                            continue
                        s0 = separation(A, Bq)
                        if s0 > eps:
                            continue
                        g = np.zeros_like(x)
                        for k in list(range(3 * b, 3 * b + 3)) + list(range(3 * c, 3 * c + 3)) + list(range(3 * nb, 3 * nb + 4)):
                            xp = x.copy(); xp[k] += fd
                            g[k] = (separation(self.body(xp, b, 0, 0), self.body(xp, c, i, j)) - s0) / fd
                        rows.append(g)
        return np.array(rows)

    def material(self):
        return sum(poly_area(p) for p in self.rep)

    def compact_area(self):
        return abs(np.linalg.det(self.L0))

    # ------------------------------------------------------------------
    def deploy(self, hl, h=0.02, nmax=3000, tol=1e-7, seed=None, kick=25):
        from scipy.optimize import minimize
        H = self.hinge_data(hl)
        C = self.opening(hl)
        hinged = set()
        for (a_, _, na, b_, _, nb) in H:
            hinged.add((a_, b_, tuple(nb - na)))
            hinged.add((b_, a_, tuple(na - nb)))
        x = self.x0()
        r, J = self.F_J(x, H)
        assert np.max(np.abs(r)) < 1e-8, np.max(np.abs(r))
        s = np.linalg.svd(J, compute_uv=False)
        nullity = J.shape[1] - (s > 1e-9 * s[0]).sum()
        traj, why = [x.copy()], "nmax"
        rng = np.random.default_rng(seed)
        for it in range(nmax):
            r, J = self.F_J(x, H)
            U, s, Vt = np.linalg.svd(J)
            N = Vt[(s > 1e-9 * s[0]).sum():].T       # tangent space basis
            g = N.T @ self.area_grad(x)
            if seed is not None and it < kick:
                rv = rng.standard_normal(len(g))
                rv /= np.linalg.norm(rv)
                g = g + max(3 * np.linalg.norm(g), 1.0) * rv
            act = C[(C @ x) < 1e-6] @ N if len(C) else np.zeros((0, N.shape[1]))
            cr = self.contact_rows(x, hinged)
            if len(cr):
                act = np.vstack([act, cr @ N]) if len(act) else cr @ N
            if len(act) and np.any(act @ g < -1e-12):
                res = minimize(lambda a: 0.5 * np.sum((a - g) ** 2), g,
                               jac=lambda a: a - g, method="SLSQP",
                               constraints=[{"type": "ineq", "fun": lambda a: act @ a,
                                             "jac": lambda a: act}])
                a = res.x
            else:
                a = g
            d = N @ a
            if np.linalg.norm(d) < tol and not (seed is not None and it < kick):
                why = "max"
                break
            xn = x + h * d / np.linalg.norm(d)
            for _ in range(40):
                r, J = self.F_J(xn, H)
                if np.max(np.abs(r)) < 1e-12:
                    break
                xn = xn - np.linalg.lstsq(J, r, rcond=None)[0]
            bad = (np.max(np.abs(self.F_J(xn, H)[0])) > 1e-9
                   or (self.area(xn) < self.area(x) - 1e-12 and not (seed is not None and it < kick))
                   or (len(C) and np.min(C @ xn) < -1e-6)
                   or self.overlap(xn))
            if bad:
                h *= 0.5
                if h < 1e-5:
                    why = "contact" if self.overlap(xn) else "max"
                    break
                continue
            x = xn
            traj.append(x.copy())
        return traj, why, nullity
