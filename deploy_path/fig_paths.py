"""Figure for R2-3: deployment paths of (3,12,12) Type C and Row 12 (3,3,3,3,6b) Type C.

Usage: PYTHONPATH=. python3 fig_paths.py ../Fig05_paths.pdf
(a) dodecagon kagome linkage (k31212.py, analytic path); (b) Row 12 p3-symmetric
path (snub_p3_traj.npy from snub_p3.py).  Dashed: periodic unit cell.
"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9})

import k31212 as K
ns = {}
exec(open("snub_path.py").read().split('if __name__')[0], ns)

fig, axs = plt.subplots(2, 5, figsize=(14, 6.0),
                        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.1]})

def cellbox(ax, o, L1, L2):
    ax.plot(*np.array([o, o + L1, o + L1 + L2, o + L2, o]).T, "k--", lw=0.7)

def frame(ax, c, r, title):
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)

# ---- (a) (3,12,12) ------------------------------------------------------
out, _ = K.path((-1, -1, -1), 1)
S0a = abs(K.T1[0] * K.T2[1] - K.T1[1] * K.T2[0])
H = K.hinges((-1, -1, -1))
for ax, w in zip(axs[0, :4], [0, 5, 10, 15]):
    t, x = min(out, key=lambda o: abs(np.degrees(o[0]) - w))
    tB, bx, by, l1, L2x, L2y = x
    L1, L2 = l1 * K.e1, np.array([L2x, L2y]); cB = np.array([bx, by])
    for i in range(-2, 3):
        for j in range(-2, 3):
            sh = i * L1 + j * L2
            for c, tt, col in ((np.zeros(2), t, "#9ecae1"), (cB, tB, "#fdae6b")):
                ax.add_patch(Polygon(sh + c + K.VERTS @ K.rot(tt).T, fc=col, ec="0.3", lw=0.4))
            for tri in (np.array([sh + K.rot(t) @ pA for pA, _, _ in H]),
                        np.array([sh + cB + K.rot(tB) @ pB for _, pB, _ in H])):
                ax.add_patch(Polygon(tri, fill=False, ec="k", lw=0.6))
                ax.plot(*tri.T, "o", ms=2.2, color="crimson")
    cellbox(ax, np.zeros(2), L1, L2)
    frame(ax, (L1 + L2) / 2, 8.5, rf"$\theta={np.degrees(t):.0f}^\circ$,  $M={K.area(x)/S0a:.3f}$")
ax = axs[0, 4]
th = np.array([np.degrees(o[0]) for o in out]); M = np.array([K.area(o[1]) / S0a for o in out])
ax.plot(th, M, "k-", lw=1)
ax.set_xlabel(r"$\theta$ (deg)"); ax.set_ylabel(r"$M$"); ax.set_xlim(0, 30)
ax.set_title(r"$M=\cos^2(15^\circ-\theta)/\cos^2 15^\circ$"); ax.set_box_aspect(0.85)
axs[0, 0].text(-0.05, 1.08, "(a)", transform=axs[0, 0].transAxes, fontsize=12, weight="bold")

# ---- (b) Row 12 ---------------------------------------------------------
T = np.load("snub_p3_traj.npy")
S0b = ns["S0"]
Ms = np.array([ns["area"](x) / S0b for x in T])
kmax = int(np.argmax(Ms > Ms.max() - 1e-4))
T, Ms = T[:kmax + 1], Ms[:kmax + 1]
th0 = np.array([np.degrees(ns["unpack"](x)[0][0, 2]) for x in T])
for ax, w in zip(axs[1, :4], [1.0, 2.0, 3.0, Ms[-1]]):
    x = T[int(np.argmin(abs(Ms - w)))]
    P, L = ns["unpack"](x)
    for b, i, j, poly in ns["polys_of"](x, span=3):
        ax.add_patch(Polygon(poly, fc="#e34a33" if b in (1, 6) else "#31a354", ec="k", lw=0.3))
    o = P[0, :2]
    cellbox(ax, o, L[0], L[1])
    frame(ax, o + (L[0] + L[1]) / 2, 1.25 * np.linalg.norm(L[0]),
          rf"$\theta_0={np.degrees(P[0,2]):.0f}^\circ$,  $M={ns['area'](x)/S0b:.3f}$")
ax = axs[1, 4]
ax.plot(th0, Ms, "k-", lw=1)
ax.set_xlabel(r"$\theta_0$ (deg)"); ax.set_ylabel(r"$M$"); ax.set_box_aspect(0.85)
ax.set_title(r"max $M=(16+8\sqrt{3})/7$")
axs[1, 0].text(-0.05, 1.08, "(b)", transform=axs[1, 0].transAxes, fontsize=12, weight="bold")
plt.tight_layout()
plt.savefig(sys.argv[1])
print("th0 range", th0[0], th0[-1], "monotone", np.all(np.diff(th0) > -1e-9), "M max", Ms[-1])
