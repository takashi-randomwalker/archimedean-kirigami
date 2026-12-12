import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from k31212 import *

CH = (-1, -1, -1)
out, _ = path(CH, 1)
H = hinges(CH)
S0 = abs(T1[0] * T2[1] - T1[1] * T2[0])
fig = plt.figure(figsize=(15, 4.6))
want = [0, 7.5, 15]
for k, w in enumerate(want):
    ax = fig.add_subplot(1, 4, k + 1)
    t, x = min(out, key=lambda o: abs(np.degrees(o[0]) - w))
    tB, bx, by, l1, L2x, L2y = x
    L1, L2 = l1 * e1, np.array([L2x, L2y]); cB = np.array([bx, by])
    for i in range(-2, 3):
        for j in range(-2, 3):
            sh = i * L1 + j * L2
            for c, tt, col, sgn in ((np.zeros(2), t, "#9ecae1", 1), (cB, tB, "#fdae6b", -1)):
                ax.add_patch(Polygon(sh + c + VERTS @ rot(tt).T, fc=col, ec="0.4", lw=0.4))
            # hinge triangles (kagome)
            triA = np.array([sh + rot(t) @ pA for pA, _, _ in H])
            triB = np.array([sh + cB + rot(tB) @ pB for _, pB, _ in H])
            for tri in (triA, triB):
                ax.add_patch(Polygon(tri, fill=False, ec="k", lw=1.2))
                ax.plot(*tri.T, "o", ms=3, color="crimson")
    ax.set_title(f"θ = {np.degrees(t):.1f}°,  M = {area(x)/S0:.3f}", fontsize=10)
    ax.set_xlim(-6, 9); ax.set_ylim(-6, 8); ax.set_aspect("equal"); ax.axis("off")
ax = fig.add_subplot(1, 4, 4)
th = np.array([np.degrees(o[0]) for o in out]); M = np.array([area(o[1]) / S0 for o in out])
ax.plot(th, M, "k-")
tt = np.linspace(0, 30, 200)
ax.plot(tt, np.cos(np.radians(15 - tt))**2 / np.cos(np.radians(15))**2, "r--", lw=1,
        label=r"$\cos^2(15^\circ-\theta)/\cos^2 15^\circ$")
ax.set_xlabel("θ (deg)"); ax.set_ylabel("M"); ax.legend(fontsize=8); ax.set_box_aspect(0.8)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=100)
