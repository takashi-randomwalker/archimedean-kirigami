"""ESM movies for R2-3: the computed deployment paths of Figure 6.

Usage: PYTHONPATH=. python3 esm_movies.py OUTDIR
  OUTDIR/ESM_movie1_31212.mp4  (a) (3,12,12) via (3b,12,12b), [{12,3}^6]
  OUTDIR/ESM_movie2_33336.mp4  (b) (3,3,3,3,6b), [{{3,1},{3,0}^2}^6]
Same data and drawing as fig_paths.py; the view is fixed in size so that the
expansion is visible.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.animation import FuncAnimation, FFMpegWriter

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "font.size": 11})
import k31212 as K

ns = {}
exec(open("snub_path.py").read().split('if __name__')[0], ns)

OUT = sys.argv[1] if len(sys.argv) > 1 else ".."
FOOT = ("Suzuki & Yoshino, Deployability and classification of kirigami "
        "structures derived from Archimedean tilings,\n"
        "Proc. R. Soc. A (doi:10.1098/rspa.2026.1119), electronic "
        "supplementary material, {}")
FPS = 20


def layout(title, movie):
    fig = plt.figure(figsize=(9.6, 5.4), dpi=150)
    ax = fig.add_axes([0.02, 0.10, 0.55, 0.74])
    ax2 = fig.add_axes([0.66, 0.24, 0.31, 0.55])
    fig.text(0.5, 0.96, title, ha="center", va="center", fontsize=12)
    fig.text(0.5, 0.045, FOOT.format(movie), ha="center", va="center",
             fontsize=7.5, color="0.35")
    return fig, ax, ax2


def cellbox(ax, o, L1, L2):
    ax.plot(*np.array([o, o + L1, o + L1 + L2, o + L2, o]).T, "k--", lw=0.8)


def frame(ax, c, r):
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal")
    ax.axis("off")


def movie_a(path):
    out, _ = K.path((-1, -1, -1), 1)
    S0 = abs(K.T1[0] * K.T2[1] - K.T1[1] * K.T2[0])
    H = K.hinges((-1, -1, -1))
    th = np.array([np.degrees(o[0]) for o in out])
    M = np.array([K.area(o[1]) / S0 for o in out])
    seq = list(range(len(out))) + [len(out) - 1] * FPS          # hold 1 s at the end
    fig, ax, ax2 = layout(r"$(3,12,12)$ via $(\bar3,12,\overline{12})$:  "
                          r"$[\{12,3\}^6]$  (kagome linkage of dodecagons)",
                          "movie 1")

    def draw(k):
        ax.clear()
        t, x = out[k]
        tB, bx, by, l1, L2x, L2y = x
        L1, L2 = l1 * K.e1, np.array([L2x, L2y])
        cB = np.array([bx, by])
        for i in range(-3, 4):
            for j in range(-3, 4):
                sh = i * L1 + j * L2
                for c, tt, col in ((np.zeros(2), t, "#9ecae1"), (cB, tB, "#fdae6b")):
                    ax.add_patch(Polygon(sh + c + K.VERTS @ K.rot(tt).T,
                                         fc=col, ec="0.3", lw=0.4))
                for tri in (np.array([sh + K.rot(t) @ pA for pA, _, _ in H]),
                            np.array([sh + cB + K.rot(tB) @ pB for _, pB, _ in H])):
                    ax.add_patch(Polygon(tri, fill=False, ec="k", lw=0.6))
                    ax.plot(*tri.T, "o", ms=2.5, color="crimson")
        cellbox(ax, np.zeros(2), L1, L2)
        frame(ax, (L1 + L2) / 2, 9.5)
        ax.set_title(rf"$\theta={np.degrees(t):4.1f}^\circ$,  $M={M[k]:.3f}$")
        ax2.clear()
        ax2.plot(th, M, "k-", lw=1)
        ax2.plot(th[k], M[k], "o", color="crimson")
        ax2.set_xlim(0, 30)
        ax2.set_xlabel(r"$\theta$ (deg)")
        ax2.set_ylabel(r"$M$")
        ax2.set_title(r"$M=\cos^2(15^\circ-\theta)/\cos^2 15^\circ$", fontsize=10)

    ani = FuncAnimation(fig, lambda i: draw(seq[i]), frames=len(seq))
    ani.save(path, writer=FFMpegWriter(fps=FPS, bitrate=2400))
    print(path)


def movie_b(path):
    T = np.load("snub_p3_traj.npy")
    S0 = ns["S0"]
    Ms = np.array([ns["area"](x) / S0 for x in T])
    kmax = int(np.argmax(Ms > Ms.max() - 1e-4))
    T, Ms = T[:kmax + 1], Ms[:kmax + 1]
    th0 = np.array([np.degrees(ns["unpack"](x)[0][0, 2]) for x in T])
    # equal steps in M, 8 s
    idx = [int(np.argmin(abs(Ms - m))) for m in np.linspace(Ms[0], Ms[-1], 8 * FPS)]
    seq = idx + [idx[-1]] * (2 * FPS)
    Lmax = np.linalg.norm(ns["unpack"](T[-1])[1][0])
    fig, ax, ax2 = layout(r"$(3,3,3,3,6)$ via $(3,3,3,3,\bar6)$:  "
                          r"$[\{\{3,1\},\{3,0\}^2\}^6]$  (largest magnification)",
                          "movie 2")

    def draw(k):
        ax.clear()
        x = T[k]
        P, L = ns["unpack"](x)
        for b, i, j, poly in ns["polys_of"](x, span=5):
            ax.add_patch(Polygon(poly, fc="#e34a33" if b in (1, 6) else "#31a354",
                                 ec="k", lw=0.3))
        o = P[0, :2]
        cellbox(ax, o, L[0], L[1])
        frame(ax, o + (L[0] + L[1]) / 2, 1.05 * Lmax)
        ax.set_title(rf"$\theta_0={th0[k]:5.1f}^\circ$,  $M={Ms[k]:.3f}$")
        ax2.clear()
        ax2.plot(th0, Ms, "k-", lw=1)
        ax2.plot(th0[k], Ms[k], "o", color="crimson")
        ax2.set_xlabel(r"$\theta_0$ (deg)")
        ax2.set_ylabel(r"$M$")
        ax2.set_title(r"max $M=(16+8\sqrt{3})/7\approx4.265$", fontsize=10)

    ani = FuncAnimation(fig, lambda i: draw(seq[i]), frames=len(seq))
    ani.save(path, writer=FFMpegWriter(fps=FPS, bitrate=2400))
    print(path)


if __name__ == "__main__":
    which = sys.argv[2:] or ["a", "b"]
    if "a" in which:
        movie_a(f"{OUT}/ESM_movie1_31212.mp4")
    if "b" in which:
        movie_b(f"{OUT}/ESM_movie2_33336.mp4")
