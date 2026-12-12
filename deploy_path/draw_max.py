"""Draw compact and maximal-area configurations of a Table 3 row."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from linkage import Tiling, Structure
from table3 import ROWS

COL = {3: "#31a354", 4: "#fdd835", 6: "#ec407a", 8: "#7e57c2", 12: "#ef5350"}


def best(key, seeds):
    name, cfg, S, rem = ROWS[key]
    T = Tiling(cfg)
    if callable(S):
        S = S(T)
    st = Structure(T, S, lambda n, c: rem(T, n, c), "all")
    top = None
    for hl in st.assignments():
        for sd in seeds:
            try:
                traj, why, nul = st.deploy(hl, seed=sd)
            except Exception:
                continue
            A = st.area(traj[-1])
            if top is None or A > top[0] + 1e-9:
                top = (A, traj, hl, why)
    return name, st, top


def draw(ax, st, x, hl, title, span=2):
    P, L = st.unpack(x)
    for b, i, j, poly in st.bodies(x, span=span):
        ax.add_patch(Polygon(poly, fc=COL.get(len(poly), "0.7"), ec="k", lw=0.4))
    H = st.hinge_data(hl)
    for a, pa, na, _, _, _ in H:
        q0 = P[a, :2] + np.array([[np.cos(P[a, 2]), -np.sin(P[a, 2])],
                                   [np.sin(P[a, 2]), np.cos(P[a, 2])]]) @ pa + na @ L
        for i in range(-span, span + 1):
            for j in range(-span, span + 1):
                q = q0 + i * L[0] + j * L[1]
                ax.plot(*q, "o", ms=2.2, color="k")
    o = P[0, :2]
    ax.plot(*np.array([o, o + L[0], o + L[0] + L[1], o + L[1], o]).T, "b--", lw=0.8)
    c = o + (L[0] + L[1]) / 2
    r = 1.15 * max(np.hypot(*L[0]), np.hypot(*L[1]))
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=10)


if __name__ == "__main__":
    key, out = sys.argv[1], sys.argv[2]
    nseed = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    name, st, (A, traj, hl, why) = best(key, (None,) + tuple(range(nseed)))
    S0, mat = st.compact_area(), st.material()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
    draw(axs[0], st, traj[0], hl, f"{name}: compact")
    draw(axs[1], st, traj[-1], hl, f"max: M = {A/S0:.4f}, φ = {1-mat/A:.4f} ({why})")
    plt.tight_layout(); plt.savefig(out, dpi=110)
    np.save(out.replace(".png", "_x.npy"), traj[-1])
    print(name, A / S0, 1 - mat / A, why)
