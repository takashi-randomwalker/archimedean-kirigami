"""Figures of the two converged {4,1} layouts of Row 16 (Fig.3 row 4 col 3) in a 2x2 cell."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from linkage import Tiling, Structure
from table3 import ROWS
from draw_max import draw
from row16_sig_lib import signature
name, cfg, S, rem = ROWS["16"]
T = Tiling(cfg)
st = Structure(T, [[2, 0], [0, 2]], lambda n, c: rem(T, n, c), "cut")
S0, mat = st.compact_area(), st.material()
_plot = plt.Axes.plot
def plot(self, *a, **k):
    if "ms" in k: k["ms"] = 5; k["color"] = "#1565c0"
    return _plot(self, *a, **k)
plt.Axes.plot = plot
import sys
TARGETS = [float(a) for a in sys.argv[1:]] or [3.4775, 4.6133]
found = {}
for hl in st.assignments():
    sig = signature(st, hl)
    if not all((n != 4 or g == (1, 1)) and (n != 3 or len(g) >= 2) for n, g in sig):
        continue
    for sd in (None, 0, 1, 2):
        try:
            traj, why, nul = st.deploy(hl, seed=sd)
        except Exception:
            continue
        M = st.area(traj[-1]) / S0
        t = next((t for t in TARGETS if abs(M - t) < 2e-3), None)
        if why == "max" and t is not None and t not in found:
            found[t] = (traj, hl)
    if len(found) == len(TARGETS):
        break
for M, (traj, hl) in found.items():
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
    draw(axs[0], st, traj[0], hl, "compact (hinges = blue dots, 2x2 unit cell = dashed)")
    draw(axs[1], st, traj[-1], hl, f"maximal area: M = {M:.3f}, phi = {1-mat/(M*S0):.3f}")
    plt.tight_layout(); fig.subplots_adjust(top=0.92)
    out = f"../requests261212_fig/fig3_r4c3_M{M:.2f}.png"
    plt.savefig(out, dpi=130); print(out)
