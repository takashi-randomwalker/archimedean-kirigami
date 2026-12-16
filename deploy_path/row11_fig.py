"""Row 11 (Fig.3 row 4 col 1): draw every converged layout (squares hinged at
all corners, triangles 2 hinges) in the given cell, to find the one whose two
triangles between squares point into opposite pores (Suzuki 2026-12-16)."""
import sys, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from linkage import Tiling, Structure
from table3 import ROWS
from draw_max import draw
from row16_sig_lib import signature
name, cfg, S, rem = ROWS["11"]
T = Tiling(cfg)
S = json.loads(sys.argv[1]); tag = sys.argv[2]
st = Structure(T, S, lambda n, c: rem(T, n, c), "cut")
S0, mat = st.compact_area(), st.material()
k = 0
for i, hl in enumerate(st.assignments()):
    sig = signature(st, hl)
    if not all((n != 4 or 0 in g) and (n != 3 or len(g) >= 2) for n, g in sig):
        continue
    for sd in (None, 0, 1, 2):
        try:
            traj, why, nul = st.deploy(hl, seed=sd)
        except Exception:
            continue
        M = st.area(traj[-1]) / S0
        if why == "max" and M > 1.5:
            break
    else:
        continue
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
    draw(axs[0], st, traj[0], hl, f"compact, layout {i}")
    draw(axs[1], st, traj[-1], hl, f"maximal area: M = {M:.4f}, phi = {1-mat/(M*S0):.4f}")
    plt.tight_layout()
    out = f"/private/tmp/claude-501/-Users-yoshino-Library-CloudStorage-Dropbox----------Claude/2d7be780-6993-4407-a5a4-68775f665187/scratchpad/r11_{tag}_{i}.png"
    plt.savefig(out, dpi=90); plt.close(fig); print(out, M, flush=True)
