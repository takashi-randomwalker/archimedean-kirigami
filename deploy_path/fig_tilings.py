"""Figure for R1-4: the eleven Archimedean tilings, grouped by k, with the
status of the design types A-D (Table 2) under each tiling."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "verify_3cycle"))
from three_cycles import build  # noqa: E402

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "font.size": 9})

# tiles coloured by number of sides
FILL = {3: "#f6c98b", 4: "#a8d8a0", 6: "#9ec9e8", 8: "#c9b6e4", 12: "#f2a7b8"}

# status from Table 2: "y" realised, "n" ruled out, "?" open;
# for k = 5 the A/B entry is a single open entry
ROWS = [
    (3, [((6, 6, 6), "?yyn"), ((3, 12, 12), "??yn"),
         ((4, 6, 12), "??yn"), ((4, 8, 8), "?yyn")]),
    (4, [((4, 4, 4, 4), "yyyy"), ((3, 6, 3, 6), "y??y"),
         ((3, 4, 6, 4), "??yy")]),
    (5, [((3, 3, 3, 3, 6), "??yy"), ((3, 3, 3, 4, 4), "??y?"),
         ((3, 3, 4, 3, 4), "??yy")]),
    (6, [((3, 3, 3, 3, 3, 3), "y??y")]),
]
HALF = 2.6          # half-width of the window, in edge lengths


def draw_tiling(ax, cfg):
    HALF = 4.6 if 12 in cfg else 3.6 if 8 in cfg else 3.4 if cfg == (6, 6, 6) else 2.6
    patch = build(cfg, HALF * 1.6 + 2)
    clip = Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, transform=ax.transData)
    for pts in patch.polys.values():
        P = np.array(pts)
        if np.abs(P.mean(axis=0)).max() > HALF + 2.0:
            continue
        poly = Polygon(P, closed=True, fc=FILL[len(P)], ec="k", lw=0.5)
        poly.set_clip_path(clip)
        ax.add_patch(poly)
    ax.add_patch(Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF,
                           fill=False, ec="k", lw=0.6))
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_aspect("equal")
    ax.axis("off")


def badges(fig, ax, status, k):
    """Four boxes A-D under the panel; for k = 5, A and B share one box."""
    b = ax.get_position()
    w = b.width / 4.6
    h = w * fig.get_figwidth() / fig.get_figheight() * 0.62
    y = b.y0 - h - 0.006
    x0 = b.x0 + (b.width - 4 * w) / 2
    boxes = [("A", 0, 1), ("B", 1, 1), ("C", 2, 1), ("D", 3, 1)]
    if k == 5:
        boxes = [("A/B", 0, 2), ("C", 2, 1), ("D", 3, 1)]
    for lab, i, span in boxes:
        s = status[i]
        x = x0 + i * w + 0.004
        ww = span * w - 0.008
        if s == "y":
            fc, ec, col, ls = "#333333", "#333333", "white", "-"
        elif s == "n":
            fc, ec, col, ls = "#dddddd", "#999999", "#888888", "-"
        else:
            fc, ec, col, ls = "white", "#555555", "#333333", (0, (2, 1.5))
        r = Rectangle((x, y), ww, h, transform=fig.transFigure, fc=fc, ec=ec,
                      lw=0.7, ls=ls)
        fig.add_artist(r)
        txt = lab + ("?" if s == "?" else "")
        t = fig.text(x + ww / 2, y + h / 2, txt, ha="center", va="center",
                     color=col, fontsize=8)
        if s == "n":
            fig.add_artist(matplotlib.lines.Line2D(
                [x + 0.006, x + ww - 0.006], [y + h / 2, y + h / 2],
                transform=fig.transFigure, color="#888888", lw=0.8))


def main(out):
    fig = plt.figure(figsize=(6.3, 6.7))
    ncol = 4
    left, right, top, bottom = 0.09, 0.995, 0.975, 0.075
    cw = (right - left) / ncol
    rh = (top - bottom) / len(ROWS)
    pw = cw * 0.74
    ph = pw * fig.get_figwidth() / fig.get_figheight()
    for r, (k, tilings) in enumerate(ROWS):
        ytop = top - r * rh
        fig.text(0.035, ytop - ph / 2 - 0.02, f"$k={k}$", ha="center",
                 va="center", fontsize=10, rotation=90)
        for c, (cfg, status) in enumerate(tilings):
            x = left + c * cw + (cw - pw) / 2
            ax = fig.add_axes([x, ytop - ph - 0.025, pw, ph])
            ax.set_title("$(" + ",".join(map(str, cfg)) + ")$", fontsize=9,
                         pad=2)
            draw_tiling(ax, cfg)
            badges(fig, ax, status, k)
        if r < len(ROWS) - 1:
            yl = ytop - rh + 0.004
            fig.add_artist(matplotlib.lines.Line2D(
                [0.015, 0.995], [yl, yl], transform=fig.transFigure,
                color="#aaaaaa", lw=0.5))
    # legend
    y = 0.028
    items = [("y", "realised"), ("?", "open"),
             ("n", "ruled out (Section 2.6)")]
    x = 0.10
    for s, lab in items:
        fc, ec, ls = {"y": ("#333333", "#333333", "-"),
                      "n": ("#dddddd", "#999999", "-"),
                      "?": ("white", "#555555", (0, (2, 1.5)))}[s]
        fig.add_artist(Rectangle((x, y - 0.009), 0.035, 0.018,
                                 transform=fig.transFigure, fc=fc, ec=ec,
                                 lw=0.7, ls=ls))
        fig.text(x + 0.045, y, lab, va="center", fontsize=8.5)
        x += 0.30
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../Fig_tilings.pdf")
