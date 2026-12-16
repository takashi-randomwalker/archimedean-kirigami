"""Rearrange the Fig.3 panels of 孔.pptx into Table 3 order (4 columns x 5 rows).
Row 1: No.1-3 (Types A/D), row 2: No.4-6 (B), rows 3-5: No.7-17 (C)."""
import sys
from pptx import Presentation

src, dst = sys.argv[1], sys.argv[2]
LABEL_DY = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # EMU; labels overlap photos after the pptx round trip
prs = Presentation(src)
shapes = list(prs.slides[0].shapes)
pics = [s for s in shapes if s.shape_type == 13]
boxes = [s for s in shapes if s.has_text_frame]

xs = sorted({round(p.left / 1e5) for p in pics})
cols = []
for p in sorted(pics, key=lambda p: p.left):
    if not cols or p.left - cols[-1] > 5e5:
        cols.append(p.left)
rows = []
for p in sorted(pics, key=lambda p: p.top):
    if not rows or p.top - rows[-1] > 5e5:
        rows.append(p.top)
assert len(cols) == 4 and len(rows) == 5, (cols, rows)
dx = (cols[-1] - cols[0]) / 3
dy = (rows[-1] - rows[0]) / 4
W = pics[0].width
DY = int(sys.argv[4]) if len(sys.argv) > 4 else dy   # new row pitch (EMU)


def cell(x, y):
    c = min(range(4), key=lambda i: abs(cols[i] - x))
    r = max(i for i in range(5) if rows[i] <= y + 2e5)
    return r, c


# current position (row, col) -> structure number in Table 3 (from 孔4.pdf)
CUR = {(0, 0): 1, (0, 1): 4, (0, 2): 2, (0, 3): 10,
       (1, 0): 8, (1, 1): 5, (1, 2): 3, (1, 3): 6,
       (2, 0): 9, (2, 1): 13, (2, 2): 14, (2, 3): 15,
       (3, 0): 11, (3, 1): 12, (3, 2): 16, (3, 3): 7,
       (4, 0): 17}
NEW = {}
for n in (1, 2, 3):
    NEW[n] = (0, n - 1)
for n in (4, 5, 6):
    NEW[n] = (1, n - 4)
for i, n in enumerate(range(7, 18)):
    NEW[n] = (2 + i // 4, i % 4)

groups = {}
for p in pics:
    groups.setdefault(cell(p.left, p.top), []).append(p)
for b in boxes:
    groups.setdefault(cell(b.left + b.width / 2 - W / 2, b.top - W), []).append(b)
assert sorted(groups) == sorted(CUR), sorted(groups)
for k, g in groups.items():
    assert sum(s.shape_type == 13 for s in g) == 1, (k, [s.name for s in g])

for k, g in groups.items():
    r, c = NEW[CUR[k]]
    ox = round(cols[0] + c * dx - cols[k[1]])
    oy = round(rows[0] + r * DY - rows[k[0]])
    for s in g:
        s.left += ox
        s.top += oy + (LABEL_DY if s.has_text_frame else 0)
    print(f"No.{CUR[k]:2d}: {k} -> {(r, c)}  shapes={len(g)}")
prs.slide_height = int(rows[0] + 4 * DY + 2.2e6)
prs.save(dst)
print("saved", dst)
