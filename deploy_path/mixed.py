"""R1-3: designs that mix removal in some cells with plain cuts in others.
(a) (4,4,4,4), 2x2 supercell, one square of four removed;
(b) (3,6,3,6), 2x1 supercell, every other hexagon removed."""
import sys
from test_linkage import run, pc
CASES = {
 "a": ("(4,4,4,4) 1/4 squares removed", (4, 4, 4, 4), [[2, 0], [0, 2]],
       lambda T, n, c: tuple(pc(T, c, 4) % 2) == (0, 0)),
 "b": ("(3,6,3,6) 1/2 hexagons removed", (3, 6, 3, 6), [[2, 0], [0, 1]],
       lambda T, n, c: n == 6 and pc(T, c, 6)[0] % 2 == 0),
}
for k in sys.argv[1:] or CASES:
    run(*CASES[k], seeds=(None, 0, 1))
