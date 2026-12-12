"""Count 3-cycles in the tile-adjacency graphs of the eleven Archimedean tilings.

Each tiling is grown from its vertex configuration (unit edge length):
polygons are placed around vertices so that every vertex within radius R
carries the prescribed cyclic sequence of polygons (rotations and reflections
allowed).  Forced placements are applied first; if a vertex admits several
completions, the search branches (depth-first, with backtracking).  New
polygons are rejected if they overlap an existing polygon.

The resulting patch is then checked (every vertex within R is complete and
has the prescribed configuration; every edge between two interior vertices is
shared by exactly two tiles), and the 3-cycles of the tile-adjacency graph are
enumerated and classified as
  (i)  three tiles with a common vertex, or
  (ii) three tiles with no common point (they enclose a bounded region).

The enumeration is exhaustive: by periodicity every 3-cycle is a translate
of one containing a tile near the origin, and the three tiles of a 3-cycle
are pairwise adjacent, so they lie within about twice the largest tile
diameter (2 x 3.86 for the dodecagon) of each other.  The inner radius
r_in = R - 2.5 (9.5 for R = 12) therefore covers several unit cells of
every tiling together with all 3-cycles through them.
Pure Python, no third-party packages.
"""
import math
import sys

TOL = 1e-7
TWO_PI = 2 * math.pi


def key(p):
    return (round(p[0] * 1e6), round(p[1] * 1e6))


def interior(n):
    return math.pi - TWO_PI / n


def make_polygon(v, a, n):
    """Regular unit n-gon with vertex v, first edge along angle a, CCW."""
    pts = [v]
    x, y = v
    ang = a
    for _ in range(n - 1):
        x, y = x + math.cos(ang), y + math.sin(ang)
        pts.append((x, y))
        ang += TWO_PI / n
    return pts


def poly_key(pts):
    return frozenset(key(p) for p in pts)


def centroid(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def circumradius(n):
    return 1 / (2 * math.sin(math.pi / n))


def overlap(P, Q):
    """True if convex polygons P, Q (CCW) overlap with positive area (SAT)."""
    for poly in (P, Q):
        m = len(poly)
        for i in range(m):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % m]
            nx, ny = y2 - y1, x1 - x2  # outward normal for CCW polygon
            pp = [px * nx + py * ny for px, py in P]
            qq = [qx * nx + qy * ny for qx, qy in Q]
            if max(pp) <= min(qq) + 1e-6 or max(qq) <= min(pp) + 1e-6:
                return False
    return True


def angmod(a):
    a = math.fmod(a, TWO_PI)
    return a + TWO_PI if a < 0 else a


def angeq(a, b):
    d = abs(angmod(a) - angmod(b))
    return d < 1e-6 or abs(d - TWO_PI) < 1e-6


class Patch:
    def __init__(self):
        self.polys = {}      # pkey -> list of points (CCW)
        self.at = {}         # vertex key -> set of pkeys
        self.coord = {}      # vertex key -> point

    def copy(self):
        c = Patch()
        c.polys = dict(self.polys)
        c.at = {k: set(v) for k, v in self.at.items()}
        c.coord = dict(self.coord)
        return c

    def add(self, pts):
        pk = poly_key(pts)
        if pk in self.polys:
            return
        self.polys[pk] = pts
        for p in pts:
            k = key(p)
            self.at.setdefault(k, set()).add(pk)
            self.coord.setdefault(k, p)

    def sectors(self, vk):
        """(start angle, n) of every polygon at vertex vk."""
        v = self.coord[vk]
        out = []
        for pk in self.at.get(vk, ()):
            pts = self.polys[pk]
            i = [key(p) for p in pts].index(vk)
            nxt = pts[(i + 1) % len(pts)]
            out.append((math.atan2(nxt[1] - v[1], nxt[0] - v[0]), len(pts)))
        return out

    def nearby(self, c, r):
        for pk, pts in self.polys.items():
            cc = centroid(pts)
            if math.hypot(cc[0] - c[0], cc[1] - c[1]) < r + circumradius(len(pts)) - 1e-9:
                yield pts


def sequences(config):
    k = len(config)
    seqs = set()
    for s in (list(config), list(reversed(config))):
        for r in range(k):
            seqs.add(tuple(s[r:] + s[:r]))
    return seqs


def candidates(patch, vk, config):
    """All admissible completions of vertex vk: list of lists of new polygons."""
    v = patch.coord[vk]
    secs = patch.sectors(vk)
    if not secs:
        return [[]]
    a0, n0 = secs[0]
    found = {}
    for seq in sequences(config):
        if seq[0] != n0:
            continue
        starts = []
        a = a0
        for n in seq:
            starts.append((a, n))
            a += interior(n)
        # every existing polygon must coincide with a slot
        ok = all(any(angeq(sa, a) and sn == n for a, n in starts) for sa, sn in secs)
        if not ok:
            continue
        new = []
        for a, n in starts:
            if any(angeq(sa, a) and sn == n for sa, sn in secs):
                continue
            new.append(make_polygon(v, a, n))
        # reject overlaps with existing polygons
        bad = False
        for P in new:
            c = centroid(P)
            for Q in patch.nearby(c, circumradius(len(P))):
                if overlap(P, Q):
                    bad = True
                    break
            if bad:
                break
        if bad:
            continue
        found[frozenset(poly_key(P) for P in new)] = new
    return list(found.values())


def complete(patch, vk):
    return abs(sum(interior(n) for _, n in patch.sectors(vk)) - TWO_PI) < 1e-6


def grow(patch, config, R, depth=0):
    while True:
        pending = [vk for vk, p in patch.coord.items()
                   if math.hypot(*p) <= R and not complete(patch, vk)]
        if not pending:
            return patch
        pending.sort(key=lambda vk: math.hypot(*patch.coord[vk]))
        progressed = False
        best = None
        for vk in pending:
            cands = candidates(patch, vk, config)
            if not cands:
                return None
            if len(cands) == 1:
                for P in cands[0]:
                    patch.add(P)
                progressed = True
                break
            if best is None or len(cands) < len(best[1]):
                best = (vk, cands)
        if progressed:
            continue
        vk, cands = best
        for c in cands:
            trial = patch.copy()
            for P in c:
                trial.add(P)
            res = grow(trial, config, R, depth + 1)
            if res is not None:
                return res
        return None


def build(config, R):
    patch = Patch()
    v = (0.0, 0.0)
    patch.coord[key(v)] = v
    a = 0.0
    for n in config:
        patch.add(make_polygon(v, a, n))
        a += interior(n)
    return grow(patch, config, R)


def analyse(config, R=7.0, r_in=None):
    if r_in is None:
        r_in = R - 2.5
    patch = build(config, R)
    if patch is None:
        return None
    # --- validation -------------------------------------------------------
    target = sequences(config)
    nvert = 0
    for vk, p in patch.coord.items():
        if math.hypot(*p) > R:
            continue
        secs = sorted(patch.sectors(vk))
        seq = tuple(n for _, n in secs)
        rots = {seq[r:] + seq[:r] for r in range(len(seq))}
        assert complete(patch, vk), ("incomplete vertex", config, p)
        assert rots & target, ("wrong vertex configuration", config, p, seq)
        nvert += 1
    edges = {}
    for pk, pts in patch.polys.items():
        m = len(pts)
        for i in range(m):
            e = frozenset((key(pts[i]), key(pts[(i + 1) % m])))
            edges.setdefault(e, []).append(pk)
    for e, owners in edges.items():
        assert len(owners) <= 2, ("edge in >2 tiles", config)
        if all(math.hypot(*patch.coord[k]) <= R for k in e):
            assert len(owners) == 2, ("interior edge not shared", config)
    # --- tile-adjacency graph --------------------------------------------
    adj = {pk: set() for pk in patch.polys}
    for e, owners in edges.items():
        if len(owners) == 2:
            a, b = owners
            adj[a].add(b)
            adj[b].add(a)
    inner = {pk for pk, pts in patch.polys.items()
             if math.hypot(*centroid(pts)) <= r_in}
    tri_i, tri_ii, region_ok = 0, 0, True
    seen = set()
    for a in inner:
        for b in adj[a]:
            for c in adj[a] & adj[b]:
                t = frozenset((a, b, c))
                if t in seen or not t <= inner:
                    continue
                seen.add(t)
                if a & b & c:            # common vertex
                    tri_i += 1
                else:
                    tri_ii += 1
                    # the enclosed region must be exactly one triangular tile
                    regions = [pk for pk in adj[a] & adj[b] & adj[c]
                             if len(patch.polys[pk]) == 3]
                    if len(regions) != 1:
                        region_ok = False
    # bipartiteness of the induced graph on inner tiles
    colour, bip = {}, True
    for s in inner:
        if s in colour:
            continue
        colour[s] = 0
        stack = [s]
        while stack:
            x = stack.pop()
            for y in adj[x] & inner:
                if y not in colour:
                    colour[y] = 1 - colour[x]
                    stack.append(y)
                elif colour[y] == colour[x]:
                    bip = False
    return dict(tiles=len(inner), vertices=nvert, cyc_i=tri_i, cyc_ii=tri_ii,
                region_is_triangle=region_ok, bipartite=bip)


TILINGS = [
    (3, 3, 3, 3, 3, 3), (4, 4, 4, 4), (6, 6, 6),
    (3, 6, 3, 6), (3, 4, 6, 4),
    (3, 3, 3, 3, 6), (3, 3, 3, 4, 4), (3, 3, 4, 3, 4),
    (3, 12, 12), (4, 6, 12), (4, 8, 8),
]

if __name__ == "__main__":
    R = float(sys.argv[1]) if len(sys.argv) > 1 else 7.0
    print(f"{'tiling':<16}{'k':>2}{'tiles':>7}{'verts':>7}"
          f"{'3cyc(i)':>9}{'3cyc(ii)':>9}{'bipartite':>10}")
    for cfg in TILINGS:
        r = analyse(cfg, R)
        name = "(" + ",".join(map(str, cfg)) + ")"
        if r is None:
            print(f"{name:<16} FAILED")
            continue
        extra = "" if r["region_is_triangle"] else "  enclosed region not a single triangle!"
        print(f"{name:<16}{len(cfg):>2}{r['tiles']:>7}{r['vertices']:>7}"
              f"{r['cyc_i']:>9}{r['cyc_ii']:>9}{str(r['bipartite']):>10}{extra}")
