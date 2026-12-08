"""Generate an Ipe figure (input to figs/mobile_hull_aggregation.pdf): the
obstacle-aggregation idea of "Motion Planning using Hierarchical Aggregation of
Workspace Obstacles" (Ghosh et al., IROS 2016) for a mobile manipulator, seen
from above. The robot (wheeled base + two-link arm + parallel gripper, the
same glyph as in vistsp_goal.pdf) must drive past floor clutter to a table and
grasp a target that is closely surrounded by the objects on it. Clusters of
floor clutter and of table objects are replaced by their convex hulls, giving
fewer, convex obstacles; a second level of the hierarchy (hulls of hulls, in
teal) merges clusters further where the coarser model still leaves the task
solvable -- along the far wall and on the far side of the table, never next to
the target, whose surroundings stay at the finer level.

The panel is wide and short, so the two pages can be stacked in a paper.

Only two configurations are drawn: the start (solid) and the goal, with the
target grasped (see-through). No path. One Ipe page, two views over shared
layers:
    view 1 = scene + objects            (the cluttered workspace)
    view 2 = scene + faint + hulls      (clusters replaced by convex hulls, plus
                                         the second-level hulls; the original
                                         objects shown faintly)
`ipetoipe -pdf` exports each view as its own PDF page.

Usage (from the package root; needs numpy + matplotlib, no LaTeX):
    python3 figs/make_mobile_hull_aggregation.py /tmp/mobile_hull_aggregation.ipe
    ipetoipe -pdf /tmp/mobile_hull_aggregation.ipe figs/mobile_hull_aggregation.pdf
Asserts, for each of the three obstacle models (objects, first-level hulls,
second-level hierarchy), that both configurations are collision-free, that the
base can still drive from start to goal, and that no obstacle covers the
target, so a bad edit fails loudly."""
import math, sys
import numpy as np
from matplotlib.path import Path as MPath

W, H = 600, 230
out = []
def col(c): return "%.3f %.3f %.3f" % c
def mix(c, w): return tuple(a + (1 - a)*w for a in c)          # blend toward white

def emit(layer, body, **a):
    a = " ".join('%s="%s"' % (k.replace("_", "-"), v) for k, v in a.items())
    out.append('<path layer="%s" %s>\n%s</path>' % (layer, a, body))

def poly_body(pts, closed=True):
    s = "%g %g m\n" % tuple(pts[0]) + "".join("%g %g l\n" % tuple(p) for p in pts[1:])
    return s + ("h\n" if closed else "")

def circle(layer, c, r, **a): emit(layer, "%g 0 0 %g %g %g e\n" % (r, r, c[0], c[1]), **a)
def rect(x0, y0, x1, y1): return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
def disk(cx, cy, r, n=28): return [(cx + r*math.cos(2*math.pi*k/n), cy + r*math.sin(2*math.pi*k/n)) for k in range(n)]

def rot(p, c, th):
    x, y = p[0] - c[0], p[1] - c[1]
    return (c[0] + x*math.cos(th) - y*math.sin(th), c[1] + x*math.sin(th) + y*math.cos(th))

def rect_pts(c, w, h, th):
    return [rot((c[0]+dx, c[1]+dy), c, th) for dx, dy in [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]]

# ---------------- palette ----------------
FLOOR_C, WALL = (.975, .965, .945), (.13, .13, .13)
WOOD, WOOD_S = (.82, .70, .54), (.50, .40, .28)
INK = (.13, .13, .13)
TARGET = (.835, .369, 0)
HULL, HULL2 = (.42, .33, .65), (0, .55, .50)        # first / second hierarchy level
OBJ_COLORS = [(.55, .65, .78), (.62, .74, .62), (.80, .72, .55), (.72, .62, .75), (.66, .70, .73)]

# ---------------- room, table, clutter ----------------
RX0, RY0, RX1, RY1 = 10, 10, 590, 220          # room interior
TABLE = rect(455, 25, 580, 205)
TARGET_C, TARGET_R = (482, 115), 6

def chair(x, y, back_below):
    """Top view of a chair: a 22x22 seat plus a wider 26x5 backrest, below or
    above the seat (a non-convex outline)."""
    if back_below:
        return [(x - 2, y), (x + 24, y), (x + 24, y + 5), (x + 22, y + 5), (x + 22, y + 27),
                (x, y + 27), (x, y + 5), (x - 2, y + 5)]
    return [(x, y), (x + 22, y), (x + 22, y + 22), (x + 24, y + 22), (x + 24, y + 27),
            (x - 2, y + 27), (x - 2, y + 22), (x, y + 22)]

# floor clutter laid out as a slalom: the middle cluster sits where the wall
# clusters leave a gap, so the base must pass above or below it
floor_clusters = [
    [chair(105, 183, False), chair(140, 188, False), disk(186, 199, 11)],            # F0 top wall: chairs + plant
    [rect(95, 16, 133, 48), rect(140, 16, 162, 54), disk(186, 30, 10)],              # F1 bottom wall: boxes + bin
    [rect(232, 92, 272, 128), disk(287, 138, 8)],                                    # F2 middle: coffee table + stool
    [chair(292, 185, False), rect(322, 180, 360, 214), disk(378, 196, 10)],          # F3 top wall: chair, box, plant
    [chair(322, 16, True), rect(355, 16, 378, 48), disk(395, 34, 9)],                # F4 bottom wall: chair, box, pot
    [rect(110, 118, 140, 150), disk(156, 146, 7)],                                   # F5 near the start: crate + stool
    [rect(372, 148, 394, 168), disk(408, 168, 9)],                                   # F6 near the table: box + bin
]
# table objects packed around the target (bottle above, can below, box behind),
# each a few points clear of the closed gripper, plus more objects further away
table_clusters = [
    [disk(480, 134, 5), rect(466, 158, 490, 182)],                                   # T0 above: bottle, box
    [disk(482, 96, 5), disk(470, 60, 6), disk(512, 70, 14), rect(540, 35, 570, 62)], # T1 below: can, bottle, plate, box
    [rect(494, 104, 512, 126),                                                       # T2 behind: box, L-shaped tray
     [(520, 98), (565, 98), (565, 132), (552, 132), (552, 111), (520, 111)]],
    [rect(500, 140, 532, 166), disk(550, 182, 8), disk(565, 152, 6)],                # T3 far corner: book, mug, can
]
clusters = floor_clusters + table_clusters
NF = len(floor_clusters)
# second hierarchy level: groups of first-level clusters (indices into `clusters`)
LEVEL2 = [(0, 3),            # the two top-wall floor clusters
          (NF + 0, NF + 3)]  # the table clusters above and beyond the target

def convex_hull(pts):
    """Andrew's monotone chain; returns the hull counter-clockwise."""
    pts = sorted(set(pts))
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0]-h[-2][0])*(p[1]-h[-2][1]) - (h[-1][1]-h[-2][1])*(p[0]-h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, hi = half(pts), half(reversed(pts))
    return lo[:-1] + hi[:-1]

hulls = [convex_hull([p for o in cl for p in o]) for cl in clusters]
hulls2 = [convex_hull([p for i in grp for p in hulls[i]]) for grp in LEVEL2]
merged = {i for grp in LEVEL2 for i in grp}

# ---------------- robot ----------------
BASE_L, BASE_W = 40, 28
BASE_R = math.hypot(BASE_L, BASE_W) / 2           # circumradius, for the drivability check
# gripper along the approach axis, measured from the wrist W: palm at s in
# [4, 7], fingers s in [7, 21], finger inner/outer faces at 7.5/10 off-axis
PALM0, PALM1, FING1, FING_IN, FING_OUT = 4, 7, 21, 7.5, 10

START = dict(base=(48, 115), th=0.0, wrist=(62, 115), bend=0.75)     # arm tucked over the base
GOAL = dict(base=(430, 115), th=0.0, wrist=(TARGET_C[0] - 15, TARGET_C[1]), bend=0.32)

def arm_points(cfg):
    """Shoulder, elbow and wrist of a configuration (elbow offset sideways by `bend`)."""
    b, th, w = cfg["base"], cfg["th"], cfg["wrist"]
    sh = rot((b[0] + 4, b[1]), b, th)
    mid = ((sh[0] + w[0])/2, (sh[1] + w[1])/2)
    el = (mid[0] - (w[1] - sh[1])*cfg["bend"], mid[1] + (w[0] - sh[0])*cfg["bend"])
    return sh, el, w

def gripper_polys(cfg):
    """Palm and two fingers, pointing along the shoulder->wrist heading at the goal, along th at start."""
    sh, el, w = arm_points(cfg)
    a = math.atan2(TARGET_C[1] - w[1], TARGET_C[0] - w[0]) if cfg is GOAL else cfg["th"]
    def box(s0, s1, l0, l1):
        return [rot((w[0] + s, w[1] + l), w, a) for s, l in [(s0, l0), (s1, l0), (s1, l1), (s0, l1)]]
    return a, [box(PALM0, PALM1, -FING_OUT, FING_OUT), box(PALM1, FING1, FING_IN, FING_OUT),
               box(PALM1, FING1, -FING_OUT, -FING_IN)]

# ---------------- checks (fail loud) ----------------
def seg_pts(a, b, step=1.0):
    n = max(2, int(math.dist(a, b) / step) + 1)
    return [(a[0] + (b[0]-a[0])*k/(n-1), a[1] + (b[1]-a[1])*k/(n-1)) for k in range(n)]

def dist_to_poly(p, P):
    best = 1e9
    for i in range(len(P)):
        a, b = P[i-1], P[i]
        vx, vy = b[0]-a[0], b[1]-a[1]
        t = max(0, min(1, ((p[0]-a[0])*vx + (p[1]-a[1])*vy) / (vx*vx + vy*vy)))
        best = min(best, math.hypot(p[0] - a[0] - t*vx, p[1] - a[1] - t*vy))
    return -best if MPath(P).contains_point(p) else best

def polys_overlap(A, B):
    edge = [q for i in range(len(A)) for q in seg_pts(A[i-1], A[i], 0.5)]
    return any(dist_to_poly(q, B) <= 0 for q in edge) or any(dist_to_poly(v, A) <= 0 for v in B)

def check_config(cfg, floor_obs, table_obs, what):
    base = rect_pts(cfg["base"], BASE_L, BASE_W, cfg["th"])
    for P in floor_obs + [TABLE]:
        assert not polys_overlap(base, P), ("base in collision", what, cfg["base"])
    sh, el, w = arm_points(cfg)
    for a, b in ((sh, el), (el, w)):
        for p in seg_pts(a, b):
            for P in table_obs:
                assert dist_to_poly(p, P) > 2.6, ("arm in collision", what, p)
    for G in gripper_polys(cfg)[1]:
        for P in table_obs + [disk(*TARGET_C, TARGET_R)]:
            assert not polys_overlap(G, P), ("gripper in collision", what)

def drivable(floor_obs, step=2.0):
    """Grid BFS for the base center (a disk of radius BASE_R) from START to GOAL."""
    xs, ys = np.arange(RX0, RX1 + 0.1, step), np.arange(RY0, RY1 + 0.1, step)
    GX, GY = np.meshgrid(xs, ys)
    pts = np.c_[GX.ravel(), GY.ravel()]
    free = (GX > RX0 + BASE_R) & (GX < RX1 - BASE_R) & (GY > RY0 + BASE_R) & (GY < RY1 - BASE_R)
    for P in floor_obs + [TABLE]:
        inside = MPath(P).contains_points(pts).reshape(GX.shape)
        d = np.full(len(pts), 1e9)
        for i in range(len(P)):
            a, b = np.array(P[i-1]), np.array(P[i])
            v = b - a
            t = np.clip(((pts - a) @ v) / (v @ v), 0, 1)
            d = np.minimum(d, np.hypot(*(pts - a - t[:, None]*v).T))
        free &= ~inside & (d.reshape(GX.shape) > BASE_R)
    def cell(p): return (int(round((p[1] - RY0)/step)), int(round((p[0] - RX0)/step)))
    s, g = cell(START["base"]), cell(GOAL["base"])
    assert free[s] and free[g], "start or goal base pose not free for the drivability check"
    seen, stack = {s}, [s]
    while stack:
        i, j = stack.pop()
        if (i, j) == g: return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + di, j + dj)
            if 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n] and n not in seen:
                seen.add(n); stack.append(n)
    return False

floor_objs = [o for cl in floor_clusters for o in cl]
table_objs = [o for cl in table_clusters for o in cl]
# the three obstacle models, each split into (floor, table) obstacles
models = {
    "objects": (floor_objs, table_objs),
    "level-1 hulls": (hulls[:NF], hulls[NF:]),
    "level-2 hierarchy": ([h for i, h in enumerate(hulls[:NF]) if i not in merged]
                          + [h2 for h2, g in zip(hulls2, LEVEL2) if g[0] < NF],
                          [h for i, h in enumerate(hulls) if i >= NF and i not in merged]
                          + [h2 for h2, g in zip(hulls2, LEVEL2) if g[0] >= NF]),
}
for name, (fl, tb) in models.items():
    for cfg in (START, GOAL):
        check_config(cfg, fl, tb, name)
    assert drivable(fl), "base cannot reach the table: " + name
    for P in tb:
        assert dist_to_poly(TARGET_C, P) > TARGET_R, "an obstacle covers the target: " + name

# ---------------- draw ----------------
emit("scene", poly_body(rect(RX0, RY0, RX1, RY1)), fill=col(FLOOR_C))
for x in range(RX0 + 40, RX1, 40):          # floor tiles
    emit("scene", poly_body([(x, RY0), (x, RY1)], False), stroke=col((.91, .90, .87)), pen="0.5")
for y in range(RY0 + 40, RY1, 40):
    emit("scene", poly_body([(RX0, y), (RX1, y)], False), stroke=col((.91, .90, .87)), pen="0.5")
emit("scene", poly_body(rect(RX0, RY0, RX1, RY1)), stroke=col(WALL), pen="6", join="0")
emit("scene", poly_body(TABLE), fill=col(WOOD), stroke=col(WOOD_S), pen="1.1")
emit("scene", poly_body(rect(459, 29, 576, 201)), stroke=col(mix(WOOD_S, .4)), pen="0.5")

objects = floor_objs + table_objs
for i, o in enumerate(objects):             # view 2 underlay: originals, faint and dashed
    emit("faint", poly_body(o), fill=col(mix(OBJ_COLORS[i % 5], .55)), stroke=col((.45, .45, .45)), pen="0.5", dash="[2 1.5] 0")
for h2 in hulls2:                           # view 2: second level under the first
    emit("hulls", poly_body(h2), fill=col(HULL2), opacity="hull2")
    emit("hulls", poly_body(h2), stroke=col(HULL2), pen="2", join="1", dash="[5 2.5] 0")
for h in hulls:
    emit("hulls", poly_body(h), fill=col(HULL), opacity="hull")
    emit("hulls", poly_body(h), stroke=col(HULL), pen="1.6", join="1")
for i, o in enumerate(objects):             # view 1: the objects themselves
    emit("objects", poly_body(o), fill=col(OBJ_COLORS[i % 5]), stroke=col(INK), pen="0.7")

circle("scene", TARGET_C, TARGET_R, fill=col(TARGET), stroke=col(INK), pen="0.9")      # the target cup
circle("scene", TARGET_C, TARGET_R*0.55, fill=col((.55, .22, 0)))

def robot(cfg, ghost):
    """Top-down mobile manipulator: wheeled base, two-link arm, parallel gripper."""
    op = {"opacity": "ghost"} if ghost else {}
    b, th = cfg["base"], cfg["th"]
    for dx in (-12, 12):
        for dy in (-BASE_W/2 - 2, BASE_W/2 + 2):
            emit("scene", poly_body(rect_pts(rot((b[0]+dx, b[1]+dy), b, th), 11, 5, th)), fill=col((.15, .15, .15)), **op)
    emit("scene", poly_body(rect_pts(b, BASE_L, BASE_W, th)), fill=col((.55, .60, .66)), stroke=col(INK), pen="0.8", **op)
    emit("scene", poly_body(rect_pts(rot((b[0] + BASE_L/2 - 2, b[1]), b, th), 3, BASE_W - 4, th)), fill=col((.95, .80, .15)), **op)
    sh, el, w = arm_points(cfg)
    emit("scene", poly_body([sh, el, w], False), stroke=col(INK), pen="5.2", cap="1", join="1", **op)
    emit("scene", poly_body([sh, el, w], False), stroke=col((.20, .45, .75)), pen="3.6", cap="1", join="1", **op)
    a, G = gripper_polys(cfg)
    emit("scene", poly_body([w, rot((w[0] + PALM0, w[1]), w, a)], False), stroke=col(INK), pen="3", **op)
    for g in G:
        emit("scene", poly_body(g), fill=col((.22, .22, .24)), stroke=col(INK), pen="0.5", **op)
    joints = (sh, el, w) if cfg["bend"] else (sh, w)
    for j in joints:
        circle("scene", j, 2.6, fill=col((.85, .85, .85)), stroke=col(INK), pen="0.6", **op)

robot(GOAL, ghost=True)
robot(START, ghost=False)

# ---------------- write ipe xml ----------------
basic = open("/usr/share/ipe/7.2.29/styles/basic.isy").read()
basic = basic[basic.index("<ipestyle"):]
style = ('<ipestyle name="fig">\n<layout paper="%d %d" origin="0 0" frame="%d %d"/>\n'
         '<opacity name="hull" value="0.30"/>\n<opacity name="hull2" value="0.18"/>\n'
         '<opacity name="ghost" value="0.45"/>\n</ipestyle>\n' % (W, H, W, H))
doc = ('<?xml version="1.0"?>\n<!DOCTYPE ipe SYSTEM "ipe.dtd">\n<ipe version="70218" creator="make_mobile_hull_aggregation.py">\n'
       + basic + style + '<page>\n'
       + '<layer name="scene"/>\n<layer name="objects"/>\n<layer name="faint"/>\n<layer name="hulls"/>\n'
       + '<view layers="scene objects" active="objects"/>\n'
       + '<view layers="scene faint hulls" active="hulls"/>\n'
       + "\n".join(out) + '\n</page>\n</ipe>\n')
open(sys.argv[1], "w").write(doc)
