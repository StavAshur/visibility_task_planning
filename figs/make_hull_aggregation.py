"""Generate an Ipe figure (input to figs/hull_aggregation.pdf) illustrating
obstacle aggregation for manipulator motion planning, after "Motion Planning
using Hierarchical Aggregation of Workspace Obstacles" (Ghosh et al., IROS
2016): clusters of clutter are replaced by their convex hulls, so the planner
sees fewer, convex obstacles.

Side (cross-section) view: a fixed-base arm on a pedestal reaches under a wall
shelf to grasp a target object on a counter, between two groups of clutter.
The planned motion is drawn as faded intermediate arm poses plus the
end-effector path. One Ipe page, two views over shared layers:
    view 1 = scene + objects            (the cluttered workspace)
    view 2 = scene + faint + hulls      (clusters replaced by convex hulls;
                                         the original objects shown faintly)
`ipetoipe -pdf` exports each view as its own PDF page.

Usage (from the package root; needs numpy + matplotlib, no LaTeX):
    python3 figs/make_hull_aggregation.py /tmp/hull_aggregation.ipe
    ipetoipe -pdf /tmp/hull_aggregation.ipe figs/hull_aggregation.pdf
Asserts that every drawn arm pose is collision-free against both the original
objects and the hulls (and the furniture), so a bad edit fails loudly."""
import math, sys
import numpy as np
from matplotlib.path import Path as MPath

W, H = 520, 410
out = []
def col(c): return "%.3f %.3f %.3f" % c
def mix(c, w): return tuple(a + (1 - a)*w for a in c)          # blend toward white

def emit(layer, body, **a):
    a = " ".join('%s="%s"' % (k.replace("_", "-"), v) for k, v in a.items())
    out.append('<path layer="%s" %s>\n%s</path>' % (layer, a, body))

def poly_body(pts, closed=True):
    s = "%g %g m\n" % tuple(pts[0]) + "".join("%g %g l\n" % tuple(p) for p in pts[1:])
    return s + ("h\n" if closed else "")

def poly(layer, pts, closed=True, **a): emit(layer, poly_body(pts, closed), **a)
def circle(layer, c, r, **a): emit(layer, "%g 0 0 %g %g %g e\n" % (r, r, c[0], c[1]), **a)
def rect(x0, y0, x1, y1): return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

# ---------------- palette ----------------
WALL_C, FLOOR_C = (.90, .89, .87), (.80, .79, .77)
WOOD, WOOD_S = (.80, .68, .52), (.50, .40, .28)
INK = (.13, .13, .13)
TARGET = (.835, .369, 0)
HULL = (.42, .33, .65)
OBJ_COLORS = [(.55, .65, .78), (.62, .74, .62), (.80, .72, .55), (.72, .62, .75), (.66, .70, .73)]
LINK, JOINT = (.84, .85, .87), (.25, .45, .70)

# ---------------- workspace ----------------
FLOOR = 30
WALL_X = 496                       # wall the counter and shelf are fixed to
COUNTER = 130                      # counter top
SHELF0, SHELF1 = 290, 298          # wall shelf board (bottom, top)
furniture = [rect(230, FLOOR, WALL_X, COUNTER),        # counter cabinet
             rect(230, SHELF0, WALL_X, SHELF1),        # wall shelf
             rect(WALL_X, FLOOR, W, H)]                # wall

def bottle(x0, w, hb, nw, top, base=COUNTER):
    """Non-convex bottle silhouette: body, sloped shoulder, neck."""
    cx = x0 + w/2
    return [(x0, base), (x0 + w, base), (x0 + w, base + hb), (cx + nw/2, base + hb + 6),
            (cx + nw/2, top), (cx - nw/2, top), (cx - nw/2, base + hb + 6), (x0, base + hb)]

def vase(cx, base, top):
    return [(cx - 7, base), (cx + 7, base), (cx + 11, base + 18), (cx + 8, base + 30), (cx + 4, top - 8),
            (cx + 6, top), (cx - 6, top), (cx - 4, top - 8), (cx - 8, base + 30), (cx - 11, base + 18)]

# clusters of clutter (each becomes one convex hull in view 2)
clusters = [
    [rect(240, COUNTER, 268, 180),                      # left of the target: box, bottle, can
     bottle(276, 18, 40, 8, 188),
     rect(300, COUNTER, 320, 160)],
    [rect(392, COUNTER, 428, 168),                      # right of the target: box, bottle, low box
     bottle(436, 16, 52, 8, 202),
     rect(458, COUNTER, 482, 152)],
    [rect(246, SHELF1, 257, 340), rect(259, SHELF1, 268, 334),   # on the shelf: books, box
     rect(270, SHELF1, 281, 345), rect(300, SHELF1, 345, 322)],
    [vase(430, SHELF1, 352)],                           # on the shelf: a lone non-convex vase
]
TARGET_POLY = rect(345, COUNTER, 367, 178)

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

# ---------------- arm ----------------
SHOULDER = (70, 120)
L1, L2 = 165, 170                  # upper arm, forearm
R_LINK = 6                         # link half thickness
# gripper (pointing down) relative to the wrist W: wrist link of 14, palm bar,
# fingers 38 long whose inner faces are 12 from the axis (the target is 22 wide)
WRIST_LEN, PALM_T, FING_L, FING_IN, FING_OUT = 14, 4, 38, 12, 17

def ik(w):
    """Elbow-up planar IK: returns the elbow position for wrist position w."""
    dx, dy = w[0] - SHOULDER[0], w[1] - SHOULDER[1]
    d = math.hypot(dx, dy)
    assert d <= L1 + L2, ("wrist out of reach", w)
    a = math.acos((L1*L1 + d*d - L2*L2) / (2*L1*d))
    th = math.atan2(dy, dx) + a
    return (SHOULDER[0] + L1*math.cos(th), SHOULDER[1] + L1*math.sin(th))

def gripper_polys(w):
    py = w[1] - WRIST_LEN
    palm = rect(w[0] - FING_OUT, py - PALM_T, w[0] + FING_OUT, py)
    f1 = rect(w[0] - FING_OUT, py - PALM_T - FING_L, w[0] - FING_IN, py - PALM_T)
    f2 = rect(w[0] + FING_IN, py - PALM_T - FING_L, w[0] + FING_OUT, py - PALM_T)
    return palm, f1, f2

# wrist waypoints of the planned motion: start outside, slide in above the left
# clutter and under the shelf, stop above the target, descend to grasp
WAYPOINTS = [(215, 268), (290, 250), (356, 250), (356, 206)]

# ---------------- collision checking (fail loud) ----------------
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

def check_pose(w, obstacles, what):
    e = ik(w)
    capsules = [(SHOULDER, e, R_LINK), (e, w, R_LINK), (w, (w[0], w[1] - WRIST_LEN), 4)]
    for a, b, r in capsules:
        for p in seg_pts(a, b):
            for P in obstacles:
                assert dist_to_poly(p, P) > r, ("arm link hits an obstacle", what, w, p)
    for G in gripper_polys(w):
        edge = [q for i in range(4) for q in seg_pts(G[i-1], G[i], 0.5)]
        for P in obstacles:
            assert all(dist_to_poly(q, P) > 0 for q in edge), ("gripper hits an obstacle", what, w)
            assert all(dist_to_poly(v, G) > 0 for v in P), ("obstacle pokes into gripper", what, w)

objects = [o for cl in clusters for o in cl]
for w in WAYPOINTS:
    check_pose(w, furniture[:2] + objects + [TARGET_POLY], "objects")
    check_pose(w, furniture[:2] + hulls + [TARGET_POLY], "hulls")

# ---------------- draw ----------------
emit("scene", poly_body(rect(0, FLOOR, WALL_X, H)), fill=col((.985, .98, .97)))
emit("scene", poly_body(rect(0, 12, W, FLOOR)), fill=col(FLOOR_C))
emit("scene", poly_body([(0, FLOOR), (W, FLOOR)], False), stroke=col(INK), pen="1.2")
emit("scene", poly_body(rect(WALL_X, FLOOR, W, H)), fill=col(WALL_C), stroke=col(INK), pen="1")
for x in range(WALL_X + 4, W, 8):                   # wall hatching
    emit("scene", poly_body([(x, FLOOR + 2), (min(W, x + 20), FLOOR + 22)], False), stroke=col((.6, .6, .6)), pen="0.4")
# counter cabinet with a door outline, and the wall shelf with a bracket
emit("scene", poly_body(rect(230, FLOOR, WALL_X, COUNTER - 8)), fill=col(mix(WOOD, .35)), stroke=col(WOOD_S), pen="0.9")
emit("scene", poly_body(rect(240, FLOOR + 10, 480, COUNTER - 18)), stroke=col(WOOD_S), pen="0.6")
emit("scene", poly_body(rect(226, COUNTER - 8, WALL_X, COUNTER)), fill=col(WOOD), stroke=col(WOOD_S), pen="0.9")
emit("scene", poly_body(rect(226, SHELF0, WALL_X, SHELF1)), fill=col(WOOD), stroke=col(WOOD_S), pen="0.9")
emit("scene", poly_body([(WALL_X, SHELF0), (WALL_X - 30, SHELF0), (WALL_X, SHELF0 - 30)]), fill=col(WOOD_S))

# view 2 underlay: original objects, faint and dashed; then the hulls
for i, o in enumerate(objects):
    emit("faint", poly_body(o), fill=col(mix(OBJ_COLORS[i % 5], .55)), stroke=col((.45, .45, .45)), pen="0.5", dash="[2 1.5] 0")
for h in hulls:
    emit("hulls", poly_body(h), fill=col(HULL), opacity="hull")
    emit("hulls", poly_body(h), stroke=col(HULL), pen="1.6", join="1")
# view 1: the objects themselves
for i, o in enumerate(objects):
    emit("objects", poly_body(o), fill=col(OBJ_COLORS[i % 5]), stroke=col(INK), pen="0.7")

# the target (both views): a jar with a lid
emit("scene", poly_body(TARGET_POLY), fill=col(TARGET), stroke=col(INK), pen="0.9")
emit("scene", poly_body(rect(343, 172, 369, 178)), fill=col((.55, .22, 0)), stroke=col(INK), pen="0.6")

# robot pedestal
emit("scene", poly_body(rect(38, FLOOR, 102, FLOOR + 8)), fill=col((.35, .35, .38)), stroke=col(INK), pen="0.8")
emit("scene", poly_body(rect(54, FLOOR + 8, 86, SHOULDER[1] - 8)), fill=col((.55, .56, .60)), stroke=col(INK), pen="0.8")

def draw_arm(w, ghost):
    e = ik(w)
    out_c, in_c = ((.70, .71, .74), (.95, .95, .96)) if ghost else (INK, LINK)
    jfill = mix(JOINT, .7) if ghost else JOINT
    gfill = (.80, .80, .82) if ghost else (.22, .22, .24)
    for a, b in ((SHOULDER, e), (e, w)):
        emit("scene", poly_body([a, b], False), stroke=col(out_c), pen=str(2*R_LINK + 2.4), cap="1")
        emit("scene", poly_body([a, b], False), stroke=col(in_c), pen=str(2*R_LINK), cap="1")
    emit("scene", poly_body([w, (w[0], w[1] - WRIST_LEN)], False), stroke=col(out_c), pen="8", cap="0")
    for G in gripper_polys(w):
        emit("scene", poly_body(G), fill=col(gfill), stroke=col(out_c), pen="0.6")
    for j, r in ((SHOULDER, 10), (e, 8.5), (w, 7)):
        circle("scene", j, r, fill=col(jfill), stroke=col(out_c), pen="0.9")
        circle("scene", j, r*0.4, fill=col(in_c), stroke=col(out_c), pen="0.5")

for w in WAYPOINTS[:-1]:
    draw_arm(w, ghost=True)
draw_arm(WAYPOINTS[-1], ghost=False)
# end-effector path (between the fingertips), drawn on top of the arms
tips = [(w[0], w[1] - WRIST_LEN - PALM_T - FING_L + 6) for w in WAYPOINTS]
emit("scene", poly_body(tips, False), stroke=col((1, 1, 1)), pen="4.2", join="1", cap="1")
emit("scene", poly_body(tips, False), stroke=col(TARGET), pen="1.8", dash="[4 2.5] 0",
     arrow="normal/normal", join="1")
for p in tips[:-1]:
    circle("scene", p, 2.6, fill=col(TARGET), stroke=col((1, 1, 1)), pen="0.8")

# ---------------- write ipe xml ----------------
basic = open("/usr/share/ipe/7.2.29/styles/basic.isy").read()
basic = basic[basic.index("<ipestyle"):]
style = ('<ipestyle name="fig">\n<layout paper="%d %d" origin="0 0" frame="%d %d"/>\n'
         '<opacity name="hull" value="0.30"/>\n</ipestyle>\n' % (W, H, W, H))
doc = ('<?xml version="1.0"?>\n<!DOCTYPE ipe SYSTEM "ipe.dtd">\n<ipe version="70218" creator="make_hull_aggregation.py">\n'
       + basic + style + '<page>\n'
       + '<layer name="scene"/>\n<layer name="objects"/>\n<layer name="faint"/>\n<layer name="hulls"/>\n'
       + '<view layers="scene objects" active="objects"/>\n'
       + '<view layers="scene faint hulls" active="hulls"/>\n'
       + "\n".join(out) + '\n</page>\n</ipe>\n')
open(sys.argv[1], "w").write(doc)
