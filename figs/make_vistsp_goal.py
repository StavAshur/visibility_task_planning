"""Generate an Ipe figure (input to figs/vistsp_goal.pdf) illustrating the VisTSP goal: a mobile manipulator
with an arm-mounted camera touring a floor plan to view clustered targets.
FoV cones are ray-cast against walls/furniture (windows are see-through), and
each cluster's shared visibility region is computed on a grid and contoured.

Usage (from the package root; needs numpy + contourpy, no LaTeX):
    python3 figs/make_vistsp_goal.py /tmp/vistsp_goal.ipe
    ipetoipe -pdf /tmp/vistsp_goal.ipe figs/vistsp_goal.pdf
Asserts that every camera sees its targets, so a bad edit fails loudly."""
import math, sys
import numpy as np
import contourpy
from matplotlib.path import Path as MPath

W, H = 640, 460
out = []
def emit(s): out.append(s)
def col(c): return "%.3f %.3f %.3f" % c
def attrs(d): return " ".join('%s="%s"' % (k.replace("_", "-"), v) for k, v in d.items())

def path(pts, closed=False, **a):
    s = "%g %g m\n" % tuple(pts[0]) + "".join("%g %g l\n" % tuple(p) for p in pts[1:])
    if closed: s += "h\n"
    emit('<path %s>\n%s</path>' % (attrs(a), s))

def circle(c, r, **a):
    emit('<path %s>\n%g 0 0 %g %g %g e\n</path>' % (attrs(a), r, r, c[0], c[1]))

def rot(p, c, th):
    x, y = p[0] - c[0], p[1] - c[1]
    return (c[0] + x*math.cos(th) - y*math.sin(th), c[1] + x*math.sin(th) + y*math.cos(th))

def rect_pts(c, w, h, th):
    return [rot((c[0]+dx, c[1]+dy), c, th) for dx, dy in [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]]

# ---------------- palette (Okabe-Ito) ----------------
BLUE, ORANGE, GREEN = (0, .447, .698), (.902, .624, 0), (0, .62, .451)
PURPLE, VERM, SKY = (.8, .475, .655), (.835, .369, 0), (.337, .706, .914)
FOV = (.941, .894, .259)
FLOOR, CORR = (.975, .965, .945), (.93, .925, .915)
FURN, FURN_S = (.80, .76, .70), (.55, .50, .45)
WALL = (.13, .13, .13)
GLASS = (.55, .78, .95)
TOUR = (.80, .10, .10)

# ---------------- floor plan ----------------
X0, X1, Y0, Y1 = 20, 620, 20, 440
CY0, CY1 = 240, 300          # corridor between the large room (below) and R1/R2 (above)
XM = 300                     # wall between R1 and R2
WT = 5                       # wall thickness
DOOR = 18                    # half door width
WIN = (470, 560)             # window from the corridor into R2 (wall y = CY1)
INNER_DOOR = 380             # doorway between R1 and R2 (wall x = XM), y center

def hwall(y, xa, xb, gaps):
    """Horizontal wall from xa to xb with gaps given as (x_lo, x_hi)."""
    segs, x = [], xa
    for lo, hi in sorted(gaps):
        segs.append(((x, y), (lo, y))); x = hi
    return segs + [((x, y), (xb, y))]

walls = [((X0, Y0), (X1, Y0)), ((X1, Y0), (X1, Y1)), ((X1, Y1), (X0, Y1)), ((X0, Y1), (X0, Y0)),
         ((XM, CY1), (XM, INNER_DOOR - DOOR)), ((XM, INNER_DOOR + DOOR), (XM, Y1))]
walls += hwall(CY1, X0, X1, [(140 - DOOR, 140 + DOOR), WIN])            # R1 door, R2 window
walls += hwall(CY0, X0, X1, [(105 - DOOR, 105 + DOOR), (560 - DOOR, 560 + DOOR)])  # large-room doors

furniture = [(395, 305, 460, 350),   # R2 cabinet: hides the doorway target from the window
             (215, 20, 232, 160),    # large room: shelf 1
             (440, 20, 457, 150),    # large room: shelf 2
             (160, 40, 202, 95),     # large room: table (left)
             (45, 20, 68, 150),      # large room: cabinet along the left wall -> narrow slot
             (20, 175, 72, 210),     # large room: table capping the slot's line of sight
             (480, 100, 520, 140),   # large room: table (right)
             (40, 395, 90, 428)]     # R1 table

def wall_rect(a, b):
    h = WT / 2
    return (min(a[0], b[0]) - h, min(a[1], b[1]) - h, max(a[0], b[0]) + h, max(a[1], b[1]) + h)

blockers = [wall_rect(a, b) for a, b in walls] + furniture    # sight + body obstacles (not the window)
occl = []                                                     # occluding segments
for x0, y0, x1, y1 in blockers:
    occl += [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
SEG = np.array([[a[0], a[1], b[0], b[1]] for a, b in occl])
RANGE = 210                   # camera sensing range

# ---------------- clusters ----------------
# Each cluster: color, targets, camera point, robot base pose.
clusters = [
    # R1 stop: sees two R1 targets and one R2 target through the inner doorway
    dict(c=BLUE,   t=[(250, 430), (255, 309), (370, 385)], cam=(170, 380), base=(140, 350)),
    # corridor stop: sees R2 targets through the window, never entering R2
    dict(c=GREEN,  t=[(490, 395), (560, 430), (610, 360)], cam=(515, 285), base=(480, 264)),
    # large room, right of shelf 2
    dict(c=PURPLE, t=[(610, 40), (610, 140), (520, 30)],   cam=(560, 200), base=(597, 215)),
    # large room, between the shelves
    dict(c=ORANGE, t=[(245, 30), (430, 30), (335, 30)],    cam=(335, 170), base=(368, 200)),
    # large room, left: two targets on the wall inside the narrow slot behind the
    # cabinet. They are visible only from the slot and the small pocket at its
    # mouth (the table above caps the view), where the base cannot fit -- so the
    # base parks outside and the arm reaches in, its elbow bent (negative
    # bend) so the forearm clears the cabinet's top corner.
    dict(c=SKY,    t=[(28, 60), (28, 118)],                cam=(34, 145), base=(102, 165), bend=-0.20),
]
START = (60, 268)

# ---------------- visibility ----------------
def seg_blocked(px, py, qx, qy):
    """Vectorised: does segment p->q (arrays) cross any occluding segment?"""
    px, py, qx, qy = [np.asarray(v, float)[..., None] for v in (px, py, qx, qy)]
    ax, ay, bx, by = SEG.T
    rx, ry, sx, sy = qx - px, qy - py, bx - ax, by - ay
    den = rx*sy - ry*sx
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((ax - px)*sy - (ay - py)*sx) / den
        u = ((ax - px)*ry - (ay - py)*rx) / den
    hit = (den != 0) & (t > 1e-9) & (t < 1 - 1e-9) & (u >= 0) & (u <= 1)
    return hit.any(axis=-1)

def ray_len(c, ang, rng):
    dx, dy = math.cos(ang), math.sin(ang)
    best = rng
    for ax, ay, bx, by in SEG:
        sx, sy = bx - ax, by - ay
        den = dx*sy - dy*sx
        if abs(den) < 1e-12: continue
        t = ((ax - c[0])*sy - (ay - c[1])*sx) / den
        u = ((ax - c[0])*dy - (ay - c[1])*dx) / den
        if 0 < t < best and 0 <= u <= 1: best = t
    return best

def in_blocker(x, y, pad=0.0):
    m = np.zeros_like(x, dtype=bool)
    for x0, y0, x1, y1 in blockers:
        m |= (x > x0 - pad) & (x < x1 + pad) & (y > y0 - pad) & (y < y1 + pad)
    return m

for cl in clusters:   # fail loud if the scene does not support the story
    for t in cl["t"]:
        assert not seg_blocked(*cl["cam"], *t)[()], ("camera cannot see target", cl["cam"], t)
        assert math.dist(cl["cam"], t) <= RANGE, ("target out of range", cl["cam"], t)

GX, GY = np.meshgrid(np.arange(X0, X1 + 0.5, 1.0), np.arange(Y0, Y1 + 0.5, 1.0))

def shared_region(cl):
    """Camera locations that see every target of the cluster within RANGE.
    Returns the (outer, holes) polygon of the component containing cl['cam']."""
    ok = ~in_blocker(GX, GY, pad=1.0)
    for t in cl["t"]:
        ok &= (GX - t[0])**2 + (GY - t[1])**2 <= RANGE**2
        idx = np.nonzero(ok)
        vis = ~seg_blocked(GX[idx], GY[idx], np.full(idx[0].shape, t[0]), np.full(idx[0].shape, t[1]))
        ok[idx] = vis
    gen = contourpy.contour_generator(GX, GY, ok.astype(float), fill_type=contourpy.FillType.OuterOffset)
    pts_list, offs_list = gen.filled(0.5, 1.5)
    for pts, offs in zip(pts_list, offs_list):
        rings = [pts[offs[i]:offs[i+1]] for i in range(len(offs) - 1)]
        if MPath(rings[0]).contains_point(cl["cam"]):
            return rings
    raise RuntimeError("camera not inside its shared visibility region: %s" % (cl["cam"],))

def ring_str(r, step=2):
    r = r[::step] if len(r) > 40 else r
    return "%g %g m\n" % tuple(r[0]) + "".join("%.1f %.1f l\n" % tuple(p) for p in r[1:]) + "h\n"

# ---------------- tour ----------------
# waypoints; True marks a stop (robot pose, no corner rounding)
LANE = 276
tour = [(START, True),
        ((132, LANE), 0), ((132, CY1), 0), (clusters[0]["base"], True), ((148, CY1), 0), ((148, LANE), 0),
        ((440, LANE), 0), (clusters[1]["base"], True),
        ((560, 262), 0), ((560, CY0), 0), (clusters[2]["base"], True),
        (clusters[3]["base"], True), (clusters[4]["base"], True),
        ((105, CY0), 0), (START, True)]

def rounded_path(wps, r=9):
    """Polyline through waypoints with cubic-Bezier rounded corners at non-stops."""
    pts = [p for p, _ in wps]
    s = "%g %g m\n" % pts[0]
    for i in range(1, len(pts) - 1):
        p0, p, p1 = pts[i-1], pts[i], pts[i+1]
        if wps[i][1] is True:
            s += "%g %g l\n" % p; continue
        d0, d1 = math.dist(p0, p), math.dist(p, p1)
        rr = min(r, d0/2, d1/2)
        a = (p[0] + (p0[0]-p[0])*rr/d0, p[1] + (p0[1]-p[1])*rr/d0)
        b = (p[0] + (p1[0]-p[0])*rr/d1, p[1] + (p1[1]-p[1])*rr/d1)
        s += "%g %g l\n%g %g %g %g %g %g c\n" % (a[0], a[1], p[0], p[1], p[0], p[1], b[0], b[1])
    return s + "%g %g l\n" % pts[-1]

def chevron(p, q, color, frac=0.5):
    m = (p[0] + (q[0]-p[0])*frac, p[1] + (q[1]-p[1])*frac); th = math.atan2(q[1]-p[1], q[0]-p[0])
    tri = [rot((m[0]+5, m[1]), m, th), rot((m[0]-4, m[1]+4.5), m, th), rot((m[0]-4, m[1]-4.5), m, th)]
    path(tri, closed=True, fill=col(color), stroke=col(color), pen="0.4")

# ---------------- primitives ----------------
def target(c, color):
    circle(c, 4.6, fill=col(color), stroke=col(WALL), pen="0.8")

def fov_cone(cam, targets):
    """Visible part of the camera FoV wedge (ray-cast), aimed to cover all targets."""
    angs = [math.atan2(t[1]-cam[1], t[0]-cam[0]) for t in targets]
    mid = math.atan2(sum(math.sin(a) for a in angs), sum(math.cos(a) for a in angs))
    half = max(abs((a - mid + math.pi) % (2*math.pi) - math.pi) for a in angs) + math.radians(6)
    rng = max(math.dist(cam, t) for t in targets) + 12
    n = int(math.degrees(2*half) / 0.2)
    poly = [cam]
    for k in range(n + 1):
        a = mid - half + 2*half*k/n
        L = ray_len(cam, a, rng)
        poly.append((cam[0] + L*math.cos(a), cam[1] + L*math.sin(a)))
    path(poly, closed=True, fill=col(FOV), opacity="fov")
    path(poly, closed=True, stroke=col((.78, .66, .08)), pen="0.5")
    return mid

def robot(base, cam, cam_dir, ghost, bend=0.32):
    """Top-down mobile manipulator: wheeled base, two-link arm, camera at the tip."""
    th = math.atan2(cam[1]-base[1], cam[0]-base[0])
    body = (.55, .60, .66) if not ghost else (.72, .76, .80)
    for dx in (-10, 10):
        for dy in (-13.5, 13.5):
            path(rect_pts(rot((base[0]+dx, base[1]+dy), base, th), 10, 4.5, th), closed=True, fill=col((.15, .15, .15)))
    path(rect_pts(base, 34, 24, th), closed=True, fill=col(body), stroke=col(WALL), pen="0.8")
    path(rect_pts(rot((base[0]+15, base[1]), base, th), 3, 20, th), closed=True, fill=col((.95, .80, .15)))
    sh = rot((base[0]+4, base[1]), base, th)
    L = math.dist(sh, cam); mid = ((sh[0]+cam[0])/2, (sh[1]+cam[1])/2)
    el = (mid[0] - (cam[1]-sh[1])*bend, mid[1] + (cam[0]-sh[0])*bend)   # elbow offset
    arm = (.20, .45, .75) if not ghost else (.45, .62, .82)
    path([sh, el, cam], stroke=col(WALL), pen="5.2", cap="1", join="1")
    path([sh, el, cam], stroke=col(arm), pen="3.6", cap="1", join="1")
    for j in (sh, el):
        circle(j, 2.6, fill=col((.85, .85, .85)), stroke=col(WALL), pen="0.6")
    path(rect_pts(rot((cam[0]-2, cam[1]), cam, cam_dir), 8, 6.5, cam_dir), closed=True, fill=col((.12, .12, .12)))
    path(rect_pts(rot((cam[0]+3, cam[1]), cam, cam_dir), 2.5, 4, cam_dir), closed=True, fill=col((.12, .12, .12)))

# ---------------- draw ----------------
path([(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], closed=True, fill=col(FLOOR))
path([(X0, CY0), (X1, CY0), (X1, CY1), (X0, CY1)], closed=True, fill=col(CORR))
for cl in clusters:   # shared visibility regions
    rings = shared_region(cl)
    body = "".join(ring_str(r) for r in rings)
    emit('<path fill="%s" opacity="region" fillrule="eofill">\n%s</path>' % (col(cl["c"]), body))
    emit('<path stroke="%s" pen="0.9" dash="[3 2] 0">\n%s</path>' % (col(cl["c"]), body))
for x0, y0, x1, y1 in furniture:
    path([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, fill=col(FURN), stroke=col(FURN_S), pen="0.8")
for a, b in walls:
    path([a, b], stroke=col(WALL), pen=str(WT), cap="2")
# window: glass pane between the wall stubs
path([(WIN[0], CY1 - WT/2), (WIN[1], CY1 - WT/2), (WIN[1], CY1 + WT/2), (WIN[0], CY1 + WT/2)], closed=True,
     fill=col(GLASS), stroke=col(WALL), pen="0.9")
path([(WIN[0], CY1), (WIN[1], CY1)], stroke=col(WALL), pen="0.6")

emit('<path stroke="%s" pen="2.2" cap="1" join="1" dash="[6 3] 0">\n%s</path>' % (col(TOUR), rounded_path(tour)))
for (p, sp), (q, sq) in zip(tour, tour[1:]):   # direction chevrons on long legs
    if math.dist(p, q) > 55:
        chevron(p, q, TOUR, 0.5 if (sp is True) == (sq is True) else 0.62)

dirs = [fov_cone(cl["cam"], cl["t"]) for cl in clusters]
circle(START, 25, fill=col(TOUR), opacity="region")
circle(START, 25, stroke=col(TOUR), pen="1.2")
for cl, d in zip(clusters, dirs):
    robot(cl["base"], cl["cam"], d, ghost=True, bend=cl.get("bend", 0.32))
robot(START, (START[0]+24, START[1]+6), 0.0, ghost=False)
for cl in clusters:
    for t in cl["t"]:
        target(t, cl["c"])

# ---------------- write ipe xml ----------------
basic = open("/usr/share/ipe/7.2.29/styles/basic.isy").read()
basic = basic[basic.index("<ipestyle"):]
style = ('<ipestyle name="fig">\n<layout paper="%d %d" origin="0 0" frame="%d %d"/>\n'
         '<opacity name="fov" value="0.45"/>\n<opacity name="region" value="0.22"/>\n'
         '</ipestyle>\n' % (W, H, W, H))
out[0] = out[0].replace("<path ", '<path layer="alpha" ', 1)
doc = ('<?xml version="1.0"?>\n<!DOCTYPE ipe SYSTEM "ipe.dtd">\n<ipe version="70218" creator="gen.py">\n'
       + basic + style + '<page>\n<layer name="alpha"/>\n<view layers="alpha" active="alpha"/>\n'
       + "\n".join(out) + '\n</page>\n</ipe>\n')
open(sys.argv[1], "w").write(doc)
