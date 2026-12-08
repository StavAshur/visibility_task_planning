"""Generate an Ipe figure (input to figs/multi_robot_goal.pdf) illustrating
multi-robot VisTSP with multi-view targets: three Roomba-like robots, each with
a fixed forward conic FoV, split the targets of a multi-room floor plan. Two
targets are big objects (a sculpture and a machine) whose boundary is divided
into faces; every face must be captured, which forces views from several
angles -- as needed, e.g., to reconstruct the object in simulation.

The sculpture stands in the wide doorway between the top-middle room and the
hall and blocks it: sight passes around it, robots do not. Its two west faces
are seen from the room, its two east faces from the hall, and the only robot
route between the two sides is a long detour (through the left room, its
corridor door, the corridor and a hall door). So one robot covering all four
faces is expensive, while two robots, one on each side, split it cheaply.

Everything is colored by robot: its tour, the targets it covers, the shared
visibility regions of its stops, and the colored bands on the faces it
captures. Geometry is honest: FoV cones are ray-cast against walls/furniture,
and each stop's region (robot-center positions, i.e. free space shrunk by the
robot radius, that see all of that stop's targets/faces within RANGE) is
computed on a grid and contoured.

Usage (from the package root; needs numpy + contourpy, no LaTeX):
    python3 figs/make_multi_robot_goal.py /tmp/multi_robot_goal.ipe
    ipetoipe -pdf /tmp/multi_robot_goal.ipe figs/multi_robot_goal.pdf
Asserts that every stop is collision-free and sees all of its targets/faces,
and that every FoV fits a Roomba camera, so a bad edit fails loudly."""
import math, sys
import numpy as np
import contourpy
from matplotlib.path import Path as MPath

W, H = 700, 480
out = []
def emit(s): out.append(s)
def col(c): return "%.3f %.3f %.3f" % c
def mix(c, w): return tuple(a + (1 - a)*w for a in c)          # blend toward white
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

# ---------------- palette ----------------
RED, BLUE, GREEN = (.835, .369, 0), (0, .447, .698), (0, .62, .451)   # one per robot (Okabe-Ito)
FOV = (.941, .894, .259)
FLOOR, CORR = (.975, .965, .945), (.93, .925, .915)
FURN, FURN_S = (.80, .76, .70), (.55, .50, .45)
OBJ, OBJ_S = (.60, .61, .65), (.25, .25, .28)                         # big targets
WALL = (.13, .13, .13)

# ---------------- floor plan ----------------
X0, X1, Y0, Y1 = 20, 680, 20, 460
CY0, CY1 = 200, 250          # corridor
HX = 370                     # wall between the top-middle room and the hall
WT, DOOR = 5, 18             # wall thickness, half door width
RR = 10                      # robot radius
RANGE = 160                  # camera sensing range
MAX_HALF_FOV = math.radians(40)

def hwall(y, xa, xb, doors=()):
    """Horizontal wall from xa to xb with doors centered at the given x's."""
    segs, x = [], xa
    for d in sorted(doors):
        segs.append(((x, y), (d - DOOR, y))); x = d + DOOR
    return segs + [((x, y), (xb, y))]

def vwall(x, ya, yb, doors=()):
    return [((a[1], a[0]), (b[1], b[0])) for a, b in hwall(x, ya, yb, doors)]

walls = hwall(Y0, X0, X1) + hwall(Y1, X0, X1) + vwall(X0, Y0, Y1) + vwall(X1, Y0, Y1)
walls += hwall(CY0, X0, X1, [130, 560])                  # bottom rooms -> corridor
walls += hwall(CY1, X0, X1, [95, 520, 640])            # TL1 -> corridor; hall -> corridor (x2)
walls += vwall(170, CY1, Y1, [300, 410])                 # TL1 | TL2, two doorways
walls += vwall(240, Y0, CY0, [150])                      # BL | BM doorway
walls += vwall(460, Y0, CY0, [160])                      # BM | BR doorway

furniture = [(120, 262, 160, 277),   # TL1 shelf
             (35, 395, 95, 445),     # TL1 bed
             (500, 300, 512, 312),   # hall pillars
             (540, 430, 552, 442),
             (150, 40, 210, 90),     # BL table
             (540, 20, 555, 100)]    # BR shelf

# ---------------- big targets ----------------
SCULPT_C, SCULPT_R = (HX, 355), 22    # stands in the TL2 | hall doorway ...
GAP = 32                              # ... whose half width leaves no room for a robot
walls += [((HX, CY1), (HX, SCULPT_C[1] - GAP)), ((HX, SCULPT_C[1] + GAP), (HX, Y1))]
assert GAP - WT/2 - SCULPT_R < 2*RR, "a robot could squeeze past the sculpture"
MACHINE = (310, 85, 390, 125)

def arc_face(c, r, mid_deg, half_deg=45, n=11):
    """Samples (just outside the boundary) of a circular face, plus its outward offset curve."""
    angs = [math.radians(mid_deg - half_deg + 2*half_deg*k/(n-1)) for k in range(n)]
    return [(c[0] + (r+0.6)*math.cos(a), c[1] + (r+0.6)*math.sin(a)) for a in angs]

def side_face(p, q, n=9):
    """Samples just outside a rectangle side p->q (counter-clockwise order => outward is right)."""
    dx, dy = q[0]-p[0], q[1]-p[1]; L = math.hypot(dx, dy); nx, ny = dy/L, -dx/L
    return [(p[0] + dx*k/(n-1) + 0.6*nx, p[1] + dy*k/(n-1) + 0.6*ny) for k in range(n)]

mx0, my0, mx1, my1 = MACHINE
M_C = ((mx0 + mx1)/2, (my0 + my1)/2)
M_BOTTOM, M_RIGHT = side_face((mx0, my0), (mx1, my0)), side_face((mx1, my0), (mx1, my1))
M_TOP, M_LEFT = side_face((mx1, my1), (mx0, my1)), side_face((mx0, my1), (mx0, my0))

# ---------------- robots and their stops ----------------
# A stop: robot center `p`, plus point targets `t` and/or big-object faces
# `faces` (lists of boundary samples) that it must see; a face view also names
# the object's center `obj` (used to trim its FoV wedge).
robots = [
    dict(c=RED, dock=(270, 268), stops=[
        dict(p=(317, 302), faces=[arc_face(SCULPT_C, SCULPT_R, 225)], obj=SCULPT_C),   # sculpture, SW face
        dict(p=(317, 408), faces=[arc_face(SCULPT_C, SCULPT_R, 135)], obj=SCULPT_C),   # sculpture, NW face
        dict(p=(240, 355), t=[(185, 452), (240, 452), (290, 452)]),                    # TL2
        dict(p=(140, 330), t=[(28, 280), (28, 335), (28, 385)]),                       # TL1
    ]),
    dict(c=BLUE, dock=(600, 213), stops=[
        dict(p=(423, 302), faces=[arc_face(SCULPT_C, SCULPT_R, -45)], obj=SCULPT_C),   # sculpture, SE face
        dict(p=(423, 408), faces=[arc_face(SCULPT_C, SCULPT_R, 45)], obj=SCULPT_C),    # sculpture, NE face
        dict(p=(620, 380), t=[(600, 452), (640, 452), (672, 440)]),                    # hall corner
    ]),
    dict(c=GREEN, dock=(470, 237), stops=[
        dict(p=(615, 150), t=[(565, 28), (620, 28), (672, 40)]),                   # BR
        dict(p=(428, 168), faces=[M_TOP, M_RIGHT], obj=M_C),                                # machine, top+right
        dict(p=(272, 48), faces=[M_LEFT, M_BOTTOM], obj=M_C),                               # machine, left+bottom
        dict(p=(140, 140), t=[(28, 60), (28, 120), (28, 180)]),                    # BL
    ]),
]

# tours (waypoints; True marks a stop or dock, which is not corner-rounded)
LN, LS = 213, 237            # corridor lanes: blue uses the southern one, green the northern
S = lambda r, i: (robots[r]["stops"][i]["p"], True)
D = lambda r: (robots[r]["dock"], True)
tours = [
    [D(0), S(0, 0), S(0, 1), S(0, 2), ((170, 410), 0), S(0, 3), ((170, 300), 0), D(0)],
    [D(1), ((520, LN), 0), ((520, CY1), 0), S(1, 0), S(1, 1), S(1, 2),
     ((662, 340), 0), ((640, 275), 0), ((640, LN), 0), D(1)],
    [D(2), ((560, LS), 0), ((560, CY0), 0), S(2, 0), ((460, 160), 0), S(2, 1), ((422, 55), 0),
     S(2, 2), ((240, 150), 0), S(2, 3), ((130, CY0), 0), ((130, LS), 0), D(2)],
]

# ---------------- occluders and free space ----------------
def wall_rect(a, b):
    h = WT / 2
    return (min(a[0], b[0]) - h, min(a[1], b[1]) - h, max(a[0], b[0]) + h, max(a[1], b[1]) + h)

rects = [wall_rect(a, b) for a, b in walls] + furniture + [MACHINE]
occl = []
for x0, y0, x1, y1 in rects:
    occl += [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
SC_POLY = [(SCULPT_C[0] + SCULPT_R*math.cos(2*math.pi*k/48), SCULPT_C[1] + SCULPT_R*math.sin(2*math.pi*k/48))
           for k in range(48)]
occl += [(SC_POLY[k-1], SC_POLY[k]) for k in range(48)]
SEG = np.array([[a[0], a[1], b[0], b[1]] for a, b in occl])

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

def occupied(x, y, pad):
    """True where a disk of radius `pad` centered at (x, y) hits an obstacle."""
    m = (x - SCULPT_C[0])**2 + (y - SCULPT_C[1])**2 < (SCULPT_R + pad)**2
    for x0, y0, x1, y1 in rects:
        m |= (x > x0 - pad) & (x < x1 + pad) & (y > y0 - pad) & (y < y1 + pad)
    return m

def must_see(stop):
    return stop.get("t", []) + [s for f in stop.get("faces", []) for s in f]

for rb in robots:   # fail loud if the scene does not support the story
    for st in rb["stops"]:
        p = st["p"]
        assert not occupied(np.array(p[0]), np.array(p[1]), RR), ("stop in collision", p)
        for t in must_see(st):
            assert not seg_blocked(*p, *t)[()], ("stop cannot see", p, t)
            assert math.dist(p, t) <= RANGE, ("out of range", p, t)

GX, GY = np.meshgrid(np.arange(X0, X1 + 0.5, 1.0), np.arange(Y0, Y1 + 0.5, 1.0))
FREE = ~occupied(GX, GY, RR + 1)

def shared_region(stop):
    """Robot-center positions that see everything the stop must see, within RANGE.
    Returns the rings (outer first) of the component containing the stop."""
    ok = FREE.copy()
    for t in must_see(stop):
        ok &= (GX - t[0])**2 + (GY - t[1])**2 <= RANGE**2
        idx = np.nonzero(ok)
        ok[idx] = ~seg_blocked(GX[idx], GY[idx], np.full(idx[0].shape, t[0]), np.full(idx[0].shape, t[1]))
    gen = contourpy.contour_generator(GX, GY, ok.astype(float), fill_type=contourpy.FillType.OuterOffset)
    for pts, offs in zip(*gen.filled(0.5, 1.5)):
        rings = [pts[offs[i]:offs[i+1]] for i in range(len(offs) - 1)]
        if MPath(rings[0]).contains_point(stop["p"]):
            return rings
    raise RuntimeError("stop not inside its shared visibility region: %s" % (stop["p"],))

def ring_str(r, step=2):
    r = r[::step] if len(r) > 40 else r
    return "%g %g m\n" % tuple(r[0]) + "".join("%.1f %.1f l\n" % tuple(p) for p in r[1:]) + "h\n"

# ---------------- drawing primitives ----------------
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

def fov_cone(p, targets, obj=None):
    """Visible part (ray-cast) of a FoV wedge aimed to cover all targets. Returns its heading.
    For a view of a big object (`obj` = its center) the wedge hugs the object, and rays that
    miss it stop at the depth of its center, so the wedge does not spill past it."""
    angs = [math.atan2(t[1]-p[1], t[0]-p[0]) for t in targets]
    mid = math.atan2(sum(math.sin(a) for a in angs), sum(math.cos(a) for a in angs))
    half = max(abs((a - mid + math.pi) % (2*math.pi) - math.pi) for a in angs) + math.radians(1.5 if obj else 5)
    assert half <= MAX_HALF_FOV, ("FoV too wide for a fixed camera", p, math.degrees(half))
    rng = max(math.dist(p, t) for t in targets) + (3 if obj else 12)
    n = int(math.degrees(2*half) / 0.2)
    poly = [p]
    for k in range(n + 1):
        a = mid - half + 2*half*k/n
        L = ray_len(p, a, rng)
        if obj:
            L = min(L, (obj[0]-p[0])*math.cos(a) + (obj[1]-p[1])*math.sin(a))
        poly.append((p[0] + L*math.cos(a), p[1] + L*math.sin(a)))
    path(poly, closed=True, fill=col(FOV), opacity="fov")
    path(poly, closed=True, stroke=col((.78, .66, .08)), pen="0.5")
    return mid

def roomba(p, th, color, docked):
    """Top-down disk robot: body, bumper on the front half, camera at the front."""
    circle(p, RR, fill=col(color if docked else mix(color, .55)), stroke=col(WALL), pen="0.8")
    circle(p, RR*0.55, stroke=col(WALL), pen="0.4")
    arc = [(p[0] + RR*math.cos(th + a), p[1] + RR*math.sin(th + a))
           for a in np.linspace(-math.radians(75), math.radians(75), 16)]
    path(arc, stroke=col(WALL), pen="2.2", cap="1")
    cam = (p[0] + 6.5*math.cos(th), p[1] + 6.5*math.sin(th))
    path(rect_pts(cam, 3.2, 5.5, th), closed=True, fill=col((.1, .1, .1)))

def target(c, color):
    circle(c, 4.6, fill=col(color), stroke=col(WALL), pen="0.8")

def face_band(samples, color):
    """Colored band just outside a captured face (samples sit 0.6 outside the boundary)."""
    pts = []
    for (x, y), (nx, ny) in zip(samples, face_normals(samples)):
        pts.append((x + 2.4*nx, y + 2.4*ny))
    path(pts, stroke=col(color), pen="3.4", cap="0")

def face_normals(samples):
    # circle faces: radial from the sculpture center; rectangle faces: constant side normal
    if abs(math.dist(samples[0], SCULPT_C) - (SCULPT_R + 0.6)) < 1e-6:
        return [((x - SCULPT_C[0])/(SCULPT_R+0.6), (y - SCULPT_C[1])/(SCULPT_R+0.6)) for x, y in samples]
    (x0, y0), (x1, y1) = samples[0], samples[-1]
    L = math.hypot(x1-x0, y1-y0)
    return [((y1-y0)/L, -(x1-x0)/L)] * len(samples)

# ---------------- draw ----------------
path([(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], closed=True, fill=col(FLOOR))
path([(X0, CY0), (X1, CY0), (X1, CY1), (X0, CY1)], closed=True, fill=col(CORR))
for rb in robots:     # shared visibility regions of every stop
    for st in rb["stops"]:
        body = "".join(ring_str(r) for r in shared_region(st))
        emit('<path fill="%s" opacity="region" fillrule="eofill">\n%s</path>' % (col(rb["c"]), body))
        emit('<path stroke="%s" pen="0.9" dash="[3 2] 0">\n%s</path>' % (col(rb["c"]), body))
for x0, y0, x1, y1 in furniture:
    path([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, fill=col(FURN), stroke=col(FURN_S), pen="0.8")
for a, b in walls:
    path([a, b], stroke=col(WALL), pen=str(WT), cap="2")

for rb, tour in zip(robots, tours):
    emit('<path stroke="%s" pen="2.0" cap="1" join="1" dash="[6 3] 0">\n%s</path>' % (col(rb["c"]), rounded_path(tour)))
    for (p, sp), (q, sq) in zip(tour, tour[1:]):
        if math.dist(p, q) > 55:
            chevron(p, q, rb["c"], 0.5 if (sp is True) == (sq is True) else 0.62)

heads = [[fov_cone(st["p"], must_see(st), st.get("obj")) for st in rb["stops"]] for rb in robots]

# big targets, with a band on each face in the color of the robot that captures it
circle(SCULPT_C, SCULPT_R, fill=col(OBJ), stroke=col(OBJ_S), pen="1")
circle(SCULPT_C, SCULPT_R*0.45, fill=col(mix(OBJ, .35)), stroke=col(OBJ_S), pen="0.5")
path([(mx0, my0), (mx1, my0), (mx1, my1), (mx0, my1)], closed=True, fill=col(OBJ), stroke=col(OBJ_S), pen="1")
for gx in (335, 365):   # a little machine detail
    path([(gx - 8, my0 + 10), (gx + 8, my0 + 10), (gx + 8, my1 - 10), (gx - 8, my1 - 10)], closed=True,
         fill=col(mix(OBJ, .35)), stroke=col(OBJ_S), pen="0.5")
for rb in robots:
    for st in rb["stops"]:
        for f in st.get("faces", []):
            face_band(f, rb["c"])
for k in range(4):      # ticks between the sculpture's four faces (the machine's corners show its own)
    a = math.radians(90*k)
    path([(SCULPT_C[0] + (SCULPT_R - 1)*math.cos(a), SCULPT_C[1] + (SCULPT_R - 1)*math.sin(a)),
          (SCULPT_C[0] + (SCULPT_R + 6)*math.cos(a), SCULPT_C[1] + (SCULPT_R + 6)*math.sin(a))],
         stroke=col(WALL), pen="1.4")

for rb, hs in zip(robots, heads):
    for st, h in zip(rb["stops"], hs):
        roomba(st["p"], h, rb["c"], docked=False)
    d = rb["dock"]
    path(rect_pts(d, 26, 24, 0), closed=True, fill=col(mix(rb["c"], .75)), stroke=col(rb["c"]), pen="1")
    roomba(d, math.pi, rb["c"], docked=True)
for rb in robots:
    for st in rb["stops"]:
        for t in st.get("t", []):
            target(t, rb["c"])

# ---------------- write ipe xml ----------------
basic = open("/usr/share/ipe/7.2.29/styles/basic.isy").read()
basic = basic[basic.index("<ipestyle"):]
style = ('<ipestyle name="fig">\n<layout paper="%d %d" origin="0 0" frame="%d %d"/>\n'
         '<opacity name="fov" value="0.45"/>\n<opacity name="region" value="0.20"/>\n'
         '</ipestyle>\n' % (W, H, W, H))
out[0] = out[0].replace("<path ", '<path layer="alpha" ', 1)
doc = ('<?xml version="1.0"?>\n<!DOCTYPE ipe SYSTEM "ipe.dtd">\n<ipe version="70218" creator="make_multi_robot_goal.py">\n'
       + basic + style + '<page>\n<layer name="alpha"/>\n<view layers="alpha" active="alpha"/>\n'
       + "\n".join(out) + '\n</page>\n</ipe>\n')
open(sys.argv[1], "w").write(doc)
