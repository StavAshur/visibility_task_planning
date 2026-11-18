#pragma once

#include <algorithm>
#include <cmath>

/**
 * @file Geometry.h
 * @brief The 2D primitives the harness is built on: points, axis-aligned
 *        rectangles, and the one predicate everything else reduces to --
 *        "does this segment pass through the interior of this rectangle?".
 *
 * OBSTACLES ARE OPEN SETS. A point on a rectangle's boundary is free, and a
 * segment that runs along an edge or touches a corner does not collide. The
 * robot is a point (plan sec. 1), so this is exactly the set of motions it can
 * make, and it is what lets shortest paths bend around rectangle corners.
 */

namespace tsp2d {

/// Tolerance for "strictly inside". Keeps a point that is numerically on a
/// boundary (e.g. a corner reached by a computed path) from counting as inside.
static constexpr double kGeomEps = 1e-9;

struct Point {
    double x = 0.0;
    double y = 0.0;
};

inline Point makePoint(double x, double y) {
    Point p;
    p.x = x;
    p.y = y;
    return p;
}

inline double dist(const Point& a, const Point& b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

/// Axis-aligned rectangle. Its INTERIOR is the obstacle; see the file header.
struct Rect {
    double xmin = 0.0;
    double ymin = 0.0;
    double xmax = 0.0;
    double ymax = 0.0;
};

/// True iff p lies in the open interior of r (by more than kGeomEps).
inline bool strictlyInside(const Point& p, const Rect& r) {
    return p.x > r.xmin + kGeomEps && p.x < r.xmax - kGeomEps &&
           p.y > r.ymin + kGeomEps && p.y < r.ymax - kGeomEps;
}

/**
 * @brief True iff the segment ab passes through the open interior of r.
 *
 * Method: Liang-Barsky clips ab against the CLOSED rectangle, giving the
 * parameter interval [t0, t1] of the part of ab inside it. If that part has
 * positive length, its midpoint decides. This is exact for a convex set: a
 * line meeting a convex body either crosses its interior -- and then every
 * relative-interior point of the chord is an interior point -- or only runs
 * along its boundary, and then the whole chord is on the boundary. So one
 * midpoint test separates "crosses" from "slides along an edge".
 *
 * A chord of zero length (touching a corner) never collides.
 */
inline bool segmentCrossesInterior(const Point& a, const Point& b, const Rect& r) {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double p[4] = {-dx, dx, -dy, dy};
    const double q[4] = {a.x - r.xmin, r.xmax - a.x, a.y - r.ymin, r.ymax - a.y};

    double t0 = 0.0;
    double t1 = 1.0;
    for (int i = 0; i < 4; ++i) {
        if (p[i] == 0.0) {
            // Parallel to this pair of edges: either entirely outside the slab
            // (no intersection at all) or entirely within it (no constraint).
            if (q[i] < 0.0) return false;
            continue;
        }
        const double t = q[i] / p[i];
        if (p[i] < 0.0) {
            if (t > t1) return false;
            t0 = std::max(t0, t);
        } else {
            if (t < t0) return false;
            t1 = std::min(t1, t);
        }
    }
    if (t1 - t0 <= 0.0) return false;

    const double tm = 0.5 * (t0 + t1);
    return strictlyInside(makePoint(a.x + tm * dx, a.y + tm * dy), r);
}

} // namespace tsp2d
