#pragma once

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "tsp2d/Geometry.h"

/**
 * @file Environment.h
 * @brief The workspace: a bounded rectangle [0,W]x[0,H] with rectangular
 *        obstacles, its file loader, and the free-space / line-of-sight
 *        predicates that sampling, the travel metric and the evaluator share.
 *
 * FILE FORMAT (plain text, '#' starts a comment):
 *
 *     bounds W H                       exactly once, W > 0, H > 0
 *     rect xmin ymin xmax ymax         any number, xmin < xmax, ymin < ymax
 *
 * Rectangles may overlap each other and may extend past the bounds. Anything
 * else on a line is an error naming the line -- a typo must not load as an
 * emptier room than intended.
 *
 * ONE VISIBILITY PREDICATE. sees() is the only definition of "q sees p" in the
 * harness. Viewpoint sampling, target crediting (TourInstance.h) and the
 * independent evaluator (Evaluate.h) all call it, so they cannot drift apart.
 */

namespace tsp2d {

struct Environment {
    double width = 0.0;
    double height = 0.0;
    std::vector<Rect> obstacles;
    std::string source;   ///< the file it was loaded from, for output files
};

/// True iff p lies in the closed workspace rectangle [0,W]x[0,H].
inline bool inBounds(const Environment& env, const Point& p) {
    return p.x >= 0.0 && p.x <= env.width && p.y >= 0.0 && p.y <= env.height;
}

/// True iff p is in bounds and in no obstacle's interior.
inline bool isFree(const Environment& env, const Point& p) {
    if (!inBounds(env, p)) return false;
    for (size_t i = 0; i < env.obstacles.size(); ++i) {
        if (strictlyInside(p, env.obstacles[i])) return false;
    }
    return true;
}

/**
 * @brief True iff the segment ab avoids every obstacle interior.
 *
 * Does not re-check the bounds: callers only pass in-bounds endpoints, and the
 * workspace is convex, so the whole segment is then in bounds.
 */
inline bool segmentFree(const Environment& env, const Point& a, const Point& b) {
    for (size_t i = 0; i < env.obstacles.size(); ++i) {
        if (segmentCrossesInterior(a, b, env.obstacles[i])) return false;
    }
    return true;
}

/**
 * @brief Omnidirectional visibility with range: does a viewer at q see p?
 *
 * q must be free, p within distance `range`, and the segment qp clear. This is
 * the 2D stand-in for the flashlight cone: the 3D planner can aim the light
 * anywhere, so in the plane only position and line of sight matter (plan 1).
 */
inline bool sees(const Environment& env, const Point& q, const Point& p, double range) {
    return dist(q, p) <= range && isFree(env, q) && segmentFree(env, q, p);
}

/**
 * @brief Load an environment file (format in the file header).
 * @return false, having said why, on any malformed line or missing bounds.
 */
inline bool loadEnvironment(const std::string& path, Environment& out) {
    out = Environment();
    out.source = path;

    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "[Environment] Error: cannot open '" << path << "'." << std::endl;
        return false;
    }

    bool have_bounds = false;
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);

        std::istringstream ls(line);
        std::string key;
        if (!(ls >> key)) continue;   // blank or comment-only

        std::string extra;
        if (key == "bounds") {
            double w, h;
            if (!(ls >> w >> h) || (ls >> extra) || w <= 0.0 || h <= 0.0) {
                std::cerr << "[Environment] Error: " << path << ":" << line_no
                          << ": expected 'bounds W H' with W, H > 0." << std::endl;
                return false;
            }
            if (have_bounds) {
                std::cerr << "[Environment] Error: " << path << ":" << line_no
                          << ": 'bounds' given twice." << std::endl;
                return false;
            }
            out.width = w;
            out.height = h;
            have_bounds = true;
        } else if (key == "rect") {
            Rect r;
            if (!(ls >> r.xmin >> r.ymin >> r.xmax >> r.ymax) || (ls >> extra) ||
                !(r.xmin < r.xmax) || !(r.ymin < r.ymax)) {
                std::cerr << "[Environment] Error: " << path << ":" << line_no
                          << ": expected 'rect xmin ymin xmax ymax' with"
                          << " xmin < xmax and ymin < ymax." << std::endl;
                return false;
            }
            out.obstacles.push_back(r);
        } else {
            std::cerr << "[Environment] Error: " << path << ":" << line_no
                      << ": unknown keyword '" << key << "' (expected 'bounds'"
                      << " or 'rect')." << std::endl;
            return false;
        }
    }

    if (!have_bounds) {
        std::cerr << "[Environment] Error: " << path << " has no 'bounds' line."
                  << std::endl;
        return false;
    }
    return true;
}

} // namespace tsp2d
