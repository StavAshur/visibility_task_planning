#pragma once

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "tsp2d/Environment.h"
#include "tsp2d/Geometry.h"

/**
 * @file PointSets.h
 * @brief The points of one instance -- depot, targets, candidate viewpoints --
 *        and how they are sampled, loaded and saved.
 *
 * SAMPLING MIRRORS THE 3D COVERAGE QUERY (plan sec. 1). A target p is drawn
 * uniformly from free space; then k viewpoints are drawn uniformly from the
 * disk of radius R around p, keeping only those that see p (Environment.h's
 * sees()). That is the 2D analogue of "k configurations crediting the target
 * within max_target_radius". Which OTHER targets a viewpoint also sees is not
 * decided here: TourInstance.h credits every viewpoint against every target,
 * exactly as recordVisibleTargets() does in 3D.
 *
 * FAILURE IS AN ERROR. A target for which k visible viewpoints cannot be found
 * within max_attempts draws is reported and the instance is refused -- never
 * silently given fewer viewpoints or dropped.
 *
 * POINT FILE FORMAT: one "x y" per line, '#' starts a comment. viewpoints.txt
 * written by the harness has a third column, the target the viewpoint was
 * sampled for (-1 if it came from a file). It is provenance for plotting only;
 * nothing reads it back as coverage.
 */

namespace tsp2d {

struct PointSet {
    Point depot;
    std::vector<Point> targets;
    std::vector<Point> viewpoints;
    /// viewpoint_source[i] = the target viewpoint i was sampled for, or -1.
    std::vector<int> viewpoint_source;
};

using Rng = std::mt19937_64;

/// A uniformly random point of free space, by rejection. False if none found.
inline bool sampleFreePoint(const Environment& env, Rng& rng, int max_attempts,
                            Point& out) {
    std::uniform_real_distribution<double> ux(0.0, env.width);
    std::uniform_real_distribution<double> uy(0.0, env.height);
    for (int a = 0; a < max_attempts; ++a) {
        const Point p = makePoint(ux(rng), uy(rng));
        if (isFree(env, p)) {
            out = p;
            return true;
        }
    }
    return false;
}

/// N targets, each uniform in free space.
inline bool sampleTargets(const Environment& env, int n, Rng& rng, int max_attempts,
                          std::vector<Point>& out) {
    out.clear();
    for (int t = 0; t < n; ++t) {
        Point p;
        if (!sampleFreePoint(env, rng, max_attempts, p)) {
            std::cerr << "[PointSets] Error: no free point found for target " << t
                      << " in " << max_attempts << " draws. Is the environment"
                      << " almost entirely obstacle?" << std::endl;
            return false;
        }
        out.push_back(p);
    }
    return true;
}

/**
 * @brief k viewpoints per target, uniform in the radius-R disk and seeing it.
 *
 * Appends to `out` and `source`, target by target, so the viewpoints of
 * target t are contiguous -- convenient when reading a viewpoints file by eye.
 */
inline bool sampleViewpoints(const Environment& env, const std::vector<Point>& targets,
                             int k, double radius, Rng& rng, int max_attempts,
                             std::vector<Point>& out, std::vector<int>& source) {
    out.clear();
    source.clear();
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double two_pi = 2.0 * std::acos(-1.0);

    for (size_t t = 0; t < targets.size(); ++t) {
        const Point& p = targets[t];
        int found = 0;
        int attempts = 0;
        while (found < k && attempts < max_attempts) {
            ++attempts;
            // Uniform in the disk: radius ~ R*sqrt(U), not R*U, or the samples
            // would crowd the centre.
            const double r = radius * std::sqrt(u01(rng));
            const double th = two_pi * u01(rng);
            const Point q = makePoint(p.x + r * std::cos(th), p.y + r * std::sin(th));
            if (!sees(env, q, p, radius)) continue;
            out.push_back(q);
            source.push_back(static_cast<int>(t));
            ++found;
        }
        if (found < k) {
            std::cerr << "[PointSets] Error: target " << t << " at (" << p.x << ", "
                      << p.y << ") got only " << found << " of " << k
                      << " visible viewpoints in " << max_attempts << " draws."
                      << " Raise max_sample_attempts or view_radius, or the"
                      << " target is nearly enclosed." << std::endl;
            return false;
        }
    }
    return true;
}

/// Load "x y" lines. Extra columns are ignored (viewpoints.txt has a third).
inline bool loadPoints(const std::string& path, std::vector<Point>& out) {
    out.clear();
    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "[PointSets] Error: cannot open '" << path << "'." << std::endl;
        return false;
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::istringstream ls(line);
        std::string first;
        if (!(ls >> first)) continue;
        std::istringstream full(line);
        Point p;
        if (!(full >> p.x >> p.y)) {
            std::cerr << "[PointSets] Error: " << path << ":" << line_no
                      << ": expected 'x y'." << std::endl;
            return false;
        }
        out.push_back(p);
    }
    if (out.empty()) {
        std::cerr << "[PointSets] Error: '" << path << "' holds no points." << std::endl;
        return false;
    }
    return true;
}

/// Every point must be in free space; names the first offender.
inline bool checkAllFree(const Environment& env, const std::vector<Point>& pts,
                         const char* what) {
    for (size_t i = 0; i < pts.size(); ++i) {
        if (!isFree(env, pts[i])) {
            std::cerr << "[PointSets] Error: " << what << " " << i << " at ("
                      << pts[i].x << ", " << pts[i].y << ") is outside the bounds"
                      << " or inside an obstacle." << std::endl;
            return false;
        }
    }
    return true;
}

/// Write "x y" lines (plus a source column when `source` is non-null).
inline bool savePoints(const std::string& path, const std::vector<Point>& pts,
                       const std::string& header, const std::vector<int>* source) {
    std::ofstream os(path.c_str());
    if (!os) {
        std::cerr << "[PointSets] Error: cannot write '" << path << "'." << std::endl;
        return false;
    }
    os << "# " << header << "\n";
    os << std::setprecision(17);
    for (size_t i = 0; i < pts.size(); ++i) {
        os << pts[i].x << " " << pts[i].y;
        if (source) os << " " << (*source)[i];
        os << "\n";
    }
    return static_cast<bool>(os);
}

} // namespace tsp2d
