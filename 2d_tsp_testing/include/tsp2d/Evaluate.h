#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "tsp2d/Problem.h"

/**
 * @file Evaluate.h
 * @brief The independent check every solver's output goes through.
 *
 * INDEPENDENT ON PURPOSE. Coverage is re-derived from geometry with sees(),
 * not read from TourInstance's crediting or from GTSP clusters, and the cost
 * is re-summed from the closure over the physical stops. A solver -- or a bug
 * in the splitting -- therefore cannot certify its own result. The cost
 * recorded in results is always this one.
 */

namespace tsp2d {

/// Relative tolerance between a solver's reported cost and the recomputation.
static constexpr double kCostTolerance = 1e-6;

struct Evaluation {
    bool valid = false;
    double cost = std::numeric_limits<double>::infinity();
    int num_stops = 0;        ///< stops after the depot
    int distinct_stops = 0;   ///< distinct points among them
    std::string error;        ///< why it is invalid; empty if valid
};

inline Evaluation evaluate(const Problem2D& pb, const Solution& sol) {
    Evaluation ev;
    if (!sol.ok) {
        ev.error = "solver failed: " + sol.error;
        return ev;
    }
    const std::vector<int>& s = sol.stops;
    const int num_points = static_cast<int>(pb.closure->points.size());
    if (s.empty() || s[0] != 0) {
        ev.error = "the tour does not start at the depot";
        return ev;
    }
    for (size_t a = 0; a < s.size(); ++a) {
        if (s[a] < 0 || s[a] >= num_points) {
            ev.error = "stop index out of range";
            return ev;
        }
    }

    // Cost of the closed cycle, return leg included.
    double total = 0.0;
    const size_t n = s.size();
    for (size_t a = 0; a < n && n > 1; ++a) {
        const double c = pb.closure->cost[s[a]][s[(a + 1) % n]];
        if (!(c < std::numeric_limits<double>::infinity())) {
            ev.error = "the tour uses an unreachable leg";
            return ev;
        }
        total += c;
    }
    ev.cost = total;
    ev.num_stops = static_cast<int>(n) - 1;
    std::vector<char> seen_point(num_points, 0);
    for (size_t a = 1; a < n; ++a) {
        if (!seen_point[s[a]]) ++ev.distinct_stops;
        seen_point[s[a]] = 1;
    }

    // Coverage, from geometry.
    const std::vector<Point>& targets = pb.points->targets;
    std::ostringstream missing;
    int num_missing = 0;
    for (size_t t = 0; t < targets.size(); ++t) {
        bool covered = false;
        for (size_t a = 0; a < n && !covered; ++a) {
            covered = sees(*pb.env, pb.closure->points[s[a]], targets[t], pb.view_radius);
        }
        if (!covered) missing << (num_missing++ ? "," : "") << t;
    }
    if (num_missing > 0) {
        ev.error = "targets not seen by any stop: " + missing.str();
        return ev;
    }

    if (std::fabs(total - sol.reported_cost) > kCostTolerance * std::max(1.0, total)) {
        std::ostringstream os;
        os << "reported cost " << sol.reported_cost << " != recomputed " << total;
        ev.error = os.str();
        return ev;
    }

    ev.valid = true;
    return ev;
}

} // namespace tsp2d
