#pragma once

#include <iostream>
#include <limits>
#include <vector>

#include "visual_based_planning/algorithms/GTSP.h"

#include "tsp2d/Environment.h"
#include "tsp2d/PointSets.h"
#include "tsp2d/TravelMetric.h"

/**
 * @file TourInstance.h
 * @brief Credit every candidate stop with the targets it sees, then split into
 *        an E-GTSP instance -- the 2D twin of planners/CoverageTour.h's
 *        buildCoverageTourInstance().
 *
 * It follows that function step for step so that a 2D instance has the same
 * structure as a 3D one (plan sec. 1):
 *   - CROSS-CREDITING: each viewpoint, and the depot, is credited with EVERY
 *     target it sees (Environment.h's sees()), not only the one it was sampled
 *     for -- this is what recordVisibleTargets() does in 3D, and it is what
 *     makes shared stops, and therefore zero-cost glue, appear;
 *   - points unreachable from the depot are dropped with a note;
 *   - a target with no reachable crediting point is an error (CoverageTour 1.6);
 *   - D3 SPLITTING: one gtsp node per (point, credited target) pair, cluster 0
 *     the depot's singleton, cluster t+1 serving target t, cost 0 between
 *     copies of one point and the closure cost otherwise.
 *
 * Index spaces, as in CoverageTour.h: a POINT index is a closure query index
 * (0 = depot, 1 + i = viewpoint i); a NODE index is a gtsp node.
 */

namespace tsp2d {

using visual_planner::GTSPInstance;

struct TourInstance {
    /// The index-only instance handed to GTSP.h.
    GTSPInstance gtsp;
    /// node_point[n] = the point gtsp node n is a copy of.
    std::vector<int> node_point;
    /// node_target[n] = the target node n serves, or -1 for the depot node.
    std::vector<int> node_target;
    /// point_sees[i] = every target point i sees, ascending (the crediting).
    std::vector<std::vector<int> > point_sees;
    /// Viewpoints credited with two or more targets. High values mean much
    /// zero-cost glue, and therefore little room for the insertion rules to
    /// disagree -- the hypothesis this harness is first meant to probe.
    int num_shared_viewpoints = 0;
    /// Viewpoints dropped as unreachable from the depot.
    int num_unreachable = 0;
};

/// The closure query points for a PointSet: depot first, then the viewpoints.
inline std::vector<Point> closurePoints(const PointSet& pts) {
    std::vector<Point> q;
    q.push_back(pts.depot);
    q.insert(q.end(), pts.viewpoints.begin(), pts.viewpoints.end());
    return q;
}

/**
 * @brief Build the split instance (steps in the file header).
 * @param closure Built over closurePoints(pts).
 * @return false, having said why, on an uncoverable target or a bad instance.
 */
inline bool buildTourInstance(const Environment& env, const PointSet& pts,
                              double view_radius, const Closure& closure,
                              TourInstance& out) {
    out = TourInstance();
    const int num_points = static_cast<int>(closure.points.size());
    const int num_targets = static_cast<int>(pts.targets.size());
    if (num_points != 1 + static_cast<int>(pts.viewpoints.size())) {
        std::cerr << "[TourInstance] Error: the closure was not built over this"
                  << " point set." << std::endl;
        return false;
    }

    // --- crediting ---------------------------------------------------------
    out.point_sees.assign(num_points, std::vector<int>());
    for (int i = 0; i < num_points; ++i) {
        for (int t = 0; t < num_targets; ++t) {
            if (sees(env, closure.points[i], pts.targets[t], view_radius)) {
                out.point_sees[i].push_back(t);
            }
        }
        if (i > 0 && out.point_sees[i].size() >= 2u) ++out.num_shared_viewpoints;
    }

    // --- reachability from the depot (closure row 0) -------------------------
    std::vector<char> reachable(num_points, 0);
    for (int i = 0; i < num_points; ++i) {
        reachable[i] = closure.cost[0][i] < std::numeric_limits<double>::infinity();
        if (!reachable[i]) ++out.num_unreachable;
    }
    if (out.num_unreachable > 0) {
        std::cerr << "[TourInstance] Note: " << out.num_unreachable << " of "
                  << (num_points - 1) << " viewpoints are unreachable from the"
                  << " depot and were dropped." << std::endl;
    }

    // --- every target needs a reachable crediting point ------------------------
    std::vector<char> covered(num_targets, 0);
    for (int i = 0; i < num_points; ++i) {
        if (!reachable[i]) continue;
        for (size_t a = 0; a < out.point_sees[i].size(); ++a) {
            covered[out.point_sees[i][a]] = 1;
        }
    }
    bool starved = false;
    for (int t = 0; t < num_targets; ++t) {
        if (!covered[t]) {
            std::cerr << "[TourInstance] Error: no reachable viewpoint sees target "
                      << t << " at (" << pts.targets[t].x << ", " << pts.targets[t].y
                      << "); the tour is infeasible." << std::endl;
            starved = true;
        }
    }
    if (starved) {
        out = TourInstance();
        return false;
    }

    // --- D3 splitting ----------------------------------------------------------
    out.gtsp.clusters.assign(num_targets + 1, std::vector<int>());
    out.node_point.push_back(0);
    out.node_target.push_back(-1);
    out.gtsp.cluster.push_back(0);
    out.gtsp.clusters[0].push_back(0);
    out.gtsp.depot = 0;

    // Target-major, points ascending within a target: clusters[h] comes out
    // ascending, as GTSPInstance requires. The depot itself (point 0) gets
    // copies in the clusters of the targets it sees, as the root does in 3D.
    for (int t = 0; t < num_targets; ++t) {
        for (int i = 0; i < num_points; ++i) {
            if (!reachable[i]) continue;
            bool credited = false;
            for (size_t a = 0; a < out.point_sees[i].size(); ++a) {
                credited = credited || out.point_sees[i][a] == t;
            }
            if (!credited) continue;
            const int node = static_cast<int>(out.node_point.size());
            out.node_point.push_back(i);
            out.node_target.push_back(t);
            out.gtsp.cluster.push_back(t + 1);
            out.gtsp.clusters[t + 1].push_back(node);
        }
    }

    const int n = static_cast<int>(out.node_point.size());
    out.gtsp.cost.assign(n, std::vector<double>(n, 0.0));
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            if (a == b) continue;
            out.gtsp.cost[a][b] = out.node_point[a] == out.node_point[b]
                                      ? 0.0   // D3's zero-weight glue
                                      : closure.cost[out.node_point[a]][out.node_point[b]];
        }
    }
    out.gtsp.closed = true;   // D1

    if (!visual_planner::gtsp_detail::checkInstance(out.gtsp, "buildTourInstance")) {
        out = TourInstance();
        return false;
    }
    return true;
}

} // namespace tsp2d
