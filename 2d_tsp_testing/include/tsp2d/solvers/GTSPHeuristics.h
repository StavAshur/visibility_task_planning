#pragma once

#include <string>
#include <vector>

#include "visual_based_planning/algorithms/GTSP.h"

#include "tsp2d/Problem.h"

/**
 * @file GTSPHeuristics.h
 * @brief Solvers wrapping the production E-GTSP heuristics in
 *        include/visual_based_planning/algorithms/GTSP.h.
 *
 * Nothing here re-implements an algorithm: each solver calls insertionTour()
 * and optionally twoOpt() on Problem2D::instance->gtsp, exactly as
 * planners/LocalVisTSP.h does, then translates the node tour into physical
 * stops. That is the point of the harness -- results here are results of the
 * code that runs on the robot.
 */

namespace tsp2d {

/// Which improvement pass follows construction.
enum class TwoOptMode {
    NONE,
    FIXED_NODE,    ///< GTSP.h plan 2.5a: classic 2-opt, nodes kept
    GENERALIZED    ///< RP1 (plan 2.5b), as LocalVisTSP runs it
};

/**
 * @brief Translate a gtsp node tour into a Solution's physical stops.
 *
 * Maps each node to its point and collapses CYCLICALLY CONSECUTIVE copies of
 * one point into a single stop -- the 2D counterpart of expandTour()'s
 * collapse. Non-adjacent copies stay as two real visits (plan 6.1); their
 * cost is genuinely paid, so the evaluator's recomputation still matches.
 * Reusable by any future matrix-based solver.
 */
inline std::vector<int> nodeTourToStops(const TourInstance& inst,
                                        const std::vector<int>& node_stops) {
    std::vector<int> stops;
    for (size_t a = 0; a < node_stops.size(); ++a) {
        const int point = inst.node_point[node_stops[a]];
        if (stops.empty() || stops.back() != point) stops.push_back(point);
    }
    // A trailing run of depot copies is the same stop as stops[0] cyclically.
    while (stops.size() > 1u && stops.back() == stops.front()) stops.pop_back();
    return stops;
}

/// One insertion rule, then the chosen 2-opt pass.
inline Solution solveInsertion(const Problem2D& pb, visual_planner::InsertionRule rule,
                               TwoOptMode two_opt) {
    using namespace visual_planner;
    Solution sol;
    const GTSPInstance& g = pb.instance->gtsp;

    GTSPTour tour = insertionTour(g, rule);
    if (!tour.feasible || !validateTour(g, tour)) {
        sol.error = std::string(insertionRuleName(rule)) +
                    " insertion produced no valid tour";
        return sol;
    }
    if (two_opt != TwoOptMode::NONE) {
        twoOpt(g, tour, two_opt == TwoOptMode::GENERALIZED);
        if (!validateTour(g, tour)) {
            sol.error = "tour failed validation after 2-opt";
            return sol;
        }
    }

    sol.ok = true;
    sol.stops = nodeTourToStops(*pb.instance, tour.stops);
    sol.reported_cost = tour.cost;
    return sol;
}

} // namespace tsp2d
