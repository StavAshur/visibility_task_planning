#pragma once

#include <functional>
#include <string>
#include <vector>

#include "tsp2d/Environment.h"
#include "tsp2d/PointSets.h"
#include "tsp2d/TourInstance.h"
#include "tsp2d/TravelMetric.h"

/**
 * @file Problem.h
 * @brief The algorithm interface: what every solver receives and returns.
 *
 * This is the extension point of the harness (plan sec. 2). A solver is any
 * function Solution(const Problem2D&); registering it in solvers/Registry.h is
 * all it takes to make it runnable from a config file.
 *
 * WHY THE SOLUTION SPEAKS IN PHYSICAL POINTS, NOT GTSP NODES. Not every future
 * algorithm will be an E-GTSP heuristic over the split matrix (global_plan
 * step 6 is a 2D-specific TSP). The common currency is "where does the robot
 * stop", so a Solution is a cyclic list of closure point indices, and the GTSP
 * wrappers translate their node tours into it. It also means the evaluator
 * checks coverage from geometry, independently of how the solver modelled it.
 */

namespace tsp2d {

/// Everything a solver may read. All members are fully built and consistent.
struct Problem2D {
    const Environment* env = nullptr;
    const PointSet* points = nullptr;
    double view_radius = 0.0;
    /// Shortest-path costs and paths over closurePoints(*points).
    const Closure* closure = nullptr;
    /// The split E-GTSP instance, for matrix-based solvers.
    const TourInstance* instance = nullptr;
};

struct Solution {
    /// False if the solver produced no tour; `error` says why.
    bool ok = false;
    /// Closure point indices in visiting order, stops[0] == 0 (the depot), read
    /// CYCLICALLY: the return leg to the depot is part of the tour and is not
    /// listed again. No two cyclically consecutive entries are equal.
    std::vector<int> stops;
    /// The cost the solver believes its tour has. Evaluate.h recomputes it and
    /// flags a mismatch; it is never reported on its own authority.
    double reported_cost = 0.0;
    std::string error;
};

using Solver = std::function<Solution(const Problem2D&)>;

} // namespace tsp2d
