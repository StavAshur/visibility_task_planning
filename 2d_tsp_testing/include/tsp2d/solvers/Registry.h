#pragma once

#include <string>
#include <utility>
#include <vector>

#include "tsp2d/Problem.h"
#include "tsp2d/solvers/GTSPHeuristics.h"

/**
 * @file Registry.h
 * @brief The table of runnable algorithms, by the name a config file uses.
 *
 * TO ADD AN ALGORITHM:
 *   1. write `Solution mySolver(const Problem2D&)` in a new header under
 *      include/tsp2d/solvers/ (read Problem.h for the contract: physical stops,
 *      depot first, cyclic, honest reported_cost);
 *   2. include it below and add one `add("my-name", mySolver);` line.
 * The evaluator checks every solver's output, so a new solver needs no
 * validation code of its own.
 *
 * Names are matched exactly; an unknown name in a config is an error at
 * start-up, before any instance is built.
 */

namespace tsp2d {

typedef std::vector<std::pair<std::string, Solver> > SolverTable;

inline const SolverTable& solverRegistry() {
    static const SolverTable table = [] {
        SolverTable t;
        auto add = [&t](const std::string& name, Solver s) {
            t.push_back(std::make_pair(name, s));
        };

        using visual_planner::InsertionRule;
        const std::pair<const char*, InsertionRule> rules[] = {
            std::make_pair("nearest",  InsertionRule::NEAREST),
            std::make_pair("farthest", InsertionRule::FARTHEST),
            std::make_pair("cheapest", InsertionRule::CHEAPEST)};
        for (size_t r = 0; r < 3; ++r) {
            const InsertionRule rule = rules[r].second;
            const std::string base = rules[r].first;
            add(base, [rule](const Problem2D& pb) {
                return solveInsertion(pb, rule, TwoOptMode::NONE);
            });
            add(base + "+2opt", [rule](const Problem2D& pb) {
                return solveInsertion(pb, rule, TwoOptMode::GENERALIZED);
            });
            add(base + "+2opt-fixed", [rule](const Problem2D& pb) {
                return solveInsertion(pb, rule, TwoOptMode::FIXED_NODE);
            });
        }

        // New solvers go here.

        return t;
    }();
    return table;
}

/// The solver registered under `name`, or nullptr.
inline const Solver* findSolver(const std::string& name) {
    const SolverTable& t = solverRegistry();
    for (size_t i = 0; i < t.size(); ++i) {
        if (t[i].first == name) return &t[i].second;
    }
    return nullptr;
}

} // namespace tsp2d
