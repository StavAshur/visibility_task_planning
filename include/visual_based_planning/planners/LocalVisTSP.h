#pragma once

#include <map>
#include <vector>
#include <string>
#include <limits>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cmath>

#include <ros/ros.h>

#include "../data_structures/Graph.h"
#include "../algorithms/GTSP.h"
#include "../components/PathSmoother.h"
#include "VisibilityPlannerBase.h"
#include "CoverageTour.h"

/**
 * @file LocalVisTSP.h
 * @brief Step 4 of claude_context/global_plan.txt: drive a coverage query and
 *        the E-GTSP heuristics end to end, from targets to a motion plan.
 *
 * NO NEW ALGORITHM LIVES HERE. This is the composition of step 2 (the planners'
 * multi-target planCoverage()) and step 3 (algorithms/GTSP.h through
 * planners/CoverageTour.h). The sketch in claude_context/local_VisTSP.txt --
 * "1. G <- LocalVisRRG(...)  2. GreekTSP(G)" -- is superseded in both halves:
 * VisRRG was dropped on 2026-08-26 in favour of coverage k plus a base-locality
 * disk, and the Greek TSP (MST, post-order, shortcut) was replaced by the GTSP
 * heuristics. The COMPOSITION, though, is exactly what that note described.
 *
 * ---------------------------------------------------------------------------
 * "LOCAL" IS A KNOB, NOT A PRECONDITION -- READ THIS BEFORE CHANGING ANYTHING
 * ---------------------------------------------------------------------------
 * Nothing in this file requires the base to be confined. What makes a run local
 * is VisibilityPlannerBase::setBaseLocality(delta), which holds the base inside
 * a disk around the start and restricts IK to the arm; leaving it unset (the
 * default) runs the very same pipeline over the whole environment.
 *
 * BOTH USES ARE INTENDED (Stav, 2026-09-09):
 *   - LOCAL, as the per-location unit that GLVisTSP's steps 5 and 6 will invoke
 *     once per base location (global_plan steps 5 and 6);
 *   - GLOBAL, as the BASELINE for the whole environment. This is the
 *     "VisCfgTSP" benchmark of claude_context/VisTSP_frameworks.txt, and its
 *     purpose is to measure what the extra layers of the elaborate algorithm
 *     actually buy. So a global run is a first-class use of this class, not a
 *     degenerate one, and no code here may assume locality_.enabled.
 *
 * WHERE THE CONFIGURATION LIVES. Targets, coverage k, the start joints and the
 * base-locality disk are all set ON THE PLANNER, where their setters already
 * exist -- duplicating them here would create a second source of truth and let
 * the two disagree. This class owns only the TOUR-side choices: which
 * heuristics to run and whether to improve them with 2-opt.
 */

namespace visual_planner {

/**
 * @brief One insertion rule's outcome, kept so the rules can be compared.
 *
 * Both costs are recorded because "what did 2-opt gain?" is a question the
 * comparison has to answer, and it is unanswerable if only the final cost
 * survives.
 */
struct LocalVisTSPRun {
    InsertionRule rule = InsertionRule::NEAREST;
    const char*   name = "";              ///< For logs and result tables.

    bool   built = false;                 ///< The construction produced a feasible tour.
    double construction_cost = std::numeric_limits<double>::infinity();
    double improved_cost     = std::numeric_limits<double>::infinity();

    bool two_opt_ran      = false;        ///< 2-opt was enabled and ran on this tour.
    bool two_opt_improved = false;        ///< ...and it accepted at least one move.

    GTSPTour tour;                        ///< The final tour for this rule.
};

/**
 * @brief Everything one LocalVisTSP::solve() produced.
 */
struct LocalVisTSPResult {
    bool solved = false;

    /// One entry per ENABLED rule, in InsertionRule order so a run is
    /// reproducible and two runs are comparable line by line.
    std::vector<LocalVisTSPRun> runs;

    /// Index into `runs` of the cheapest feasible tour, or -1.
    int best = -1;

    /// The best tour expanded into joint configurations, starting at the start
    /// configuration and returning to it (D1, a cycle). Same shape as
    /// VisibilityPlannerBase::getResultPath(), so the ROS node can publish it
    /// through the conversion it already has.
    std::vector<std::vector<double> > path;

    /// Index in `path` of each tour stop, i.e. the leg boundaries. Survives
    /// smoothing. See CoverageTour.h's expandTour() for why this is needed.
    std::vector<int> stop_indices;

    /// The instance the tours were solved on. Kept because node_target[] and
    /// cluster_target[] are what turn a tour back into "which target does this
    /// stop serve", which any inspection or visualisation will want.
    CoverageTourInstance instance;

    /// True if planCoverage() did not reach coverage k for every target. The
    /// tour may still be perfectly good -- see the note in solve().
    bool coverage_incomplete = false;

    // --- Wall-clock breakdown, in seconds -------------------------------
    // Reported per phase because a single total would be almost entirely the
    // coverage query and would hide everything the tour layer does. Plan
    // sec. 4 predicts the closure's Dijkstras dominate and that the
    // combinatorial part is negligible; these fields are what test that
    // rather than assuming it.

    /// VisPRM's initial batch roadmap (prm/initial_roadmap_size), grown inside
    /// planCoverage() before any target is considered. Zero when the phase is
    /// off, when the persistent roadmap was already big enough, and for VisRRT.
    /// A one-time cost per roadmap, which is why it is kept out of
    /// coverage_seconds.
    double roadmap_seconds = 0.0;
    /// planCoverage() -- step 2's multi-target query -- EXCLUDING roadmap_seconds.
    /// With the initial roadmap off this is all of planCoverage(), as before.
    double coverage_seconds = 0.0;
    /// buildCoverageTourInstance(), which is where metricClosure() runs its
    /// one Dijkstra per distinct physical goal vertex. Expected to dominate
    /// everything below it.
    double instance_seconds = 0.0;
    /// Every enabled insertion rule plus 2-opt. Expected to be microseconds:
    /// the rules share one cost matrix and |T| is m + 1.
    double gtsp_seconds = 0.0;
    /// expandTour() plus per-leg smoothing. Smoothing does collision checks,
    /// so this is not necessarily small.
    double expand_seconds = 0.0;
    /// The sum of the phases above, measured independently as a cross-check.
    double total_seconds = 0.0;
};

/**
 * @brief Runs a coverage query and tours its result (global_plan step 4).
 *
 * Usage: configure the PLANNER (targets, coverage, start joints, and
 * setBaseLocality() only if a local run is wanted), configure the flags here,
 * then call solve().
 */
class LocalVisTSP {
public:
    /**
     * @param planner An already-configured planner. Held by reference and not
     *        owned: PlanningContext is what lets several planners share one
     *        built VI-tree, and copying a planner would defeat that.
     */
    explicit LocalVisTSP(VisibilityPlannerBase& planner) : planner_(planner) {}

    // --- Which algorithms run (Stav, 2026-09-09) --------------------------
    // One flag per insertion rule plus one for 2-opt. When the 2-opt flag is
    // set it runs on EVERY enabled rule's tour, not just the best one, because
    // "nearest + 2-opt versus farthest + 2-opt" is the comparison that is
    // wanted and it cannot be recovered from a single improved tour.
    // All four default to true: the rules share one metric closure, so running
    // all of them costs barely more than running one (plan sec. 4).

    void setUseNearestInsertion(bool on)  { use_nearest_  = on; }
    void setUseFarthestInsertion(bool on) { use_farthest_ = on; }
    void setUseCheapestInsertion(bool on) { use_cheapest_ = on; }
    void setUseTwoOpt(bool on)            { use_two_opt_  = on; }

    /**
     * @brief Print the construction trace: the cluster -> target legend, every
     *        selection step inside algorithms/GTSP.h, and each rule's tour as a
     *        sequence of TARGETS. Off by default.
     *
     * For a single watched run. It is per-step and per-cluster, so a 20-trial
     * benchmark with it on would bury its own output; the node keeps it off
     * unless planner/vistsp/trace says otherwise.
     */
    void setTrace(bool on)                { trace_        = on; }
    /// CSV file the distance matrix is written to after each instance is built,
    /// overwriting it; empty (the default) writes nothing. Independent of the
    /// trace. See writeDistanceMatrixCsv().
    void setDistanceMatrixFile(const std::string& path) { distance_matrix_file_ = path; }
    bool getTrace() const                 { return trace_; }

    bool getUseNearestInsertion() const  { return use_nearest_; }
    bool getUseFarthestInsertion() const { return use_farthest_; }
    bool getUseCheapestInsertion() const { return use_cheapest_; }
    bool getUseTwoOpt() const            { return use_two_opt_; }

    /// Splitting is D3 and its OFF mode is unimplemented; exposed so a caller
    /// can see what it is getting, and so the refusal is reachable in a test.
    void setTourParams(const CoverageTourParams& p) { tour_params_ = p; }
    const CoverageTourParams& getTourParams() const { return tour_params_; }

    const LocalVisTSPResult& getResult() const { return result_; }

    /**
     * @brief Run the whole pipeline. Result is read with getResult().
     *
     * Steps:
     *   1. planCoverage() on the planner -- step 2's multi-target query;
     *   2. buildCoverageTourInstance() -- node splitting, D3;
     *   3. every enabled insertion rule, each optionally improved by 2-opt;
     *   4. keep the cheapest, expand it to joint configurations;
     *   5. smooth PER LEG with the stops pinned, if the planner has
     *      shortcutting enabled.
     *
     * PARTIAL COVERAGE IS NOT A FAILURE HERE. planCoverage() returns false when
     * some target did not reach k confirmed configurations, but a tour needs
     * only ONE reachable configuration per target, so a deficit of k-1 is
     * still perfectly tourable. The genuine failure -- a target with NO
     * reachable configuration -- is detected and named by
     * buildCoverageTourInstance() (plan 1.6). So this records the shortfall in
     * `coverage_incomplete` and carries on rather than refusing a good tour.
     *
     * @return true if a feasible tour and a path came out.
     */
    bool solve() {
        result_ = LocalVisTSPResult();
        const ros::WallTime t_begin = ros::WallTime::now();

        // --- 0. the flags must ask for something ---------------------------
        if (!use_nearest_ && !use_farthest_ && !use_cheapest_) {
            std::cerr << "[LocalVisTSP] Error: every insertion rule is disabled,"
                      << " so there is no way to build a tour. Enable at least"
                      << " one of nearest / farthest / cheapest." << std::endl;
            result_.total_seconds = (ros::WallTime::now() - t_begin).toSec();
            return false;
        }
        if (planner_.getTargets().empty()) {
            std::cerr << "[LocalVisTSP] Error: no targets set on the planner."
                      << std::endl;
            result_.total_seconds = (ros::WallTime::now() - t_begin).toSec();
            return false;
        }

        // --- 1. step 2: the multi-target coverage query --------------------
        const ros::WallTime t_coverage = ros::WallTime::now();
        const bool complete = planner_.planCoverage();
        // planCoverage() grows the initial roadmap first; it is timed there and
        // split out here, so the two phases are reported apart.
        result_.roadmap_seconds = planner_.getInitialRoadmapSeconds();
        result_.coverage_seconds = (ros::WallTime::now() - t_coverage).toSec()
                                   - result_.roadmap_seconds;
        result_.coverage_incomplete = !complete;
        if (!complete) {
            std::cerr << "[LocalVisTSP] Note: planCoverage() did not reach the"
                      << " requested coverage for every target. Continuing: a"
                      << " tour needs only one reachable configuration per"
                      << " target, and a target with none is refused below."
                      << std::endl;
        }

        // --- 2. step 3's adapter: split into an E-GTSP instance ------------
        const ros::WallTime t_instance = ros::WallTime::now();
        const bool built = buildCoverageTourInstance(planner_.getGraph(),
                                                     planner_.getCoverageResult(),
                                                     planner_.getRoot(),
                                                     tour_params_,
                                                     result_.instance);
        result_.instance_seconds = (ros::WallTime::now() - t_instance).toSec();
        if (!built) {
            std::cerr << "[LocalVisTSP] Error: could not build a tour instance."
                      << std::endl;
            result_.total_seconds = (ros::WallTime::now() - t_begin).toSec();
            return false;
        }
        const GTSPInstance& inst = result_.instance.gtsp;

        // The trace is driven from here because this is the only layer that
        // holds both halves: GTSP.h has the search but speaks in cluster
        // indices, and result_.instance has the cluster -> target mapping.
        gtspTraceEnabled() = trace_;
        if (trace_) { traceInstance(); traceDistanceMatrix(); }
        if (!distance_matrix_file_.empty()) writeDistanceMatrixCsv(distance_matrix_file_);

        // --- 3. every enabled rule, in enum order for reproducibility ------
        const ros::WallTime t_gtsp = ros::WallTime::now();
        addRun(InsertionRule::NEAREST,  "nearest",  use_nearest_);
        addRun(InsertionRule::FARTHEST, "farthest", use_farthest_);
        addRun(InsertionRule::CHEAPEST, "cheapest", use_cheapest_);

        for (size_t r = 0; r < result_.runs.size(); ++r) {
            LocalVisTSPRun& run = result_.runs[r];

            run.tour = insertionTour(inst, run.rule);
            if (!run.tour.feasible || !validateTour(inst, run.tour)) {
                // Cannot normally happen: buildCoverageTourInstance() has
                // already guaranteed every cluster holds a node reachable from
                // the depot, and all survivors share the depot's component, so
                // every pairwise cost is finite. Reaching here means the
                // instance and the algorithms disagree, which is a bug, not a
                // hard problem instance.
                std::cerr << "[LocalVisTSP] Error: " << run.name
                          << " insertion produced no valid tour on an instance"
                          << " that was already checked feasible." << std::endl;
                continue;
            }
            run.built = true;
            run.construction_cost = run.tour.cost;
            run.improved_cost     = run.tour.cost;

            if (use_two_opt_) {
                // D5: 2-opt means the generalized RP1 form. The fixed-node
                // variant (plan 2.5a) is implemented and reachable by passing
                // false, but is not wired to a flag -- say so if the ablation
                // is ever wanted.
                run.two_opt_ran = true;
                run.two_opt_improved = twoOpt(inst, run.tour, /*generalized=*/true);
                if (!validateTour(inst, run.tour)) {
                    std::cerr << "[LocalVisTSP] Error: the tour from " << run.name
                              << " insertion failed validation after 2-opt; its"
                              << " reported gains did not match the tour."
                              << std::endl;
                    run.built = false;
                    continue;
                }
                run.improved_cost = run.tour.cost;
            }

            if (trace_) traceTour(run);
        }

        // --- 4. keep the cheapest ------------------------------------------
        // Strict <, scanning in order, so ties keep the earlier rule and the
        // choice is reproducible (the same reasoning as plan 5.2).
        for (size_t r = 0; r < result_.runs.size(); ++r) {
            if (!result_.runs[r].built) continue;
            if (result_.best < 0 ||
                result_.runs[r].improved_cost <
                    result_.runs[result_.best].improved_cost) {
                result_.best = static_cast<int>(r);
            }
        }
        // The GTSP phase ends here: construction, 2-opt and choosing a winner
        // are all pure combinatorics over the cost matrix.
        result_.gtsp_seconds = (ros::WallTime::now() - t_gtsp).toSec();

        if (result_.best < 0) {
            std::cerr << "[LocalVisTSP] Error: no enabled rule produced a"
                      << " feasible tour." << std::endl;
            result_.total_seconds = (ros::WallTime::now() - t_begin).toSec();
            return false;
        }

        // --- 5. expand, then smooth per leg --------------------------------
        const ros::WallTime t_expand = ros::WallTime::now();
        result_.path = expandTour(result_.runs[result_.best].tour,
                                  result_.instance,
                                  planner_.getGraph(),
                                  &result_.stop_indices);
        if (result_.path.empty()) {
            std::cerr << "[LocalVisTSP] Error: the best tour did not expand into"
                      << " a path." << std::endl;
            result_.expand_seconds = (ros::WallTime::now() - t_expand).toSec();
            result_.total_seconds  = (ros::WallTime::now() - t_begin).toSec();
            return false;
        }

        if (planner_.getShortcutting()) {
            smoothPerLeg();
        }
        result_.expand_seconds = (ros::WallTime::now() - t_expand).toSec();

        result_.total_seconds = (ros::WallTime::now() - t_begin).toSec();
        result_.solved = true;
        return true;
    }

private:
    /**
     * @brief The legend that makes algorithms/GTSP.h's trace readable, plus the
     *        two instance properties that explain most "why are the rules
     *        identical?" questions.
     *
     * GTSP.h prints cluster and node indices because it is index-only by
     * design. This turns them back into targets.
     *
     * IT ALSO COUNTS SHARED CONFIGURATIONS. Under D3 a configuration seeing
     * several targets becomes one node per target, joined at cost 0. When that
     * happens a lot -- one vantage point covering most targets -- all three
     * rules are FORCED to the same tour: the zero-cost glue makes every rule
     * place the copies together, and there is little left to disagree about.
     * That is a property of the instance, not a bug in the rules, and the two
     * counts below are what tell the two apart.
     */
    void traceInstance() const {
        const CoverageTourInstance& ci = result_.instance;
        const GTSPInstance& inst = ci.gtsp;

        std::cerr << "\n[LocalVisTSP trace] instance: " << inst.clusters.size()
                  << " clusters over " << inst.cost.size() << " nodes, depot node "
                  << inst.depot << std::endl;
        for (size_t h = 0; h < inst.clusters.size(); ++h) {
            const int target = (h < ci.cluster_target.size()) ? ci.cluster_target[h] : -1;
            std::cerr << "[LocalVisTSP trace]   cluster " << h << " -> ";
            if (target < 0) std::cerr << "the DEPOT (start configuration)";
            else            std::cerr << "target " << target;
            std::cerr << ", " << inst.clusters[h].size() << " node(s):";
            for (size_t a = 0; a < inst.clusters[h].size(); ++a) {
                const int v = inst.clusters[h][a];
                std::cerr << " " << v;
                if (v < static_cast<int>(ci.node_vertex.size())) {
                    std::cerr << "(cfg " << ci.node_vertex[v] << ")";
                }
            }
            std::cerr << std::endl;
        }

        // How many configurations serve more than one target. Each such
        // configuration is the zero-cost glue described above.
        std::map<int, int> per_vertex;
        for (size_t v = 0; v < ci.node_vertex.size(); ++v) ++per_vertex[ci.node_vertex[v]];
        int shared = 0, most = 0;
        for (std::map<int, int>::const_iterator it = per_vertex.begin();
             it != per_vertex.end(); ++it) {
            if (it->second > 1) ++shared;
            if (it->second > most) most = it->second;
        }
        std::cerr << "[LocalVisTSP trace]   " << per_vertex.size()
                  << " distinct configuration(s); " << shared
                  << " of them serve more than one target, the busiest serving "
                  << most << "." << std::endl;
        if (most >= static_cast<int>(inst.clusters.size()) - 1 &&
            inst.clusters.size() > 1) {
            std::cerr << "[LocalVisTSP trace]   NOTE: one configuration sees EVERY"
                      << " target, so all three rules are forced to the same tour."
                      << std::endl;
        }
    }

    /**
     * @brief Rows and columns of the distance matrix, shared by the printout and
     *        the CSV so the two always label configurations identically.
     *
     * `order` lists the closure indices of the configurations the instance uses,
     * in the order of their first GTSP node: the depot first, then grouped by the
     * first target that credits each. Position a in `order` is labelled "S" for
     * a == 0 and "c<a>" otherwise.
     */
    struct MatrixLayout {
        std::vector<int> order;                  ///< closure indices, depot first
        std::vector<std::vector<int>> sees;      ///< by closure index: targets seen

        std::string label(int a) const {
            if (a == 0) return "S";
            std::ostringstream os;
            os << "c" << a;
            return os.str();
        }
        /// The targets closure index c sees, as "t0<sep>2<sep>5", or "none".
        std::string targetList(int c, const char* sep) const {
            if (sees[c].empty()) return "none";
            std::ostringstream os;
            for (size_t k = 0; k < sees[c].size(); ++k) os << (k ? sep : "t") << sees[c][k];
            return os.str();
        }
    };

    MatrixLayout matrixLayout() const {
        const CoverageTourInstance& ci = result_.instance;
        const size_t n = ci.closure.nodes.size();
        MatrixLayout layout;
        layout.sees.assign(n, std::vector<int>());
        std::vector<char> listed(n, 0);
        for (size_t node = 0; node < ci.node_vertex.size(); ++node) {
            const int c = ci.node_vertex[node];
            if (c < 0 || c >= static_cast<int>(n)) continue;
            if (ci.node_target[node] >= 0) layout.sees[c].push_back(ci.node_target[node]);
            if (!listed[c]) { listed[c] = 1; layout.order.push_back(c); }
        }
        return layout;
    }

    /**
     * @brief Writes the distance matrix to `path` as CSV, overwriting it.
     *
     * Made to be read in a spreadsheet: the first row and the first column name
     * the configurations, so cell (row R, column C) is the roadmap shortest-path
     * cost from R to C. The names are the printout's labels with the targets
     * each one sees -- "S (start)", "c1 (t0)", "c2 (t0+t2)" -- with '+' between
     * targets because ',' is the CSV separator. The diagonal is 0, an unreachable
     * pair is "inf", and the units are the weighted joint metric (see
     * traceDistanceMatrix()).
     *
     * @return false, after logging why, if the file cannot be written. The tour
     *         is unaffected either way.
     */
    bool writeDistanceMatrixCsv(const std::string& path) const {
        const SubsetClosure& cl = result_.instance.closure;
        const MatrixLayout layout = matrixLayout();
        const int m = static_cast<int>(layout.order.size());
        if (m == 0) return false;

        std::ofstream f(path, std::ios::trunc);
        if (!f) {
            std::cerr << "[LocalVisTSP] Error: cannot write the distance matrix to "
                      << path << std::endl;
            return false;
        }
        auto name = [&](int a) -> std::string {
            if (a == 0) return "S (start)";
            return layout.label(a) + " (" + layout.targetList(layout.order[a], "+") + ")";
        };

        f << "from \\ to";
        for (int b = 0; b < m; ++b) f << ',' << name(b);
        f << '\n';
        f << std::fixed << std::setprecision(6);
        for (int a = 0; a < m; ++a) {
            f << name(a);
            for (int b = 0; b < m; ++b) {
                const double d = cl.cost[layout.order[a]][layout.order[b]];
                f << ',';
                if (a == b)                                             f << 0.0;
                else if (d >= std::numeric_limits<double>::infinity()) f << "inf";
                else                                                    f << d;
            }
            f << '\n';
        }
        f.flush();
        if (!f) {
            std::cerr << "[LocalVisTSP] Error: writing the distance matrix to " << path
                      << " failed part-way." << std::endl;
            return false;
        }
        std::cerr << "[LocalVisTSP] Distance matrix (" << m << " x " << m
                  << ") written to " << path << std::endl;
        return true;
    }

    /**
     * @brief Prints the distance matrix the GTSP rules see, as a labelled table,
     *        followed by a few numbers that say whether it is sensible.
     *
     * OVER CONFIGURATIONS, NOT GTSP NODES. The GTSP matrix (instance.gtsp.cost)
     * has one row per (configuration, target) pair, so a configuration seeing
     * three targets appears three times with 0 between its copies. Those rows
     * carry no information beyond the configuration's own, so the table is the
     * metric closure restricted to the configurations the instance actually
     * uses -- every GTSP entry is one of its cells, or 0 between copies.
     *
     * ORDER AND LABELS. Rows follow the order of the configurations' first GTSP
     * node: S (the start, i.e. the depot) first, then grouped by the first target
     * that credits each one. Each configuration gets a short label c<i>, and a
     * legend line naming its roadmap vertex and every target it sees. Wide tables
     * are printed in column blocks so a terminal does not wrap them.
     *
     * UNITS are those of every roadmap edge weight: ValidityChecker::distance(),
     * the weighted joint metric of common/JointMetric.h -- not metres.
     *
     * THE SUMMARY. Besides the range of the entries:
     *   - asymmetry, max |c(i,j) - c(j,i)|, which should be ~0 since the roadmap
     *     is undirected;
     *   - DETOUR, the roadmap cost of each pair divided by the straight-line
     *     distance between the two configurations in the same metric. 1.00 means
     *     the roadmap joins them as well as a straight edge would; large values
     *     mean the shortest roadmap path wanders. The worst pair is named. A
     *     straight edge may of course be in collision, so a detour above 1 is
     *     not by itself a defect -- but a median far above 1 in an open
     *     environment points at a roadmap too sparse to route well.
     */
    void traceDistanceMatrix() const {
        const CoverageTourInstance& ci = result_.instance;
        const SubsetClosure& cl = ci.closure;
        const std::string tag = "[LocalVisTSP trace] ";
        const double inf = std::numeric_limits<double>::infinity();

        const MatrixLayout layout = matrixLayout();
        const std::vector<int>& order = layout.order;
        const std::vector<std::vector<int>>& sees = layout.sees;
        const int m = static_cast<int>(order.size());
        if (m == 0) return;
        auto label = [&](int a) { return layout.label(a); };
        auto targetList = [&](int c) { return layout.targetList(c, ","); };

        std::cerr << "\n" << tag << "distance matrix: " << m
                  << " configurations (S = start/depot), roadmap shortest-path cost"
                  << " in the weighted joint metric" << std::endl;
        for (int a = 0; a < m; ++a) {
            const int c = order[a];
            std::cerr << tag << "  " << std::left << std::setw(5) << label(a)
                      << std::right << "vertex " << std::setw(7) << cl.nodes[c]
                      << "  sees " << (a == 0 && sees[c].empty() ? "-" : targetList(c))
                      << std::endl;
        }

        // --- the table, in blocks of columns ---------------------------------
        const int kBlock = 12;   // columns per block
        const int kCell = 8;     // characters per cell
        const int kRowLabel = 14;
        for (int col0 = 0; col0 < m; col0 += kBlock) {
            const int col1 = std::min(m, col0 + kBlock);
            std::cerr << tag;
            if (m > kBlock) {
                std::cerr << "columns " << label(col0) << ".." << label(col1 - 1) << ":";
            }
            std::cerr << std::endl << tag << std::setw(kRowLabel) << "";
            for (int b = col0; b < col1; ++b) std::cerr << std::setw(kCell) << label(b);
            std::cerr << std::endl;

            for (int a = 0; a < m; ++a) {
                // Row label: the configuration and its targets, cut to fit.
                std::string row = label(a) + " " + (a == 0 ? std::string("start")
                                                            : targetList(order[a]));
                if (static_cast<int>(row.size()) > kRowLabel - 1) {
                    row = row.substr(0, kRowLabel - 2) + "+";
                }
                std::cerr << tag << std::left << std::setw(kRowLabel) << row << std::right;
                for (int b = col0; b < col1; ++b) {
                    const double d = cl.cost[order[a]][order[b]];
                    if (a == b)        std::cerr << std::setw(kCell) << "-";
                    else if (d >= inf) std::cerr << std::setw(kCell) << "inf";
                    else std::cerr << std::setw(kCell) << std::fixed
                                   << std::setprecision(2) << d;
                }
                std::cerr << std::endl;
            }
        }

        // --- is it sensible? ---------------------------------------------------
        std::vector<double> entries, detours;
        double asym = 0.0, worst_detour = 0.0;
        int worst_a = -1, worst_b = -1, unreachable = 0;
        for (int a = 0; a < m; ++a) {
            const std::vector<double> qa = planner_.getGraph().getVertexConfig(cl.nodes[order[a]]);
            for (int b = a + 1; b < m; ++b) {
                const double ab = cl.cost[order[a]][order[b]];
                const double ba = cl.cost[order[b]][order[a]];
                if (ab >= inf || ba >= inf) { ++unreachable; continue; }
                asym = std::max(asym, std::fabs(ab - ba));
                entries.push_back(ab);

                const std::vector<double> qb =
                    planner_.getGraph().getVertexConfig(cl.nodes[order[b]]);
                const double direct = planner_.distance(qa, qb);
                if (direct > 1e-9) {
                    const double r = ab / direct;
                    detours.push_back(r);
                    if (r > worst_detour) { worst_detour = r; worst_a = a; worst_b = b; }
                }
            }
        }
        auto median = [](std::vector<double> v) -> double {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
        };

        std::cerr << std::fixed << std::setprecision(2);
        if (!entries.empty()) {
            std::cerr << tag << "entries: min " << *std::min_element(entries.begin(), entries.end())
                      << "  median " << median(entries)
                      << "  max " << *std::max_element(entries.begin(), entries.end())
                      << "  (" << entries.size() << " pairs";
            if (unreachable) std::cerr << ", " << unreachable << " unreachable";
            std::cerr << "); max asymmetry " << std::setprecision(6) << asym
                      << std::setprecision(2) << std::endl;
        }
        if (!detours.empty()) {
            std::cerr << tag << "detour (roadmap cost / straight-line distance): median "
                      << median(detours) << "  max " << worst_detour << " between "
                      << label(worst_a) << " and " << label(worst_b) << std::endl;
        }
        std::cerr.unsetf(std::ios_base::floatfield);
        std::cerr << std::setprecision(6);
    }

    /// One finished run, as the sequence of TARGETS it visits. This is the line
    /// to compare between rules: two rules agreeing here agree completely.
    void traceTour(const LocalVisTSPRun& run) const {
        const CoverageTourInstance& ci = result_.instance;
        std::cerr << "[LocalVisTSP trace] " << run.name << ": cost "
                  << run.construction_cost;
        if (run.two_opt_ran) {
            std::cerr << " -> " << run.improved_cost << " after 2-opt"
                      << (run.two_opt_improved ? " (improved)" : " (no move taken)");
        }
        std::cerr << "; targets";
        for (size_t a = 0; a < run.tour.stops.size(); ++a) {
            const int v = run.tour.stops[a];
            const int target = (v >= 0 && v < static_cast<int>(ci.node_target.size()))
                             ? ci.node_target[v] : -1;
            std::cerr << "  ";
            if (target < 0) std::cerr << "[start]";
            else            std::cerr << target;
        }
        std::cerr << "  [start]" << std::endl;
    }

    void addRun(InsertionRule rule, const char* name, bool enabled) {
        if (!enabled) return;
        LocalVisTSPRun run;
        run.rule = rule;
        run.name = name;
        result_.runs.push_back(run);
    }

    /**
     * @brief Shortcut each leg separately, with the tour's stops pinned.
     *
     * WHY NOT JUST SMOOTH THE PATH. PathSmoother::smoothPath() runs a Dijkstra
     * over ALL pairs of waypoints and takes any collision-free straight line,
     * so on a whole tour it cuts straight past the observation configurations
     * -- the very stops the tour exists to visit. Handing it one leg at a time,
     * with the stops as the legs' endpoints, makes that impossible: smoothPath()
     * reconstructs from the last index back to the first, so it always keeps
     * both endpoints of what it is given.
     *
     * Shortcutting here is pure improvement, never a feasibility step: every
     * leg is already a valid roadmap walk (plan 1.1), so nothing needs an RRT
     * fallback. (The planned RRT shortcut augmentation, plan 6.2, is deferred.)
     *
     * A collapsed run of split copies has two equal consecutive stop indices,
     * which is an empty leg and is skipped -- so a configuration serving
     * several targets is pinned once and serves them all.
     */
    void smoothPerLeg() {
        const std::vector<std::vector<double> >& path = result_.path;
        const std::vector<int>& stops = result_.stop_indices;
        if (stops.empty() || path.size() < 3) return;

        std::vector<std::vector<double> > out;
        std::vector<int> out_stops;

        out.push_back(path[stops[0]]);      // the depot; stops[0] is always 0
        out_stops.push_back(0);

        const int num_stops = static_cast<int>(stops.size());
        for (int k = 0; k < num_stops; ++k) {
            const int begin = stops[k];
            // The last leg closes the cycle, ending at the final waypoint --
            // the depot again -- which is not a new stop.
            const int end = (k + 1 < num_stops) ? stops[k + 1]
                                                : static_cast<int>(path.size()) - 1;

            if (end <= begin) {
                // Collapsed copies: no motion between these two stops.
                if (k + 1 < num_stops) {
                    out_stops.push_back(static_cast<int>(out.size()) - 1);
                }
                continue;
            }

            std::vector<std::vector<double> > leg(path.begin() + begin,
                                                  path.begin() + end + 1);
            const std::vector<std::vector<double> > smoothed =
                planner_.getSmoother().smoothPath(leg);

            // smoothed[0] is the stop we are already standing on.
            for (size_t a = 1; a < smoothed.size(); ++a) {
                out.push_back(smoothed[a]);
            }
            if (k + 1 < num_stops) {
                out_stops.push_back(static_cast<int>(out.size()) - 1);
            }
        }

        result_.path.swap(out);
        result_.stop_indices.swap(out_stops);
    }

    VisibilityPlannerBase& planner_;

    bool use_nearest_  = true;
    bool use_farthest_ = true;
    bool use_cheapest_ = true;
    bool use_two_opt_  = true;
    bool trace_        = false;
    std::string distance_matrix_file_;

    CoverageTourParams tour_params_;
    LocalVisTSPResult  result_;
};

} // namespace visual_planner
