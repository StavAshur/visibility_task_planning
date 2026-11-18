/**
 * @file tsp2d.cpp
 * @brief The harness executable: one config file in, tours and a results CSV out.
 *
 *     tsp2d <config.txt>
 *
 * For every seed in the config's range: build the point set (sampled or
 * loaded), write the files that reproduce it, compute the travel closure, split
 * into an E-GTSP instance, then run and independently evaluate every listed
 * algorithm. The config format is documented in include/tsp2d/Config.h and the
 * outputs in include/tsp2d/Output.h.
 *
 * FAILURE POLICY. A problem with the config, the environment or an instance
 * (e.g. a target no viewpoint sees) stops the run with a non-zero exit -- a
 * benchmark with a silently missing seed is worse than no benchmark. A solver
 * that fails or fails evaluation does NOT stop the run: its row is written with
 * valid=0 and the reason, the other algorithms still run, and the exit code is
 * non-zero at the end.
 */

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "tsp2d/Config.h"
#include "tsp2d/Environment.h"
#include "tsp2d/Evaluate.h"
#include "tsp2d/Output.h"
#include "tsp2d/PointSets.h"
#include "tsp2d/Problem.h"
#include "tsp2d/TourInstance.h"
#include "tsp2d/TravelMetric.h"
#include "tsp2d/solvers/Registry.h"

using namespace tsp2d;

namespace {

/// Build this seed's points from the config (plan sec. 1). Sampling order is
/// fixed -- depot, targets, viewpoints -- so a seed always means one instance.
bool buildPointSet(const RunConfig& cfg, const Environment& env, unsigned seed,
                   PointSet& pts) {
    Rng rng(seed);

    if (cfg.depot_random) {
        if (!sampleFreePoint(env, rng, cfg.max_sample_attempts, pts.depot)) {
            std::cerr << "[tsp2d] Error: no free point found for the depot." << std::endl;
            return false;
        }
    } else {
        pts.depot = cfg.depot;
        if (!isFree(env, pts.depot)) {
            std::cerr << "[tsp2d] Error: the depot (" << pts.depot.x << ", "
                      << pts.depot.y << ") is not in free space." << std::endl;
            return false;
        }
    }

    if (cfg.targets_random) {
        if (!sampleTargets(env, cfg.num_targets, rng, cfg.max_sample_attempts,
                           pts.targets)) {
            return false;
        }
    } else if (!loadPoints(cfg.targets_file, pts.targets) ||
               !checkAllFree(env, pts.targets, "target")) {
        return false;
    }

    if (cfg.viewpoints_sampled) {
        return sampleViewpoints(env, pts.targets, cfg.viewpoints_per_target,
                                cfg.view_radius, rng, cfg.max_sample_attempts,
                                pts.viewpoints, pts.viewpoint_source);
    }
    if (!loadPoints(cfg.viewpoints_file, pts.viewpoints) ||
        !checkAllFree(env, pts.viewpoints, "viewpoint")) {
        return false;
    }
    pts.viewpoint_source.assign(pts.viewpoints.size(), -1);
    return true;
}

/// GTSP.h's trace speaks in node and cluster indices only (it is index-only by
/// design), so print the legend that turns them back into points and targets.
void printTraceLegend(const TourInstance& inst) {
    std::cerr << "===== node legend: node -> cluster, point (0 = depot,"
              << " i = viewpoint i-1), target =====" << std::endl;
    for (size_t n = 0; n < inst.node_point.size(); ++n) {
        std::cerr << "  node " << n << ": cluster " << inst.gtsp.cluster[n]
                  << ", point " << inst.node_point[n] << ", "
                  << (inst.node_target[n] < 0 ? std::string("DEPOT")
                                              : "target " + std::to_string(inst.node_target[n]))
                  << std::endl;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <config.txt>" << std::endl;
        return 2;
    }

    RunConfig cfg;
    if (!loadRunConfig(argv[1], cfg)) return 1;

    // Every algorithm name is checked before any work is done.
    std::vector<const Solver*> solvers;
    for (size_t a = 0; a < cfg.algorithms.size(); ++a) {
        const Solver* s = findSolver(cfg.algorithms[a]);
        if (!s) {
            std::cerr << "[tsp2d] Error: unknown algorithm '" << cfg.algorithms[a]
                      << "'. Registered:";
            const SolverTable& t = solverRegistry();
            for (size_t i = 0; i < t.size(); ++i) std::cerr << " " << t[i].first;
            std::cerr << std::endl;
            return 1;
        }
        solvers.push_back(s);
    }

    Environment env;
    if (!loadEnvironment(cfg.env_file, env)) return 1;

    if (!makeDirs(cfg.output_dir)) return 1;
    const std::string csv_path = cfg.output_dir + "/results.csv";
    std::ofstream csv(csv_path.c_str());
    if (!csv) {
        std::cerr << "[tsp2d] Error: cannot write '" << csv_path << "'." << std::endl;
        return 1;
    }
    csv << resultsCsvHeader() << "\n";

    visual_planner::gtspTraceEnabled() = cfg.trace;
    int num_invalid = 0;

    for (unsigned seed = cfg.seed_first; ; ++seed) {
        PointSet pts;
        if (!buildPointSet(cfg, env, seed, pts)) {
            std::cerr << "[tsp2d] Error: seed " << seed << ": no instance." << std::endl;
            return 1;
        }

        const std::string seed_dir = cfg.output_dir + "/seed_" + std::to_string(seed);
        if (!makeDirs(seed_dir)) return 1;
        std::ostringstream hdr;
        hdr << "seed " << seed << ", env " << cfg.env_file;
        if (!savePoints(seed_dir + "/targets.txt", pts.targets, "x y  (" + hdr.str() + ")",
                        nullptr) ||
            !savePoints(seed_dir + "/viewpoints.txt", pts.viewpoints,
                        "x y source_target  (" + hdr.str() + ")", &pts.viewpoint_source) ||
            !writeConfigUsed(seed_dir + "/config_used.txt", cfg, seed, pts, seed_dir)) {
            return 1;
        }

        Closure closure;
        if (!buildClosure(env, closurePoints(pts), closure)) return 1;
        TourInstance inst;
        if (!buildTourInstance(env, pts, cfg.view_radius, closure, inst)) {
            std::cerr << "[tsp2d] Error: seed " << seed << ": no tour instance."
                      << std::endl;
            return 1;
        }

        Problem2D pb;
        pb.env = &env;
        pb.points = &pts;
        pb.view_radius = cfg.view_radius;
        pb.closure = &closure;
        pb.instance = &inst;

        std::cout << "seed " << seed << ": " << pts.targets.size() << " targets, "
                  << pts.viewpoints.size() << " viewpoints ("
                  << inst.num_shared_viewpoints << " see 2+ targets), "
                  << inst.node_point.size() << " gtsp nodes" << std::endl;
        if (cfg.trace) printTraceLegend(inst);

        for (size_t a = 0; a < solvers.size(); ++a) {
            const std::string& name = cfg.algorithms[a];
            const auto t0 = std::chrono::steady_clock::now();
            const Solution sol = (*solvers[a])(pb);
            const double seconds = std::chrono::duration<double>(
                                       std::chrono::steady_clock::now() - t0).count();
            const Evaluation ev = evaluate(pb, sol);

            writeResultRow(csv, seed, name, pb, sol, ev, seconds);
            if (!sol.stops.empty()) {
                writeTour(seed_dir + "/tour_" + name + ".txt", name, pb, sol, ev);
            }

            std::cout << "  " << std::left << std::setw(22) << name << std::right;
            if (ev.valid) {
                std::cout << "cost " << std::fixed << std::setprecision(3) << ev.cost
                          << std::defaultfloat << "  stops " << ev.num_stops
                          << "  (" << seconds * 1e3 << " ms)" << std::endl;
            } else {
                ++num_invalid;
                std::cout << "INVALID: " << ev.error << std::endl;
            }
        }

        if (seed == cfg.seed_last) break;   // inclusive range, no overflow at UINT_MAX
    }

    std::cout << "results: " << csv_path << std::endl;
    if (num_invalid > 0) {
        std::cerr << "[tsp2d] Error: " << num_invalid << " result(s) invalid; see the"
                  << " error column of results.csv." << std::endl;
        return 1;
    }
    return 0;
}
