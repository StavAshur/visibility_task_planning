#pragma once

#include <cerrno>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "tsp2d/Config.h"
#include "tsp2d/Evaluate.h"
#include "tsp2d/Problem.h"

/**
 * @file Output.h
 * @brief Everything the harness writes: per-seed reproduction files, one tour
 *        file per algorithm, and the results CSV.
 *
 * Layout under output_dir:
 *     results.csv                    one row per (seed, algorithm)
 *     seed_<s>/config_used.txt       rerunning this reproduces the instance
 *     seed_<s>/targets.txt           "x y"
 *     seed_<s>/viewpoints.txt        "x y source"
 *     seed_<s>/tour_<algorithm>.txt  see writeTour()
 * scripts/plot_tour.py and scripts/summarize.py read these.
 */

namespace tsp2d {

/// mkdir -p. C++14 has no <filesystem>, and the container's GCC 7 only an
/// experimental one, so this is POSIX.
inline bool makeDirs(const std::string& path) {
    std::string partial;
    for (size_t i = 0; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '/') {
            if (!partial.empty() && ::mkdir(partial.c_str(), 0755) != 0 && errno != EEXIST) {
                std::cerr << "[Output] Error: cannot create directory '" << partial
                          << "'." << std::endl;
                return false;
            }
        }
        if (i < path.size()) partial += path[i];
    }
    return true;
}

/**
 * @brief A config that reproduces this seed's instance exactly: the points are
 *        pinned to the files just written, the depot to its coordinates, and
 *        every path made absolute.
 */
inline bool writeConfigUsed(const std::string& path, const RunConfig& cfg, unsigned seed,
                            const PointSet& pts, const std::string& seed_dir) {
    std::ofstream os(path.c_str());
    if (!os) {
        std::cerr << "[Output] Error: cannot write '" << path << "'." << std::endl;
        return false;
    }
    os << std::setprecision(17);
    os << "# Reproduces seed " << seed << " of " << cfg.source << "\n";
    os << "env                 " << cfg.env_file << "\n";
    os << "seeds               " << seed << " " << seed << "\n";
    os << "view_radius         " << cfg.view_radius << "\n";
    os << "targets             file " << seed_dir << "/targets.txt\n";
    os << "viewpoints          file " << seed_dir << "/viewpoints.txt\n";
    os << "depot               " << pts.depot.x << " " << pts.depot.y << "\n";
    os << "max_sample_attempts " << cfg.max_sample_attempts << "\n";
    os << "algorithms         ";
    for (size_t a = 0; a < cfg.algorithms.size(); ++a) os << " " << cfg.algorithms[a];
    os << "\n";
    os << "output_dir          " << seed_dir << "/rerun\n";
    os << "trace               " << (cfg.trace ? "true" : "false") << "\n";
    return static_cast<bool>(os);
}

/**
 * @brief One algorithm's tour:
 *     # algorithm <name> valid <0|1> cost <c>
 *     stop <point_index> <x> <y>     in visiting order, depot first
 *     path <x> <y>                   the full closed polyline, depot to depot
 * Nothing is written for a solver that produced no stops.
 */
inline bool writeTour(const std::string& path, const std::string& name,
                      const Problem2D& pb, const Solution& sol, const Evaluation& ev) {
    std::ofstream os(path.c_str());
    if (!os) {
        std::cerr << "[Output] Error: cannot write '" << path << "'." << std::endl;
        return false;
    }
    os << std::setprecision(17);
    os << "# algorithm " << name << " valid " << (ev.valid ? 1 : 0) << " cost "
       << ev.cost << "\n";
    const std::vector<int>& s = sol.stops;
    for (size_t a = 0; a < s.size(); ++a) {
        const Point& p = pb.closure->points[s[a]];
        os << "stop " << s[a] << " " << p.x << " " << p.y << "\n";
    }
    const size_t n = s.size();
    for (size_t a = 0; a < n && n > 1; ++a) {
        const std::vector<Point> leg = closurePath(*pb.closure, s[a], s[(a + 1) % n]);
        // Each leg starts where the previous one ended; skip the duplicate.
        for (size_t b = (a == 0 ? 0 : 1); b < leg.size(); ++b) {
            os << "path " << leg[b].x << " " << leg[b].y << "\n";
        }
    }
    return static_cast<bool>(os);
}

/// Column names of results.csv, in order.
inline const char* resultsCsvHeader() {
    return "seed,algorithm,valid,cost,reported_cost,num_targets,num_viewpoints,"
           "num_nodes,num_shared_viewpoints,num_stops,distinct_stops,seconds,error";
}

/// One results.csv row. The error text has commas replaced so the CSV stays flat.
inline void writeResultRow(std::ostream& os, unsigned seed, const std::string& name,
                           const Problem2D& pb, const Solution& sol,
                           const Evaluation& ev, double seconds) {
    std::string err = ev.error;
    for (size_t i = 0; i < err.size(); ++i) {
        if (err[i] == ',') err[i] = ';';
    }
    os << std::setprecision(10);
    os << seed << "," << name << "," << (ev.valid ? 1 : 0) << "," << ev.cost << ","
       << sol.reported_cost << "," << pb.points->targets.size() << ","
       << pb.points->viewpoints.size() << "," << pb.instance->node_point.size() << ","
       << pb.instance->num_shared_viewpoints << "," << ev.num_stops << ","
       << ev.distinct_stops << "," << seconds << "," << err << "\n";
}

} // namespace tsp2d
