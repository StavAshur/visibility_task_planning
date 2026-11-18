#pragma once

#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "tsp2d/Geometry.h"

/**
 * @file Config.h
 * @brief The run configuration: a strict "key value..." text file.
 *
 * STRICT ON PURPOSE. Every key below is required, and an unknown, duplicated or
 * malformed key is an error. A typo must never turn into a default that makes a
 * wrong experiment look like a working one.
 *
 *     env                  <path>              environment file (Environment.h)
 *     seeds                <first> <last>      inclusive range; one instance per seed
 *     view_radius          <R>                 visibility range and sampling disk radius
 *     targets              random <N>  |  file <path>
 *     viewpoints           sample <k>  |  file <path>
 *     depot                <x> <y>     |  random
 *     max_sample_attempts  <n>                 per sampled point, before failing
 *     algorithms           <name> [<name> ...] names from solvers/Registry.h
 *     output_dir           <path>
 *     trace                true | false        GTSP.h's construction trace
 *
 * RELATIVE PATHS resolve against the CONFIG FILE's directory, not the working
 * directory, so a config and the files it names can be moved together. Each
 * seed's config_used.txt is written with absolute paths for the same reason.
 *
 * `viewpoints sample <k>` draws k viewpoints per target (PointSets.h).
 * `viewpoints file` is allowed with any `targets` mode; whether every target
 * ends up seen is checked when the instance is built (TourInstance.h).
 */

namespace tsp2d {

struct RunConfig {
    std::string env_file;
    unsigned seed_first = 0;
    unsigned seed_last = 0;
    double view_radius = 0.0;

    bool targets_random = false;
    int num_targets = 0;              ///< when targets_random
    std::string targets_file;         ///< otherwise

    bool viewpoints_sampled = false;
    int viewpoints_per_target = 0;    ///< when viewpoints_sampled
    std::string viewpoints_file;      ///< otherwise

    bool depot_random = false;
    Point depot;                      ///< when !depot_random

    int max_sample_attempts = 0;
    std::vector<std::string> algorithms;
    std::string output_dir;
    bool trace = false;

    std::string source;               ///< the config file itself

    /// True iff some part of the instance depends on the seed. A seed range
    /// over a fully fixed instance would repeat one run, which is refused.
    bool anythingRandom() const {
        return targets_random || viewpoints_sampled || depot_random;
    }
};

namespace config_detail {

inline std::string dirOf(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

inline std::string resolve(const std::string& base_dir, const std::string& p) {
    if (!p.empty() && p[0] == '/') return p;
    return base_dir + "/" + p;
}

inline bool parseBool(const std::string& s, bool& out) {
    if (s == "true")  { out = true;  return true; }
    if (s == "false") { out = false; return true; }
    return false;
}

template <typename T>
inline bool parseNumber(const std::string& s, T& out) {
    std::istringstream is(s);
    std::string rest;
    return (is >> out) && !(is >> rest);
}

} // namespace config_detail

/**
 * @brief Load and validate a run configuration.
 * @return false, having named the offending key or line, on any problem.
 */
inline bool loadRunConfig(const std::string& path, RunConfig& out) {
    using namespace config_detail;
    out = RunConfig();
    out.source = path;

    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "[Config] Error: cannot open '" << path << "'." << std::endl;
        return false;
    }

    // Collect first, then interpret: lets "missing" and "unknown" be reported
    // separately and duplicates be caught before any value is used.
    std::map<std::string, std::vector<std::string> > kv;
    std::map<std::string, int> line_of;
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::istringstream ls(line);
        std::string key;
        if (!(ls >> key)) continue;
        if (kv.count(key)) {
            std::cerr << "[Config] Error: " << path << ":" << line_no << ": key '"
                      << key << "' already given on line " << line_of[key] << "."
                      << std::endl;
            return false;
        }
        std::vector<std::string> vals;
        std::string v;
        while (ls >> v) vals.push_back(v);
        kv[key] = vals;
        line_of[key] = line_no;
    }

    static const char* kKeys[] = {"env", "seeds", "view_radius", "targets",
                                  "viewpoints", "depot", "max_sample_attempts",
                                  "algorithms", "output_dir", "trace"};
    const size_t num_keys = sizeof(kKeys) / sizeof(kKeys[0]);

    bool ok = true;
    for (std::map<std::string, std::vector<std::string> >::const_iterator it = kv.begin();
         it != kv.end(); ++it) {
        bool known = false;
        for (size_t k = 0; k < num_keys; ++k) known = known || it->first == kKeys[k];
        if (!known) {
            std::cerr << "[Config] Error: " << path << ":" << line_of[it->first]
                      << ": unknown key '" << it->first << "'." << std::endl;
            ok = false;
        }
    }
    for (size_t k = 0; k < num_keys; ++k) {
        if (!kv.count(kKeys[k])) {
            std::cerr << "[Config] Error: " << path << ": required key '" << kKeys[k]
                      << "' is missing." << std::endl;
            ok = false;
        }
    }
    if (!ok) return false;

    const std::string base = dirOf(path);
    // Reports a malformed value for `key`, naming its line and expected form.
    auto bad = [&](const std::string& key, const std::string& expected) {
        std::cerr << "[Config] Error: " << path << ":" << line_of[key] << ": '"
                  << key << "' expects " << expected << "." << std::endl;
        return false;
    };

    const std::vector<std::string>& env = kv["env"];
    if (env.size() != 1) return bad("env", "one path");
    out.env_file = resolve(base, env[0]);

    const std::vector<std::string>& seeds = kv["seeds"];
    if (seeds.size() != 2 || !parseNumber(seeds[0], out.seed_first) ||
        !parseNumber(seeds[1], out.seed_last) || out.seed_first > out.seed_last) {
        return bad("seeds", "'<first> <last>' with first <= last");
    }

    const std::vector<std::string>& vr = kv["view_radius"];
    if (vr.size() != 1 || !parseNumber(vr[0], out.view_radius) || !(out.view_radius > 0.0)) {
        return bad("view_radius", "one positive number");
    }

    const std::vector<std::string>& tg = kv["targets"];
    if (tg.size() == 2 && tg[0] == "random") {
        out.targets_random = true;
        if (!parseNumber(tg[1], out.num_targets) || out.num_targets < 1) {
            return bad("targets", "'random <N>' with N >= 1");
        }
    } else if (tg.size() == 2 && tg[0] == "file") {
        out.targets_file = resolve(base, tg[1]);
    } else {
        return bad("targets", "'random <N>' or 'file <path>'");
    }

    const std::vector<std::string>& vp = kv["viewpoints"];
    if (vp.size() == 2 && vp[0] == "sample") {
        out.viewpoints_sampled = true;
        if (!parseNumber(vp[1], out.viewpoints_per_target) || out.viewpoints_per_target < 1) {
            return bad("viewpoints", "'sample <k>' with k >= 1");
        }
    } else if (vp.size() == 2 && vp[0] == "file") {
        out.viewpoints_file = resolve(base, vp[1]);
    } else {
        return bad("viewpoints", "'sample <k>' or 'file <path>'");
    }

    const std::vector<std::string>& dp = kv["depot"];
    if (dp.size() == 1 && dp[0] == "random") {
        out.depot_random = true;
    } else if (dp.size() != 2 || !parseNumber(dp[0], out.depot.x) ||
               !parseNumber(dp[1], out.depot.y)) {
        return bad("depot", "'<x> <y>' or 'random'");
    }

    const std::vector<std::string>& ma = kv["max_sample_attempts"];
    if (ma.size() != 1 || !parseNumber(ma[0], out.max_sample_attempts) ||
        out.max_sample_attempts < 1) {
        return bad("max_sample_attempts", "one integer >= 1");
    }

    out.algorithms = kv["algorithms"];
    if (out.algorithms.empty()) return bad("algorithms", "at least one name");

    const std::vector<std::string>& od = kv["output_dir"];
    if (od.size() != 1) return bad("output_dir", "one path");
    out.output_dir = resolve(base, od[0]);

    const std::vector<std::string>& tr = kv["trace"];
    if (tr.size() != 1 || !parseBool(tr[0], out.trace)) {
        return bad("trace", "'true' or 'false'");
    }

    if (out.seed_last > out.seed_first && !out.anythingRandom()) {
        std::cerr << "[Config] Error: " << path << ": seeds " << out.seed_first
                  << ".." << out.seed_last << " requested, but targets, viewpoints"
                  << " and depot are all fixed, so every seed would be the same"
                  << " instance. Use a single seed." << std::endl;
        return false;
    }
    return true;
}

} // namespace tsp2d
