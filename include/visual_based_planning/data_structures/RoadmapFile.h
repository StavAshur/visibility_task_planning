#pragma once

/**
 * @file RoadmapFile.h
 * @brief On-disk format of VisPRM's INITIAL batch roadmap (2026-12-08).
 *
 * WHAT IS STORED. Only the roadmap VisPRMPlanner::buildInitialRoadmap() grows
 * before a query looks at any target: its configurations and the edges that
 * passed validation. Nothing a query adds afterwards -- the start, goal
 * configurations, VisualIK snaps, expansion samples -- is ever in the file,
 * because the planner saves right after the build, while the graph holds
 * nothing else. A loaded roadmap therefore still has to have its goals found:
 * the query credits its vertices with the targets they see by the ordinary
 * roadmap scan, exactly as it would a freshly built one, and then searches.
 *
 * NOT STORED, recomputed on load: each vertex's end-effector pose (forward
 * kinematics) and each edge's weight (ValidityChecker::distance(), so it follows
 * the CURRENT planner/weighted_distance). Both are functions of the stored
 * configurations, so recomputing them cannot disagree with the scene.
 *
 * THE SCENARIO RECORD. Edge validity holds only for the inputs it was checked
 * against, so the file records them: planning group, joint count, workspace
 * bounds, obstacle boxes, collision-check resolution, edge validation method,
 * the kNN k the build connected with, and the vertex count (which must equal
 * the current prm/initial_roadmap_size). readRoadmapFile() REFUSES a file whose
 * record differs, naming every difference -- a roadmap from another scene would
 * otherwise route tours straight through obstacles. Not recorded, and therefore
 * the user's responsibility: the robot model itself (URDF/SRDF, padding,
 * allowed-collision matrix).
 *
 * FORMAT. Native-endian binary, for the machine that wrote it: an 8-byte magic,
 * a version, the scenario record, the configurations, the edges, an end marker.
 * Doubles are written bit-exact, so a loaded roadmap is the saved one.
 *
 * This header knows nothing of the graph or the planner; it moves plain data.
 * VisPRMPlanner converts to and from GraphManager.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../common/Types.h"

namespace visual_planner {

/// Everything edge validity depends on that the file can check. See the file comment.
struct RoadmapScenario {
    std::string group_name;
    uint32_t dof = 0;                     ///< joints per configuration
    BoundingBox workspace_bounds{};
    std::vector<BoundingBox> obstacles;   ///< any order; compared order-independently
    double resolution = 0.0;              ///< collision-check step along an edge
    int32_t edge_validation_method = 0;   ///< EdgeCheckMode as int
    int32_t num_neighbors = 0;            ///< k the batch build connected with
    uint64_t num_vertices = 0;            ///< = prm/initial_roadmap_size
};

/// The roadmap itself. Edge endpoints are indices into `configs`.
struct RoadmapData {
    std::vector<std::vector<double>> configs;
    std::vector<std::pair<uint32_t, uint32_t>> edges;
};

namespace roadmap_file_detail {

static const char kMagic[8] = {'P', 'R', 'M', 'I', 'N', 'I', 'T', '\x01'};
/// Bump on any layout change; older files are then refused rather than misread.
static const uint32_t kVersion = 1;
static const uint32_t kEndMarker = 0x504D4452u;   // "RDMP"
/// Parameters come from the same YAML, so they match exactly; obstacle boxes are
/// recomputed from the scene and may differ in the last bits.
static const double kParamTol = 1e-9;
static const double kObstacleTol = 1e-6;
/// Sanity bounds so a corrupt file cannot request absurd allocations.
static const uint64_t kMaxVertices = 100000000ull;
static const uint64_t kMaxEdges = 2000000000ull;
static const uint32_t kMaxDof = 64;

template <typename T> inline void put(std::ostream& o, T v) {
    o.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T> inline bool get(std::istream& i, T& v) {
    i.read(reinterpret_cast<char*>(&v), sizeof(T));
    return static_cast<bool>(i);
}
inline void putBox(std::ostream& o, const BoundingBox& b) {
    put(o, b.x_min); put(o, b.x_max); put(o, b.y_min);
    put(o, b.y_max); put(o, b.z_min); put(o, b.z_max);
}
inline bool getBox(std::istream& i, BoundingBox& b) {
    return get(i, b.x_min) && get(i, b.x_max) && get(i, b.y_min) &&
           get(i, b.y_max) && get(i, b.z_min) && get(i, b.z_max);
}
inline bool sameBox(const BoundingBox& a, const BoundingBox& b, double tol) {
    return std::fabs(a.x_min - b.x_min) <= tol && std::fabs(a.x_max - b.x_max) <= tol &&
           std::fabs(a.y_min - b.y_min) <= tol && std::fabs(a.y_max - b.y_max) <= tol &&
           std::fabs(a.z_min - b.z_min) <= tol && std::fabs(a.z_max - b.z_max) <= tol;
}
inline std::string boxStr(const BoundingBox& b) {
    std::ostringstream os;
    os << "[" << b.x_min << "," << b.x_max << "] x [" << b.y_min << "," << b.y_max
       << "] x [" << b.z_min << "," << b.z_max << "]";
    return os.str();
}
/// Canonical order, so the record does not depend on how the scene lists objects.
inline std::vector<BoundingBox> sorted(std::vector<BoundingBox> v) {
    std::sort(v.begin(), v.end(), [](const BoundingBox& a, const BoundingBox& b) {
        if (a.x_min != b.x_min) return a.x_min < b.x_min;
        if (a.y_min != b.y_min) return a.y_min < b.y_min;
        if (a.z_min != b.z_min) return a.z_min < b.z_min;
        if (a.x_max != b.x_max) return a.x_max < b.x_max;
        if (a.y_max != b.y_max) return a.y_max < b.y_max;
        return a.z_max < b.z_max;
    });
    return v;
}

}  // namespace roadmap_file_detail

/**
 * @brief Writes `data` and its scenario record to `path`, overwriting it.
 * @param error On failure, why.
 * @return false if the file cannot be opened or written completely.
 */
inline bool writeRoadmapFile(const std::string& path, const RoadmapScenario& sc,
                             const RoadmapData& data, std::string& error) {
    namespace d = roadmap_file_detail;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { error = "cannot open " + path + " for writing"; return false; }

    out.write(d::kMagic, sizeof(d::kMagic));
    d::put<uint32_t>(out, d::kVersion);

    d::put<uint32_t>(out, static_cast<uint32_t>(sc.group_name.size()));
    out.write(sc.group_name.data(), sc.group_name.size());
    d::put<uint32_t>(out, sc.dof);
    d::putBox(out, sc.workspace_bounds);
    const std::vector<BoundingBox> obst = d::sorted(sc.obstacles);
    d::put<uint64_t>(out, obst.size());
    for (const BoundingBox& b : obst) d::putBox(out, b);
    d::put<double>(out, sc.resolution);
    d::put<int32_t>(out, sc.edge_validation_method);
    d::put<int32_t>(out, sc.num_neighbors);
    d::put<uint64_t>(out, sc.num_vertices);

    d::put<uint64_t>(out, data.configs.size());
    for (const auto& q : data.configs) {
        for (double x : q) d::put<double>(out, x);
    }
    d::put<uint64_t>(out, data.edges.size());
    for (const auto& e : data.edges) {
        d::put<uint32_t>(out, e.first);
        d::put<uint32_t>(out, e.second);
    }
    d::put<uint32_t>(out, d::kEndMarker);

    out.flush();
    if (!out) {
        error = "writing " + path + " failed part-way (disk full?); the file is incomplete "
                "and will be refused on load";
        return false;
    }
    return true;
}

/**
 * @brief Reads `path` into `data`, all-or-nothing, after checking its scenario
 *        record against `current`.
 *
 * @param current The scenario of THIS run. Its num_vertices is the vertex count
 *        the run wants (prm/initial_roadmap_size).
 * @param data    Replaced only on success.
 * @param error   On failure: every scenario difference (one per line), or the
 *                first structural defect.
 * @return true if the file is a complete, valid roadmap for `current`.
 */
inline bool readRoadmapFile(const std::string& path, const RoadmapScenario& current,
                            RoadmapData& data, std::string& error) {
    namespace d = roadmap_file_detail;
    std::ifstream in(path, std::ios::binary);
    if (!in) { error = "cannot open " + path; return false; }

    char magic[sizeof(d::kMagic)];
    in.read(magic, sizeof(magic));
    if (!in || !std::equal(magic, magic + sizeof(magic), d::kMagic)) {
        error = path + " is not an initial-roadmap file";
        return false;
    }
    uint32_t version = 0;
    if (!d::get(in, version) || version != d::kVersion) {
        error = path + " has format version " + std::to_string(version) +
                ", this code reads version " + std::to_string(d::kVersion) +
                "; build and save the roadmap again";
        return false;
    }

    // --- scenario record ------------------------------------------------------
    RoadmapScenario f;
    uint32_t name_len = 0;
    uint64_t n_obst = 0;
    bool ok = d::get(in, name_len) && name_len < 4096;
    if (ok) {
        f.group_name.resize(name_len);
        in.read(&f.group_name[0], name_len);
        ok = static_cast<bool>(in);
    }
    ok = ok && d::get(in, f.dof) && d::getBox(in, f.workspace_bounds) &&
         d::get(in, n_obst) && n_obst < 10000000ull;
    if (ok) {
        f.obstacles.resize(static_cast<size_t>(n_obst));
        for (BoundingBox& b : f.obstacles) ok = ok && d::getBox(in, b);
    }
    ok = ok && d::get(in, f.resolution) && d::get(in, f.edge_validation_method) &&
         d::get(in, f.num_neighbors) && d::get(in, f.num_vertices);
    if (!ok) {
        error = path + ": the scenario record is unreadable (truncated or corrupt file)";
        return false;
    }

    std::ostringstream diff;
    if (f.group_name != current.group_name)
        diff << "\n  planning group: file '" << f.group_name << "', now '"
             << current.group_name << "'";
    if (f.dof != current.dof)
        diff << "\n  joints per configuration: file " << f.dof << ", now " << current.dof;
    if (!d::sameBox(f.workspace_bounds, current.workspace_bounds, d::kParamTol))
        diff << "\n  workspace bounds: file " << d::boxStr(f.workspace_bounds) << ", now "
             << d::boxStr(current.workspace_bounds);
    const std::vector<BoundingBox> now_obst = d::sorted(current.obstacles);
    if (f.obstacles.size() != now_obst.size()) {
        diff << "\n  obstacle count: file " << f.obstacles.size() << ", now " << now_obst.size();
    } else {
        size_t differing = 0, first = 0;
        for (size_t i = 0; i < now_obst.size(); ++i) {
            if (!d::sameBox(f.obstacles[i], now_obst[i], d::kObstacleTol)) {
                if (differing == 0) first = i;
                ++differing;
            }
        }
        if (differing > 0)
            diff << "\n  " << differing << " obstacle box(es) differ; e.g. file "
                 << d::boxStr(f.obstacles[first]) << ", now " << d::boxStr(now_obst[first]);
    }
    if (std::fabs(f.resolution - current.resolution) > d::kParamTol)
        diff << "\n  resolution: file " << f.resolution << ", now " << current.resolution;
    if (f.edge_validation_method != current.edge_validation_method)
        diff << "\n  prm/edge_validation_method: file " << f.edge_validation_method
             << ", now " << current.edge_validation_method;
    if (f.num_neighbors != current.num_neighbors)
        diff << "\n  prm/num_neighbors: file " << f.num_neighbors << ", now "
             << current.num_neighbors;
    if (f.num_vertices != current.num_vertices)
        diff << "\n  vertex count: file " << f.num_vertices
             << ", prm/initial_roadmap_size now " << current.num_vertices;
    if (!diff.str().empty()) {
        error = path + " was built for a different scenario:" + diff.str();
        return false;
    }

    // --- configurations and edges --------------------------------------------
    RoadmapData r;
    uint64_t n_cfg = 0, n_edges = 0;
    if (!d::get(in, n_cfg) || n_cfg != f.num_vertices || n_cfg > d::kMaxVertices ||
        f.dof == 0 || f.dof > d::kMaxDof) {
        error = path + ": bad configuration count or joint count";
        return false;
    }
    r.configs.assign(static_cast<size_t>(n_cfg), std::vector<double>(f.dof));
    for (auto& q : r.configs) {
        for (double& x : q) {
            if (!d::get(in, x)) { error = path + ": configurations truncated"; return false; }
        }
    }
    if (!d::get(in, n_edges) || n_edges > d::kMaxEdges) {
        error = path + ": bad edge count";
        return false;
    }
    r.edges.resize(static_cast<size_t>(n_edges));
    for (auto& e : r.edges) {
        if (!d::get(in, e.first) || !d::get(in, e.second)) {
            error = path + ": edges truncated";
            return false;
        }
        if (e.first >= n_cfg || e.second >= n_cfg || e.first == e.second) {
            error = path + ": edge (" + std::to_string(e.first) + ", " +
                    std::to_string(e.second) + ") is not between two distinct vertices";
            return false;
        }
    }
    uint32_t end = 0;
    if (!d::get(in, end) || end != d::kEndMarker) {
        error = path + ": missing end marker (truncated or corrupt file)";
        return false;
    }
    data = std::move(r);
    return true;
}

}  // namespace visual_planner
