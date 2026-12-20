#pragma once

#include <cstdint>
#include <unordered_set>
#include <utility>

#include "VisibilityPlannerBase.h"
#include "../data_structures/RoadmapFile.h"

namespace visual_planner {

/**
 * @brief Visibility PRM.
 *
 * Builds a roadmap, connects the start configuration into it, and scans both the
 * existing roadmap and newly sampled configurations for one that sees enough of the
 * target ball. When visibility guidance is enabled the goal samples are drawn from
 * the context's visibility structure rather than uniformly, which is what
 * distinguishes VisPRM from a plain PRM.
 *
 * Optionally (prm/initial_roadmap_size > 0) both queries begin by growing the
 * roadmap to a fixed size by batch PRM, with no regard for the targets, so that
 * the paths between goals run through a roadmap built for traversing the
 * environment rather than one only as dense as the visibility search needed.
 * See buildInitialRoadmap().
 *
 * Intended as a base for VisPRM variants; the primitives it is written in terms of
 * live in VisibilityPlannerBase.
 */
class VisPRMPlanner : public VisibilityPlannerBase {
public:
    explicit VisPRMPlanner(std::shared_ptr<PlanningContext> ctx)
        : VisibilityPlannerBase(std::move(ctx)) {}

    /**
     * @brief Plans from the configured start, sampling one if none was set.
     */
    bool plan() override {

        // FIXED-BASE QUERIES ARE REFUSED (PlanVisibilityPath.srv fix_base).
        // The persistent roadmap -- the initial batch roadmap, every vertex earlier
        // queries added, the save/load files -- holds whole-body configurations,
        // each with its own base pose. Connecting a pinned start to it would
        // return a path that moves the base, and since the base pose is continuous
        // there are no stored vertices sharing the start's base to restrict to.
        // Ignoring the flag would therefore hand the real robot an arm trajectory
        // planned for a base motion that never happens, so it is an error.
        //
        // REVISIT (Stav, 2026-12-16): this refusal is provisional. The intended
        // long-run design is a SECOND, AD-HOC roadmap per fixed-base query: an
        // arm-only roadmap grown around the pinned base, kept apart from the
        // persistent whole-body one (and from its initial-roadmap files, which are
        // keyed to the whole-body scenario). Likely needed for the local arm phase
        // of the clustered VisTSP pipeline.
        if (pin_base_) {
            ROS_ERROR("VisPRM does not support fixed-base queries (fix_base): its roadmap "
                      "holds whole-body configurations, so a path through it would move "
                      "the base. Use VisRRT for fixed-base queries.");
            return false;
        }

        // Use member variable start_joint_values_
        if (start_joint_values_.empty()) {
            ROS_WARN("Start joint values not set! Sampling random start configuration...");
            std::vector<double> start_joint_values;
	        bool found_random_start = false;

            while (!found_random_start) {
                start_joint_values = ctx_->sampler_->sampleUniform();
                // A collision-free uniform sample; the base is already inside the
                // workspace bounds (Sampler::sampleUniform). A double-room-only
                // filter used to OVERWRITE this result here, so the random start was
                // never collision-checked; removed 2026-12-20.
                found_random_start = ctx_->validity_checker_->isValid(start_joint_values);
            } 
            return planFrom(start_joint_values);
        }

        return planFrom(start_joint_values_);
    }

protected:
    /**
     * @brief Grows the roadmap to prm_params_.initial_roadmap_size vertices by
     *        batch PRM, before the query looks at any target.
     *
     * WHY. Left to itself, a query grows the roadmap only until it is answered:
     * a coverage query stops the moment every target holds k reachable goals.
     * The roadmap is then exactly as dense as the visibility search happened to
     * need, and the paths between goals -- which are what a tour is made of --
     * are routed through whatever sparse graph existed at that point. Growing a
     * roadmap of a fixed size first, with no regard for the targets, gives the
     * later phases a graph built for traversing the environment.
     *
     * BATCH, NOT INCREMENTAL. All the new configurations are sampled first, the
     * nearest-neighbour index is built once over them, and only then is each
     * one connected to its k nearest in the FINAL set. Incremental insertion
     * would connect vertex i only to its k nearest among the i-1 that came
     * before it, so the earliest vertices, placed in an almost empty space,
     * would take long edges -- expensive to validate and often invalid -- and
     * never look for neighbours again once closer ones arrived. It would also
     * pay one full k-d tree rebuild per vertex (NearestNeighbor::addPoint()).
     *
     * The three phases:
     *   1. SAMPLE. Draw until (target - existing) valid configurations are in
     *      hand. Nothing touches the graph until all of them are, so a failure
     *      here leaves the roadmap exactly as it was.
     *   2. INSERT. Add each as a vertex (with its forward kinematics, which the
     *      coverage scan reads later) and index them all in ONE
     *      NearestNeighbor::addPoints() call.
     *   3. CONNECT. For each NEW vertex u, query its k + 1 nearest -- the +1
     *      because u is in the index itself and comes back as its own nearest
     *      neighbour -- and validate the edge to each. The edge set is the
     *      UNION over vertices, the usual symmetric kNN graph: (u, v) is tried
     *      if v is among u's nearest OR u among v's. A pair is validated at
     *      most once; GraphManager::isEdge() remembers only the edges that
     *      PASSED, so a separate record of tried pairs is what stops a failed
     *      check from being repeated from the other end.
     *
     * NO VISIBILITY WORK HAPPENS HERE. Neither the oracle nor VisualIK is
     * called. The vertices are credited with the targets they see by the
     * ordinary roadmap scan that every query runs after connecting its start
     * (recordVisibleTargets() in planCoverage(), the oracle loop in planFrom()),
     * under the usual snap_fov_on_scan rule.
     *
     * A PERSISTENT ROADMAP. The size is a target, so a roadmap that kept
     * vertices from earlier queries is only topped up, and one that already
     * holds the target is left untouched -- the build is paid once per roadmap,
     * not once per query. When topping up, only the new vertices search for
     * neighbours; an old vertex is attached when it is among a new one's
     * nearest, but does not search again itself.
     *
     * @param respect_locality Draw from sampleLocalUniform(), which confines the
     *        base to the locality disk when one is set (and is plain uniform
     *        sampling otherwise). The coverage query passes true; the
     *        single-target query passes false, matching how it samples its own
     *        expansion. A local run therefore fills its disk -- but the target
     *        counts every vertex the roadmap holds, wherever it stands.
     *
     * SAVE AND LOAD (2026-12-08; prm/initial_roadmap_{save,load}_file, format
     * in data_structures/RoadmapFile.h). A load file REPLACES the three phases
     * above: the roadmap is read, indexed once, and its edge weights recomputed
     * -- no sampling and no edge validation. A save file is written right after
     * a build that started from an EMPTY roadmap, so it holds the initial
     * roadmap and nothing else; goals are never in it and are still found by
     * the query. Both are refused for a locality-confined build (a local run's
     * disk moves with its start, so one file cannot serve them), a load is
     * refused into a non-empty roadmap, and a load that fails -- missing file,
     * different scenario, corrupt -- fails the query; it never falls back to
     * building.
     *
     * @return false, after logging why, if too few valid configurations could
     *         be sampled (100 attempts per vertex wanted) or a requested load
     *         failed. The roadmap is then unchanged. true when the phase is off
     *         or already satisfied. A failed SAVE is logged and does not fail
     *         the query: the roadmap just built is fine, only the file is missing.
     */
    bool buildInitialRoadmap(bool respect_locality) {
        initial_roadmap_seconds_ = 0.0;

        const size_t target = static_cast<size_t>(prm_params_.initial_roadmap_size);
        const size_t existing = graph_.getNumVertices();
        if (target == 0) return true;
        if (existing >= target) {
            ROS_INFO("Initial roadmap: already holds %lu vertices (target %lu); nothing to build.",
                     existing, target);
            return true;
        }

        const std::string& load_file = prm_params_.initial_roadmap_load_file;
        const std::string& save_file = prm_params_.initial_roadmap_save_file;
        if ((!load_file.empty() || !save_file.empty()) && respect_locality && locality_.enabled) {
            ROS_ERROR("Initial roadmap: saving/loading is not supported for a LOCAL run "
                      "(base_locality_radius > 0): its sampling disk moves with the start. "
                      "Clear prm/initial_roadmap_{save,load}_file or run globally. This "
                      "query FAILS.");
            return false;
        }
        if (!load_file.empty()) {
            if (existing != 0) {
                ROS_ERROR("Initial roadmap: cannot load %s into a roadmap that already holds "
                          "%lu vertices (target %lu). This query FAILS.",
                          load_file.c_str(), existing, target);
                return false;
            }
            return loadInitialRoadmap(load_file);
        }

        const ros::WallTime t_begin = ros::WallTime::now();
        const size_t to_add = target - existing;
        const size_t max_attempts = 100 * to_add;
        // Progress is logged in tenths; a build smaller than ten logs none.
        const size_t log_every = std::max<size_t>(to_add / 10, 1);

        ROS_WARN("Initial roadmap: growing from %lu to %lu vertices by batch PRM "
                 "(k = %d, %s sampling).",
                 existing, target, prm_params_.num_neighbors,
                 (respect_locality && locality_.enabled) ? "locality-confined" : "uniform");

        // --- 1. Sample -----------------------------------------------------
        std::vector<std::vector<double>> configs;
        configs.reserve(to_add);
        size_t attempts = 0;
        while (configs.size() < to_add) {
            if (attempts >= max_attempts) {
                ROS_ERROR("Initial roadmap: only %lu valid configurations in %lu attempts "
                          "(wanted %lu). The environment is almost entirely in collision, "
                          "or the sampling bounds are wrong. The roadmap is left unchanged "
                          "and this query FAILS.",
                          configs.size(), attempts, to_add);
                return false;
            }
            ++attempts;
            std::vector<double> q = respect_locality ? sampleLocalUniform()
                                                     : ctx_->sampler_->sampleUniform();
            if (!ctx_->validity_checker_->isValid(q)) continue;
            configs.push_back(std::move(q));
        }
        const double sample_seconds = (ros::WallTime::now() - t_begin).toSec();
        ROS_INFO("Initial roadmap: sampled %lu valid configurations in %lu attempts (%.2f s).",
                 to_add, attempts, sample_seconds);

        // --- 2. Insert and index once ----------------------------------------
        std::vector<VertexDesc> new_ids;
        new_ids.reserve(to_add);
        std::vector<std::pair<std::vector<double>, VertexDesc>> batch;
        batch.reserve(to_add);
        for (const auto& q : configs) {
            const VertexDesc v = graph_.addVertex(q, solveFK(q));
            new_ids.push_back(v);
            batch.emplace_back(q, v);
        }
        nn_.addPoints(batch);
        batch.clear();

        // --- 3. Connect each new vertex to its k nearest in the final set ----
        // Key of an unordered pair. Vertex ids are dense indices far below 2^32.
        auto pair_key = [](VertexDesc a, VertexDesc b) -> uint64_t {
            if (a > b) std::swap(a, b);
            return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        };
        std::unordered_set<uint64_t> tried;
        tried.reserve(to_add * static_cast<size_t>(prm_params_.num_neighbors));

        const size_t query_k = static_cast<size_t>(prm_params_.num_neighbors) + 1;
        size_t edge_checks = 0, edges_added = 0;

        for (size_t i = 0; i < new_ids.size(); ++i) {
            const VertexDesc u = new_ids[i];
            const std::vector<double>& q_u = configs[i];

            for (VertexDesc v : nn_.kNearest(q_u, query_k)) {
                if (v == u) continue;
                if (!tried.insert(pair_key(u, v)).second) continue;

                const std::vector<double> q_v = graph_.getVertexConfig(v);
                ++edge_checks;
                if (validateEdge(q_u, q_v, prm_params_.edge_validation_method)) {
                    graph_.addEdge(u, v, distance(q_u, q_v));
                    ++edges_added;
                }
            }

            if ((i + 1) % log_every == 0) {
                ROS_INFO("Initial roadmap: connected %lu / %lu vertices (%lu edges so far).",
                         i + 1, to_add, edges_added);
            }
        }

        initial_roadmap_seconds_ = (ros::WallTime::now() - t_begin).toSec();

        // The component count is the number this phase exists to improve, so it
        // is printed every time; countConnectedComponents() lists the largest few.
        ROS_WARN("Initial roadmap: %lu vertices, %lu edges in %.2f s "
                 "(%lu edge checks, %.1f%% valid; sampling %.2f s).",
                 graph_.getNumVertices(), graph_.getNumEdges(), initial_roadmap_seconds_,
                 edge_checks, edge_checks ? 100.0 * edges_added / edge_checks : 0.0,
                 sample_seconds);
        graph_.countConnectedComponents(5);

        if (!save_file.empty()) {
            if (existing == 0) {
                saveInitialRoadmap(save_file);
            } else {
                ROS_ERROR("Initial roadmap: NOT saved to %s -- this build topped up a roadmap "
                          "that already held %lu vertices from earlier queries, so the file "
                          "would not be the initial roadmap alone.",
                          save_file.c_str(), existing);
            }
        }
        return true;
    }

    /**
     * @brief The scenario record of THIS run, for RoadmapFile.h. Everything the
     *        validity of the stored edges depends on that can be checked.
     */
    RoadmapScenario currentRoadmapScenario() const {
        RoadmapScenario sc;
        sc.group_name = ctx_->group_name_;
        sc.dof = static_cast<uint32_t>(ctx_->getCurrentJoints().size());
        sc.workspace_bounds = ctx_->workspace_bounds_;
        sc.obstacles = ctx_->obstacle_boxes_;
        sc.resolution = ctx_->resolution_;
        sc.edge_validation_method = static_cast<int32_t>(prm_params_.edge_validation_method);
        sc.num_neighbors = prm_params_.num_neighbors;
        sc.num_vertices = static_cast<uint64_t>(prm_params_.initial_roadmap_size);
        return sc;
    }

    /**
     * @brief Writes the whole current graph to `path` as the initial roadmap.
     *
     * Called only right after a build from empty, when the graph holds the
     * initial roadmap and nothing else. GraphManager::addEdge() stores every
     * edge twice (u-v and v-u), so each unordered pair is written once.
     */
    void saveInitialRoadmap(const std::string& path) {
        const ros::WallTime t0 = ros::WallTime::now();
        RoadmapData data;
        const size_t n = graph_.getNumVertices();
        data.configs.reserve(n);
        for (size_t v = 0; v < n; ++v) data.configs.push_back(graph_.getVertexConfig(v));

        std::unordered_set<uint64_t> seen;
        auto e_range = boost::edges(graph_.G_);
        for (auto it = e_range.first; it != e_range.second; ++it) {
            uint32_t a = static_cast<uint32_t>(boost::source(*it, graph_.G_));
            uint32_t b = static_cast<uint32_t>(boost::target(*it, graph_.G_));
            if (a > b) std::swap(a, b);
            if (seen.insert((static_cast<uint64_t>(a) << 32) | b).second)
                data.edges.emplace_back(a, b);
        }

        RoadmapScenario sc = currentRoadmapScenario();
        sc.num_vertices = n;
        if (n > 0) sc.dof = static_cast<uint32_t>(data.configs.front().size());
        std::string error;
        if (!writeRoadmapFile(path, sc, data, error)) {
            ROS_ERROR("Initial roadmap: NOT saved: %s.", error.c_str());
            return;
        }
        ROS_WARN("Initial roadmap: saved to %s (%lu vertices, %lu edges, %.2f s).",
                 path.c_str(), n, data.edges.size(), (ros::WallTime::now() - t0).toSec());
    }

    /**
     * @brief Replaces the (empty) roadmap with the initial roadmap in `path`.
     *
     * The file is read and checked completely first (readRoadmapFile() is
     * all-or-nothing), so a refused file leaves the graph empty. Then: every
     * vertex is added with its forward kinematics, indexed in ONE
     * NearestNeighbor::addPoints() call, and every edge added with its weight
     * recomputed by distance(). The time taken is reported as the initial
     * roadmap time.
     *
     * @return false, after logging every reason, if the file cannot be used.
     */
    bool loadInitialRoadmap(const std::string& path) {
        const ros::WallTime t0 = ros::WallTime::now();
        RoadmapData data;
        std::string error;
        if (!readRoadmapFile(path, currentRoadmapScenario(), data, error)) {
            ROS_ERROR("Initial roadmap: cannot use the saved roadmap. %s\nThis query FAILS "
                      "(no fallback to building: clear prm/initial_roadmap_load_file to build).",
                      error.c_str());
            return false;
        }

        std::vector<std::pair<std::vector<double>, VertexDesc>> batch;
        batch.reserve(data.configs.size());
        for (const auto& q : data.configs) {
            const VertexDesc v = graph_.addVertex(q, solveFK(q));
            batch.emplace_back(q, v);
        }
        nn_.addPoints(batch);
        batch.clear();
        for (const auto& e : data.edges) {
            graph_.addEdge(e.first, e.second,
                           distance(data.configs[e.first], data.configs[e.second]));
        }

        initial_roadmap_seconds_ = (ros::WallTime::now() - t0).toSec();
        ROS_WARN("Initial roadmap: LOADED from %s: %lu vertices, %lu edges in %.2f s "
                 "(no sampling or edge checks; goals are still searched for).",
                 path.c_str(), data.configs.size(), data.edges.size(),
                 initial_roadmap_seconds_);
        graph_.countConnectedComponents(5);
        return true;
    }

    /**
     * @brief The roadmap search proper, from an explicit start configuration.
     *
     * Grows the initial roadmap first when prm/initial_roadmap_size asks for one;
     * see buildInitialRoadmap().
     */
    bool planFrom(std::vector<double> start_joint_values) {

        if (start_joint_values.empty()) { ROS_ERROR("Start joint values not set!"); return false; }

        if (!buildInitialRoadmap(false)) return false;

        // 1. Add Start Configuration
        root_id_ = addState(start_joint_values);
        checked_vertices_.clear();
	    ROS_WARN("root_id is set to: %zu", root_id_);  

        
        size_t start_num_neighbors = (graph_.getNumVertices() > 100) ? prm_params_.num_neighbors : 
                                                                        prm_params_.num_neighbors * 3 ;
        
        VertexDesc res = connectToGraph(start_joint_values, start_num_neighbors, root_id_);
        
        bool start_cfg_connected = (res != -1);

        std::string success = "SUCCESS";
        std::string failure = "FAILURE";
    
        ROS_WARN("%s connecting start configuration to roadmap", start_cfg_connected ? success.c_str() : failure.c_str());

        if (root_id_ == -1) { ROS_ERROR("Start state is invalid!"); return false; }

        ctx_->robot_state_->setJointGroupPositions(ctx_->group_name_, start_joint_values);
        ctx_->robot_state_->update();
        
        std::vector<VertexDesc> goal_ids;

        ROS_INFO("Starting VisPRM...");
        ros::WallTime start_time = ros::WallTime::now();

        ROS_INFO("Scanning existing roadmap for target visibility...");
        
        // Assuming GraphManager exposes the number of vertices. 
        // If not, use appropriate iterator from your Graph.h
        size_t num_vertices = graph_.getNumVertices(); 
        
        for (size_t i = 0; i < num_vertices; ++i) {
            std::vector<double> q_node = graph_.getVertexConfig(i);

            // Actual Visibility Oracle Check
            // Check if this node actually sees the target
            double vis_score = ctx_->vis_oracle_->checkBallBeamVisibility(graph_.getVertexPose(i), target_mes_.center, target_mes_.radius);
            
            if (vis_score > ctx_->visibility_threshold_) {
                ROS_INFO("VisPRM: Found existing roadmap node %lu with sufficient visibility (Score: %.2f).", i, vis_score);

                goal_ids.push_back(i);

                // Attempt to find path from Start -> This Node
                std::vector<VertexDesc> path_idx = graph_.shortestPath(root_id_, i);
                if (!path_idx.empty()) {
                    ROS_INFO("VisPRM: Path to existing visible node found!");
                    finalizePath(root_id_, i);
                    return true;
                }
            }
        }

        int goal_count = 0;
        int max_iterations = 1000; // Outer loop limit to avoid infinite run
        for (int iter = 0; iter < max_iterations; ++iter) {
            // ROS_INFO("Number of connected components in roadmap is: %d", graph_.countConnectedComponents(10));
            // ROS_INFO("Number of nodes in roadmap is: %zu", graph_.getNumVertices());

            double elapsed = (ros::WallTime::now() - start_time).toSec();
            if (elapsed > time_cap_) {
                ROS_WARN("VisPRM: Time cap of %d s reached (elapsed: %.2f s). Aborting.", time_cap_, elapsed);
                graph_.exportCCMap();
                return false;
            }

            // 2.1 Sample Goal Configuration
            if ((goal_count < prm_params_.max_goals) || ( graph_.getNumVertices() >= prm_params_.max_size)) {
                // ROS_INFO("Looking for more goal configurations...");
		        // ROS_INFO("goal count is %d but max_goals is %d so looking for more goal configurations", goal_count, prm_params_.max_goals);

                bool found_goal = false;
                std::vector<double> q_goal;

                if (use_visibility_integrity_ ) {
                    if (sampleVisibilityGoal(q_goal)) {
                        found_goal = true;
                        // ROS_INFO("Found a goal configuration");
                        // ROS_INFO(
                        //     "New goal configuration is (%.2f, %.2f, %.2f deg, %.2f deg, %.2f deg, %.2f deg, %.2f deg, %.2f deg, %.2f deg)",
                        //     q_goal[0],
                        //     q_goal[1],
                        //     angles::to_degrees(q_goal[2]),
                        //     angles::to_degrees(q_goal[3]),
                        //     angles::to_degrees(q_goal[4]),
                        //     angles::to_degrees(q_goal[5]),
                        //     angles::to_degrees(q_goal[6]),
                        //     angles::to_degrees(q_goal[7]),
                        //     angles::to_degrees(q_goal[8])
                        // );                    
                    }
                }

                if (found_goal) {

                    bool added = false;
                    VertexDesc g_id;
                    if (!ctx_->validity_checker_->isValid(q_goal))
                        ROS_ERROR("THE GOAL STATE IS INVALID - THIS SHOULD NOT HAPPEN");
                    // Connect to k-NN

                    g_id = connectToGraph(q_goal, prm_params_.num_neighbors);
                    if (g_id != -1) {
                        goal_ids.push_back(g_id);
                        goal_count++;
                        ROS_INFO("Connected a goal configuration to graph");
                    }


                }
            }



	    // ROS_INFO("Degree of strat vertex:");
	    // graph_.printVertexDegrees(root_id_);


            ROS_INFO("Looking for path in roadmap...");

            // 2.2 Check for Path
            for (auto g_id : goal_ids) {
                //ROS_INFO("Degree of goal vertex %zu:", g_id);
                //graph_.printVertexDegrees(g_id);
                if (graph_.inSameComponent(root_id_, g_id)) {
                    ROS_WARN("VisPRM: the start cfg %zu and goal cfg %zu are in the same connected component", root_id_, g_id);

                    // Check if start is connected to this goal
                    // We use BFS or Dijkstra. Dijkstra is already available.
                    std::vector<VertexDesc> path_idx = graph_.shortestPath(root_id_, g_id);
                    if (!path_idx.empty()) {
                        ROS_WARN("VisPRM: Found solution via visibility integrity!");
                        double elapsed = (ros::WallTime::now() - start_time).toSec();
                        ROS_WARN("VisPRM: success in %.2f seconds", elapsed);
                        finalizePath(root_id_, g_id);
                        return true;
                    }
                // ROS_WARN("VisPRM: No path exists between cfgs %zu and cfg %zu", root_id_, g_id);
                }
            }

            // 2.3 Expand Roadmap
            if (!use_visibility_integrity_ || (graph_.getNumVertices() < prm_params_.max_size)) {
                ROS_INFO("VisPRM: Expanding roadmap (Iter %d)...", iter);
                for (int i = 0; i < prm_params_.num_samples; ++i) {
                    std::vector<double> q_rand = ctx_->sampler_->sampleUniform();
                    if (ctx_->validity_checker_->isValid(q_rand)) {
                        
                        VertexDesc v_id;

                        if ((graph_.getNumVertices() < prm_params_.max_size)){
                            v_id = addState(q_rand);
                            connectToGraph(q_rand, prm_params_.num_neighbors, v_id);
                        }
                        else {
                            v_id = connectToGraph(q_rand, prm_params_.num_neighbors);
                        }
                            
                        bool perform_vis_check = true;

                        // Oracle Check & Path Termination
                        if (perform_vis_check && v_id != -1) {
                            double vis_score = ctx_->vis_oracle_->checkBallBeamVisibility(graph_.getVertexPose(v_id), target_mes_.center, target_mes_.radius);
                            
                            if (vis_score > ctx_->visibility_threshold_) {
                                ROS_INFO("VisPRM: New expanded node %lu sees target (Score: %.2f)", v_id, vis_score);
                                
                                // Check if this new visible node connects back to the start
                                std::vector<VertexDesc> path_idx = graph_.shortestPath(root_id_, v_id);
                                if (!path_idx.empty()) {
                                    ROS_WARN("VisPRM: Found solution via roadmap expansion!");
                                    double elapsed = (ros::WallTime::now() - start_time).toSec();
                                    ROS_WARN("VisPRM: success in %.2f seconds", elapsed);
                                    finalizePath(root_id_, v_id);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }


            if (!start_cfg_connected) {
                ROS_WARN("Attempting to connect start configuration to expanded roadmap...");
                std::vector<double> q_start = graph_.getVertexConfig(root_id_);
                VertexDesc res_id = connectToGraph(q_start, prm_params_.num_neighbors, root_id_);
                if (res_id != -1) {
                    ROS_WARN("Start configuration is now connected");
                    start_cfg_connected = true;
                }
            }
            // 2.4 Reconnect Existing Goals to Expanded Roadmap
            // ROS_INFO("VisPRM: Attempting to connect existing goals to the expanded roadmap...");
            
            // for (auto g_id : goal_ids) {
            //     // Retrieve the joint configuration for the existing goal vertex
            //     std::vector<double> q_goal = graph_.getVertexConfig(g_id);
                
            //     // Pass the configuration, the number of neighbors, and the existing vertex ID
            //     // to prevent it from creating a duplicate state in the graph.
            //     connectToGraph(q_goal, prm_params_.num_neighbors, g_id);
            // }
        }

        ROS_WARN("VisPRM: Max iterations reached without solution.");
        return false;
    }

public:
    /**
     * @brief Grows the roadmap until every target is seen by enough reachable vertices.
     *
     * When prm/initial_roadmap_size is set, the roadmap is first grown to that size
     * (buildInitialRoadmap()); the scan below then credits those vertices like any
     * other.
     *
     * Begins by asking what the roadmap ALREADY answers: a roadmap that survived
     * earlier queries may hold vertices that see these targets, and finding them costs
     * a scan rather than a search. Then alternates between sampling a goal for a target
     * still short of its coverage and expanding the roadmap, until every target is
     * satisfied or the run is out of time.
     *
     * The graph is not reset. One planner per region is the contract, so its roadmap is
     * that region's roadmap, and reusing it across queries is what keeps the amortized
     * cost low.
     */
    bool planCoverage() override {
        if (!beginCoverageRun()) return false;

        // Before the start is connected or any target considered. AFTER
        // beginCoverageRun(), for two reasons: it fixes the locality centre that
        // sampleLocalUniform() reads, and it has already emptied every target's
        // goal list -- so if the build fails, the tour layer sees targets with
        // no goals and refuses the instance rather than touring stale results.
        if (!buildInitialRoadmap(true)) return false;

        // Restricted to the arm, VisualIK cannot move the base, so a snapped
        // configuration inherits the base of the vertex it snapped from. Restored when
        // this scope ends, whichever way it ends.
        IKGroupGuard ik_guard(ctx_->getVisualIK(), ikGroupForRun());

        root_id_ = addState(start_joint_values_);
        checked_vertices_.clear();

        size_t start_num_neighbors = (graph_.getNumVertices() > 100) ? prm_params_.num_neighbors
                                                                    : prm_params_.num_neighbors * 3;
        bool start_cfg_connected =
            (connectToGraph(start_joint_values_, start_num_neighbors, root_id_) != -1);

        ROS_INFO("VisPRM coverage: start configuration %s to roadmap of %lu vertices.",
                 start_cfg_connected ? "CONNECTED" : "NOT connected", graph_.getNumVertices());

        ros::WallTime start_time = ros::WallTime::now();

        // Scan what the roadmap already holds. The bound is read once, so vertices the
        // scan itself adds by snapping are not rescanned -- they were tested as they
        // were created.
        const size_t scanned_vertices = graph_.getNumVertices();
        for (size_t v = 0; v < scanned_vertices; ++v) {
            recordVisibleTargets(v, graph_.getVertexConfig(v), graph_.getVertexPose(v),
                                 snap_fov_on_scan_);
        }

        const int max_iterations = 1000;
        for (int iter = 0; iter < max_iterations; ++iter) {
            if (coverageComplete()) break;

            double elapsed = (ros::WallTime::now() - start_time).toSec();
            if (elapsed > time_cap_) {
                ROS_WARN("VisPRM coverage: time cap of %d s reached (elapsed: %.2f s).",
                         time_cap_, elapsed);
                break;
            }

            // --- Sample a goal for one target still short of its coverage ---
            // max_goals caps how many goal configurations a target may HOLD, not how
            // many times one is attempted: sampling goals is expensive, and past a
            // handful of them the useful work is connecting the ones already found
            // rather than finding more. Counted per target, since one shared budget
            // would be spent by whichever targets came up first.
            int t = pickUnsatisfiedTarget();
            if (t >= 0 && use_visibility_integrity_ &&
                static_cast<int>(coverage_.goals[t].size()) < prm_params_.max_goals) {

                std::vector<double> q_goal;
                if (sampleVisibilityGoal(targets_[t], q_goal) && inLocality(q_goal)) {
                    // Added whether or not it connects to anything yet: an isolated goal
                    // is a candidate the coverage count simply does not credit until the
                    // roadmap grows around it, which is what deficits are recomputed for.
                    VertexDesc g = addState(q_goal);
                    connectToGraph(q_goal, prm_params_.num_neighbors, g);
                    recordVisibleTargets(g, q_goal, graph_.getVertexPose(g),
                                         snap_fov_on_insert_);
                }
            }

            // --- Expand the roadmap ---
            if (graph_.getNumVertices() < static_cast<size_t>(prm_params_.max_size)) {
                for (int i = 0; i < prm_params_.num_samples; ++i) {
                    std::vector<double> q_rand = sampleLocalUniform();
                    if (!ctx_->validity_checker_->isValid(q_rand)) continue;

                    VertexDesc v_id = addState(q_rand);
                    connectToGraph(q_rand, prm_params_.num_neighbors, v_id);
                    recordVisibleTargets(v_id, q_rand, graph_.getVertexPose(v_id),
                                         snap_fov_on_insert_);
                }
            }

            if (!start_cfg_connected) {
                std::vector<double> q_start = graph_.getVertexConfig(root_id_);
                if (connectToGraph(q_start, prm_params_.num_neighbors, root_id_) != -1) {
                    ROS_WARN("VisPRM coverage: start configuration is now connected.");
                    start_cfg_connected = true;
                }
            }
        }

        coverageComplete();
        logCoverageSummary("VisPRM coverage", start_time);
        return coverage_.complete;
    }
};

} // namespace visual_planner
