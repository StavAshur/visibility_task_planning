#pragma once
#include <vector>
#include <cmath>
#include <algorithm> // for std::ceil
#include <memory>
#include <stdexcept>

#include <ros/ros.h>
#include <angles/angles.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_state/robot_state.h>
#include "../common/Types.h"
#include "../common/JointMetric.h"

#include <boost/geometry.hpp>
#include <boost/geometry/geometries/point.hpp>
#include <boost/geometry/geometries/box.hpp>

namespace bg = boost::geometry;
typedef bg::model::point<double, 3, bg::cs::cartesian> Point3D;
typedef bg::model::box<Point3D> Box3D;

namespace visual_planner {


class ValidityChecker {
private:
    planning_scene::PlanningScenePtr planning_scene_;

    std::vector<Box3D> obstacles_;

    BoundingBox workspace_bounds_;   ///< Unset (NaN) until setWorkspaceBounds(); no default.

    double resolution_; // Resolution in radians

    // std::string group_name_= "manipulator";
    std::string group_name_= "whole_robot";

    /// Whether distance() applies common/JointMetric.h's per-joint weighting.
    /// True by default: that scheme is what the roadmap's kNN has always used,
    /// and before 2026-09-22 distance() disagreed with it (see JointMetric.h).
    bool weighted_distance_ = true;


public:
    ValidityChecker(planning_scene::PlanningScenePtr scene, double resolution = 0.05) 
        : planning_scene_(scene), resolution_(resolution) {}


    /**
     * @brief Update the scene snapshot.
     */
    void setPlanningScene(const planning_scene::PlanningScenePtr& scene) {
        planning_scene_ = scene;
    }

    /**
     * @brief Turn the per-joint distance weighting on or off.
     *
     * THIS CHANGES EVERY ROADMAP EDGE WEIGHT, and with them the metric closure,
     * the GTSP cost matrix and every tour cost -- distance() is what addEdge()
     * is called with. Tour costs from one setting are therefore not comparable
     * with tour costs from the other. Driven by planner/weighted_distance, which
     * PlanningContext reads once and pushes to both this and the kNN metric, so
     * the two cannot drift apart.
     */
    void setWeightedDistance(bool on) { weighted_distance_ = on; }
    bool getWeightedDistance() const { return weighted_distance_; }

    void clearObstacles() {
        obstacles_.clear();
    }

    void addObstacle(double min_x, double min_y, double min_z, double max_x, double max_y, double max_z) {
        Box3D b(Point3D(min_x, min_y, min_z), Point3D(max_x, max_y, max_z));
        obstacles_.push_back(b);
    }

    /**
     * @brief Sets the workspace boundaries for point validation.
     */
    void setWorkspaceBounds(const BoundingBox& bounds) {
        workspace_bounds_ = bounds;
    }

    /**
     * @brief Checks if a single configuration is valid.
     */
    bool isValid(const std::vector<double>& joint_values) {
        if (!planning_scene_) {
            ROS_ERROR_THROTTLE(1.0, "ValidityChecker: PlanningScene is null!");
            return false;
        }

        moveit::core::RobotState& state = planning_scene_->getCurrentStateNonConst();

        // const moveit::core::JointModelGroup* jmg = state.getJointModelGroup("manipulator");
        const moveit::core::JointModelGroup* jmg = state.getJointModelGroup("whole_robot");
        if (!jmg) return false;

        state.setJointGroupPositions(jmg, joint_values);

        state.update();

        
        // --- UPDATED COLLISION REQUEST ---
        collision_detection::CollisionRequest req;
        req.contacts = true; // Request contact details
        req.max_contacts = 10; // Get multiple contacts
        req.verbose = false; // Set to true for spammy logs if needed
        
	collision_detection::CollisionResult res;
        planning_scene_->checkCollision(req, res, state);
        
        /// @todo nice debug output
        // if (res.collision) {
        //     ROS_WARN_THROTTLE(1.0, "State is INVALID!");
        //     for (const auto& contact : res.contacts) {
        //         // contact.first is a pair of strings (body_name_1, body_name_2)
        //         ROS_WARN("Collision between: '%s' and '%s'", 
        //                  contact.first.first.c_str(), contact.first.second.c_str());
        //     }
        // }
        
        return !res.collision;
    }

    // /**
    //  * @brief Interpolates between two configurations handling cyclic joints.
    //  */
    // std::vector<double> interpolate(const std::vector<double>& start, const std::vector<double>& end, double t) const {
    //     std::vector<double> result(start.size());
    //     for (size_t i = 0; i < start.size(); ++i) {
    //         double diff = angles::shortest_angular_distance(start[i], end[i]);
    //         double val = start[i] + (diff * t);
    //         result[i] = angles::normalize_angle(val);
    //     }
    //     return result;
    // }

    /**
     * @brief Interpolates between two configurations respecting joint limits and types.
     */
    std::vector<double> interpolate(const std::vector<double>& start, const std::vector<double>& end, double t) const {
        std::vector<double> result(start.size());

        if (!planning_scene_) {
            ROS_ERROR("ValidityChecker: PlanningScene is null during interpolation.");
            return result;
        }

        const moveit::core::RobotState& state = planning_scene_->getCurrentState();
        const moveit::core::JointModelGroup* jmg = state.getJointModelGroup(group_name_);

        if (!jmg) {
             ROS_ERROR("ValidityChecker: Invalid group name '%s'", group_name_.c_str());
             return result;
        }

        const auto& active_joints = jmg->getActiveJointModels();

        // Iterate over the joints. 
        // Note: This assumes 1-DOF joints (standard for arms), where vector index maps 1-to-1 with active joints.
        for (size_t i = 0; i < start.size() && i < active_joints.size(); ++i) {
            const moveit::core::JointModel* joint = active_joints[i];
            
            // joint->interpolate handles the logic:
            // - If Continuous: Uses shortest angular distance (wrapping)
            // - If Revolute/Prismatic: Uses linear interpolation (end - start) without wrapping
            joint->interpolate(&start[i], &end[i], t, &result[i]);
        }
        
        return result;
    }

    // /**
    //  * @brief Calculates Euclidean distance (handling cycles)
    //  */
    // double distance(const std::vector<double>& a, const std::vector<double>& b) const {
    //     double dist_sq = 0.0;
    //     for (size_t i = 0; i < a.size(); ++i) {
    //         double diff = angles::shortest_angular_distance(a[i], b[i]);
    //         dist_sq += diff * diff;
    //     }
    //     return std::sqrt(dist_sq);
    // }


    /**
     * @brief Distance between two configurations, respecting joint types
     *        (continuous vs. revolute) and the per-joint weighting.
     *
     * THIS IS THE COST OF EVERYTHING DOWNSTREAM. Every graph_.addEdge() is
     * called with this value, so it is what Dijkstra minimises in
     * GraphManager::metricClosure(), what fills the GTSP cost matrix, what
     * clusterToTourDistance() compares for nearest/farthest selection, and what
     * a reported tour cost is measured in.
     *
     * The weighting comes from common/JointMetric.h and is SHARED with the kNN
     * metric in NearestNeighbor.h. Before 2026-09-22 the weighting existed only
     * there, so the roadmap was grown under one metric and costed under
     * another; this call is what closed that gap.
     */
    double distance(const std::vector<double>& a, const std::vector<double>& b) const {
        if (!planning_scene_) return 0.0;

        const moveit::core::RobotState& state = planning_scene_->getCurrentState();
        const moveit::core::JointModelGroup* jmg = state.getJointModelGroup(group_name_);
        if (!jmg) return 0.0;

        const auto& active_joints = jmg->getActiveJointModels();
        const size_t n = active_joints.size();
        double dist_sq = 0.0;

        for (size_t i = 0; i < a.size() && i < n; ++i) {
            const moveit::core::JointModel* joint = active_joints[i];

            // distance() calculates the correct difference based on joint type
            double d = joint->distance(&a[i], &b[i]);
            dist_sq += jointDistanceWeight(joint, i, n, weighted_distance_) * d * d;
        }
        return std::sqrt(dist_sq);
    }


    /**
     * @brief Validates the path segment between two configurations.
     */
    bool validateEdge(const std::vector<double>& start, const std::vector<double>& end, EdgeCheckMode mode = EdgeCheckMode::LINEAR) {
        if (!isValid(start) || !isValid(end)) return false;

        double dist = distance(start, end);
        if (dist < 1e-6) return true;

        if (mode == EdgeCheckMode::LINEAR) {
            return validateEdgeLinear(start, end, dist);
        } else {
            bool res = validateEdgeRecursive(start, end, dist);




            // // Format the start and goal vectors into readable strings
            // std::ostringstream ss_start, ss_end;
            // ss_start << "[";
            // for (size_t i = 0; i < start.size(); ++i) {
            //     ss_start << start[i] << (i == start.size() - 1 ? "" : ", ");
            // }
            // ss_start << "]";

            // ss_end << "[";
            // for (size_t i = 0; i < end.size(); ++i) {
            //     ss_end << end[i] << (i == end.size() - 1 ? "" : ", ");
            // }
            // ss_end << "]";

            // // Output the formatted ROS_INFO debug block
            // ROS_INFO("----------------------------------------------------------");
            // ROS_INFO("[ValidateEdgeRecursive] RESULT");
            // ROS_INFO("  > Distance:  %.4f", dist);
            // // ROS_INFO("  > Start:   %s", ss_start.str().c_str());
            // // ROS_INFO("  > Goal:    %s", ss_end.str().c_str());
            // ROS_INFO("  > Success: %s", res ? "TRUE" : "FALSE");     
        
        


            return res;
        }
    }

    /**
     * @brief Extends from 'start' towards 'goal' and returns the furthest valid state reached.
     * Used for RRT steering.
     * - If the whole segment is valid, it returns 'goal'.
     * - If a collision is found, it returns the last valid state before collision.
     * @param max_step Optional limit on how far to extend.
     */
    std::vector<double> extend(const std::vector<double>& start, const std::vector<double>& goal, double max_step = -1.0) {
        double d = distance(start, goal);
        if (d < 1e-6) return start;

        // Determine actual target based on max_step
        std::vector<double> target_state = goal;
        double actual_dist = d;

        if (max_step > 0.0 && d > max_step) {
            double t = max_step / d;
            target_state = interpolate(start, goal, t);
            actual_dist = max_step;
        }

        // Calculate number of checks based on resolution
        int steps = std::ceil(actual_dist / resolution_);
        if (steps == 0) return start;

        std::vector<double> last_valid = start;

        // Linear check loop
        for (int i = 1; i <= steps; ++i) {
            double t = (double)i / (double)steps;
            std::vector<double> intermediate = interpolate(start, target_state, t);

            if (isValid(intermediate)) {
                last_valid = intermediate;
            } else {
                // Collision hit! Return the last valid state we saw.
                return last_valid;
            }
        }

        // If loop completes, we reached the target_state safely
        return target_state;
    }

    void setResolution(double new_res){
        resolution_ = new_res;
    }

    void setGroupName(const std::string& group) {
        group_name_ = group; 
    }

    /**
     * @brief Checks if a 3D point is inside any known obstacle.
     */
    bool isPointInObstacle(double x, double y, double z) const {
        Point3D p(x, y, z);
        for (const auto& box : obstacles_) {
            if (bg::within(p, box)) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief True when the state's mobile base x/y lie inside the workspace
     *        bounds' x/y; true for a robot model without the base joints.
     *
     * Used by VisualIK to reject IK solutions that moved the base out of the room
     * (the solver's random restarts range over the base's URDF limits, which are
     * only a wide container). Reads the variables by name (kBaseXJoint /
     * kBaseYJoint, Types.h), so it works on a full RobotState of any group.
     *
     * @throws std::runtime_error if the model has a base and the bounds are unset.
     */
    bool isBaseInWorkspace(const moveit::core::RobotState& state) const {
        const moveit::core::RobotModelConstPtr& model = state.getRobotModel();
        if (!model->hasJointModel(kBaseXJoint) || !model->hasJointModel(kBaseYJoint)) return true;
        if (!workspace_bounds_.isSet()) {
            throw std::runtime_error("ValidityChecker::isBaseInWorkspace: workspace bounds "
                                     "are not set (planner/workspace_bounds)");
        }
        const double x = state.getVariablePosition(kBaseXJoint);
        const double y = state.getVariablePosition(kBaseYJoint);
        return x >= workspace_bounds_.x_min && x <= workspace_bounds_.x_max &&
               y >= workspace_bounds_.y_min && y <= workspace_bounds_.y_max;
    }

    /**
     * @brief Checks if a 3D point is within the defined workspace bounds.
     * @throws std::runtime_error if the bounds were never set.
     */
    bool isPointInWorkspace(double x, double y, double z) const {
        if (!workspace_bounds_.isSet()) {
            throw std::runtime_error("ValidityChecker::isPointInWorkspace: workspace bounds "
                                     "are not set (planner/workspace_bounds)");
        }
        return (x >= workspace_bounds_.x_min && x <= workspace_bounds_.x_max &&
                y >= workspace_bounds_.y_min && y <= workspace_bounds_.y_max &&
                z >= workspace_bounds_.z_min && z <= workspace_bounds_.z_max);
    }

private:
bool validateEdgeLinear(const std::vector<double>& start, const std::vector<double>& end, double dist) {
        int steps = std::ceil(dist / resolution_);
        
        // ROS_INFO("----------------------------------------------------------");
        // ROS_INFO("[ValidateEdgeLinear] START");
        // ROS_INFO("  > Distance:   %.4f", dist);
        // ROS_INFO("  > Resolution: %.4f", resolution_);
        // ROS_INFO("  > Total Steps: %d", steps);

        for (int i = 1; i < steps; ++i) {
            double t = (double)i / (double)steps;
            std::vector<double> intermediate = interpolate(start, end, t);

            // Uncomment the lines below if you want to see every single intermediate state
            // std::stringstream ss_debug;
            // for(auto val : intermediate) ss_debug << val << " ";
            // ROS_INFO("    Checking step %d/%d (t=%.2f): %s", i, steps, t, ss_debug.str().c_str());

            if (!isValid(intermediate)) {
                // ROS_INFO("[ValidateEdgeLinear] FAILURE DETECTED");
                // ROS_INFO("  > Failed at Step: %d / %d", i, steps);
                // ROS_INFO("  > Interpolation factor (t): %.4f", t);
                
                // std::stringstream ss;
                // ss << "[";
                // for (size_t j = 0; j < intermediate.size(); ++j) {
                //     ss << intermediate[j] << (j < intermediate.size() - 1 ? ", " : "");
                // }
                // ss << "]";
                // ROS_INFO("  > Invalid Configuration: %s", ss.str().c_str());
                // ROS_INFO("----------------------------------------------------------");
                return false;
            }
        }

        // ROS_INFO("[ValidateEdgeLinear] SUCCESS: Edge is valid.");
        // ROS_INFO("----------------------------------------------------------");
        return true;
    }

    bool validateEdgeRecursive(const std::vector<double>& start, const std::vector<double>& end, double current_dist) {
        if (current_dist <= resolution_) return true;

        std::vector<double> mid = interpolate(start, end, 0.5);
        if (!isValid(mid)) return false;

        return validateEdgeRecursive(start, mid, current_dist * 0.5) && 
               validateEdgeRecursive(mid, end, current_dist * 0.5);
    }
};

}; //namespace visual_planner



// #pragma once
// #include <vector>
// #include <cmath>
// #include <algorithm> // for std::ceil
// #include <memory>
// #include <fstream>   // <--- ADDED: For file I/O

// #include <ros/ros.h>
// #include <angles/angles.h>
// #include <moveit/planning_scene/planning_scene.h>
// #include <moveit/robot_state/robot_state.h>
// #include "../common/Types.h"

// #include <boost/geometry.hpp>
// #include <boost/geometry/geometries/point.hpp>
// #include <boost/geometry/geometries/box.hpp>

// namespace bg = boost::geometry;
// typedef bg::model::point<double, 3, bg::cs::cartesian> Point3D;
// typedef bg::model::box<Point3D> Box3D;

// class ValidityChecker {
// private:
//     planning_scene::PlanningScenePtr planning_scene_;
//     std::vector<Box3D> obstacles_;
//     double resolution_; // Resolution in radians
//     std::string group_name_= "manipulator";

//     std::ofstream log_file_; // <--- ADDED: File stream for logging

// public:
//     ValidityChecker(planning_scene::PlanningScenePtr scene, double resolution = 0.05) 
//         : planning_scene_(scene), resolution_(resolution) 
//     {
//         // <--- ADDED: Open the file when the checker is initialized
//         // This will create the file in your ~/.ros/ directory by default if running via roslaunch
//         log_file_.open("validated_configurations.txt");
//         if (!log_file_.is_open()) {
//             ROS_WARN("ValidityChecker: Failed to open validated_configurations.txt for writing.");
//         }
//     }

//     // <--- ADDED: Destructor to ensure file is closed properly
//     ~ValidityChecker() {
//         if (log_file_.is_open()) {
//             log_file_.close();
//         }
//     }

//     /**
//      * @brief Update the scene snapshot.
//      */
//     void setPlanningScene(const planning_scene::PlanningScenePtr& scene) {
//         planning_scene_ = scene;
//     }

//     void clearObstacles() {
//         obstacles_.clear();
//     }

//     void addObstacle(double min_x, double min_y, double min_z, double max_x, double max_y, double max_z) {
//         Box3D b(Point3D(min_x, min_y, min_z), Point3D(max_x, max_y, max_z));
//         obstacles_.push_back(b);
//     }

//     /**
//      * @brief Checks if a single configuration is valid.
//      */
//     bool isValid(const std::vector<double>& joint_values) {
//         // <--- ADDED: Logging logic
//         if (log_file_.is_open()) {
//             for (size_t i = 0; i < joint_values.size(); ++i) {
//                 log_file_ << joint_values[i];
//                 if (i < joint_values.size() - 1) {
//                     log_file_ << ", ";
//                 }
//             }
//             log_file_ << "\n"; // Newline for the next configuration
//         }
//         // ------------------------

//         if (!planning_scene_) {
//             ROS_ERROR_THROTTLE(1.0, "ValidityChecker: PlanningScene is null!");
//             return false;
//         }

//         moveit::core::RobotState& state = planning_scene_->getCurrentStateNonConst();
//         const moveit::core::JointModelGroup* jmg = state.getJointModelGroup("manipulator");
//         if (!jmg) return false;
        
//         state.setJointGroupPositions(jmg, joint_values);
//         state.update(); 
        
//         // --- UPDATED COLLISION REQUEST ---
//         collision_detection::CollisionRequest req;
//         req.contacts = true; // Request contact details
//         req.max_contacts = 10; // Get multiple contacts
//         req.verbose = false; // Set to true for spammy logs if needed

//         collision_detection::CollisionResult res;
//         planning_scene_->checkCollision(req, res, state);
        
//         if (res.collision) {
//             // ROS_WARN_THROTTLE(1.0, "State is INVALID!");
//             // Commented out throttle warning to reduce console noise during logging
//         }
        
//         return !res.collision;
//     }

//     /**
//      * @brief Interpolates between two configurations respecting joint limits and types.
//      */
//     std::vector<double> interpolate(const std::vector<double>& start, const std::vector<double>& end, double t) const {
//         std::vector<double> result(start.size());

//         if (!planning_scene_) {
//             ROS_ERROR("ValidityChecker: PlanningScene is null during interpolation.");
//             return result;
//         }

//         const moveit::core::RobotState& state = planning_scene_->getCurrentState();
//         const moveit::core::JointModelGroup* jmg = state.getJointModelGroup(group_name_);

//         if (!jmg) {
//              ROS_ERROR("ValidityChecker: Invalid group name '%s'", group_name_.c_str());
//              return result;
//         }

//         const auto& active_joints = jmg->getActiveJointModels();

//         // Iterate over the joints. 
//         // Note: This assumes 1-DOF joints (standard for arms), where vector index maps 1-to-1 with active joints.
//         for (size_t i = 0; i < start.size() && i < active_joints.size(); ++i) {
//             const moveit::core::JointModel* joint = active_joints[i];
            
//             // joint->interpolate handles the logic:
//             // - If Continuous: Uses shortest angular distance (wrapping)
//             // - If Revolute/Prismatic: Uses linear interpolation (end - start) without wrapping
//             joint->interpolate(&start[i], &end[i], t, &result[i]);
//         }
        
//         return result;
//     }

//     /**
//      * @brief Calculates distance respecting joint types (Continuous vs. Revolute).
//      */
//     double distance(const std::vector<double>& a, const std::vector<double>& b) const {
//         if (!planning_scene_) return 0.0;

//         const moveit::core::RobotState& state = planning_scene_->getCurrentState();
//         const moveit::core::JointModelGroup* jmg = state.getJointModelGroup(group_name_);
//         if (!jmg) return 0.0;

//         const auto& active_joints = jmg->getActiveJointModels();
//         double dist_sq = 0.0;

//         for (size_t i = 0; i < a.size() && i < active_joints.size(); ++i) {
//             const moveit::core::JointModel* joint = active_joints[i];
            
//             // distance() calculates the correct difference based on joint type
//             double d = joint->distance(&a[i], &b[i]);
//             dist_sq += d * d;
//         }
//         return std::sqrt(dist_sq);
//     }

//     /**
//      * @brief Validates the path segment between two configurations.
//      */
//     bool validateEdge(const std::vector<double>& start, const std::vector<double>& end, visual_planner::EdgeCheckMode mode = visual_planner::EdgeCheckMode::LINEAR) {
//         if (!isValid(start) || !isValid(end)) return false;

//         double dist = distance(start, end);
//         if (dist < 1e-6) return true;

//         if (mode == visual_planner::EdgeCheckMode::LINEAR) {
//             return validateEdgeLinear(start, end, dist);
//         } else {
//             return validateEdgeRecursive(start, end, dist);
//         }
//     }

//     /**
//      * @brief Extends from 'start' towards 'goal' and returns the furthest valid state reached.
//      */
//     std::vector<double> extend(const std::vector<double>& start, const std::vector<double>& goal, double max_step = -1.0) {
//         double d = distance(start, goal);
//         if (d < 1e-6) return start;

//         std::vector<double> target_state = goal;
//         double actual_dist = d;

//         if (max_step > 0.0 && d > max_step) {
//             double t = max_step / d;
//             target_state = interpolate(start, goal, t);
//             actual_dist = max_step;
//         }

//         int steps = std::ceil(actual_dist / resolution_);
//         if (steps == 0) return start;

//         std::vector<double> last_valid = start;

//         for (int i = 1; i <= steps; ++i) {
//             double t = (double)i / (double)steps;
//             std::vector<double> intermediate = interpolate(start, target_state, t);

//             if (isValid(intermediate)) {
//                 last_valid = intermediate;
//             } else {
//                 return last_valid;
//             }
//         }

//         return target_state;
//     }

//     void setResolution(double new_res){
//         resolution_ = new_res;
//     }

//     void setGroupName(const std::string& group) {
//         group_name_ = group; 
//     }

//     /**
//      * @brief Checks if a 3D point is inside any known obstacle.
//      */
//     bool isPointInObstacle(double x, double y, double z) const {
//         Point3D p(x, y, z);
//         for (const auto& box : obstacles_) {
//             if (bg::within(p, box)) {
//                 return true;
//             }
//         }
//         return false;
//     }

// private:
//     bool validateEdgeLinear(const std::vector<double>& start, const std::vector<double>& end, double dist) {
//         int steps = std::ceil(dist / resolution_);
//         for (int i = 1; i < steps; ++i) {
//             double t = (double)i / (double)steps;
//             std::vector<double> intermediate = interpolate(start, end, t);
//             if (!isValid(intermediate)) return false;
//         }
//         return true;
//     }

//     bool validateEdgeRecursive(const std::vector<double>& start, const std::vector<double>& end, double current_dist) {
//         if (current_dist <= resolution_) return true;

//         std::vector<double> mid = interpolate(start, end, 0.5);
//         if (!isValid(mid)) return false;

//         return validateEdgeRecursive(start, mid, current_dist * 0.5) && 
//                validateEdgeRecursive(mid, end, current_dist * 0.5);
//     }
// };
