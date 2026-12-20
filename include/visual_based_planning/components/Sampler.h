#pragma once

#include <vector>
#include <random>
#include <memory>
#include <cmath>
#include <stdexcept>
#include <string>

#include <ros/ros.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <moveit/robot_model/robot_model.h>
#include <moveit/robot_state/robot_state.h>
#include <geometry_msgs/Point.h>

// Dependencies
#include "../data_structures/VisibilityOracle.h"
#include "../common/Types.h"
#include "ValidityChecker.h"
#include "VisualIK.h"

#include <boost/geometry.hpp>
#include <boost/geometry/geometries/point.hpp>
#include <boost/geometry/geometries/box.hpp>

namespace bg = boost::geometry;

// Define Types to match framework
typedef bg::model::point<double, 3, bg::cs::cartesian> Point3D;
typedef bg::model::box<Point3D> Box3D;

namespace visual_planner {

class Sampler {
private:
    moveit::core::RobotModelConstPtr robot_model_;
    moveit::core::RobotStatePtr robot_state_;
    std::mt19937 rng_;
    
    std::shared_ptr<VisualIK> vis_ik_;
    std::shared_ptr<VisibilityOracle> vis_oracle_;
    std::shared_ptr<ValidityChecker> validity_checker_;

    double visibility_threshold_ = 0.8;
    BoundingBox workspace_bounds_;   ///< Unset (NaN) until setWorkspaceBounds(); no default.
    std::vector<Box3D> obstacles_;

    std::string group_name_ = "tool0";

    /// Index of kBaseXJoint (Types.h) / kBaseYJoint in a group_name_ vector, or -1 when the
    /// group has no mobile base (e.g. "manipulator"). Set by setGroupName().
    int base_x_index_ = -1;
    int base_y_index_ = -1;

public:
    Sampler(moveit::core::RobotModelConstPtr model) 
        : robot_model_(model), rng_(std::random_device{}()) 
    {
        robot_state_.reset(new moveit::core::RobotState(robot_model_));
        robot_state_->setToDefaultValues();
        // No workspace-bounds default: see BoundingBox (Types.h). PlanningContext::
        // setWorkspaceBounds() supplies them from planner_config.yaml.
    }

    void setVisualComponents(std::shared_ptr<VisualIK> ik, std::shared_ptr<VisibilityOracle> oracle) {
        vis_ik_ = ik;
        vis_oracle_ = oracle;
    }

    void setVisibilityThreshold(double threshold) {
        visibility_threshold_ = threshold;
    }

    void setValidityChecker(std::shared_ptr<ValidityChecker> checker) {
        validity_checker_ = checker;
    }

    /**
     * @brief Sets the workspace bounds (from PlanningContext, which validated them).
     * @throws std::runtime_error if the planning group's base joint limits cannot
     *         hold the bounds' x/y (see checkBaseFitsJointLimits()).
     */
    void setWorkspaceBounds(const BoundingBox& bounds) {
        workspace_bounds_ = bounds;
        checkBaseFitsJointLimits();
    }

    /**
     * @brief Sets the planning group and finds its mobile-base x/y variables.
     *
     * A group with both kBaseXJoint and kBaseYJoint has a mobile base, whose x/y
     * sampleUniform() draws from the workspace bounds; a group with neither is an
     * arm-only group and is sampled from its joint limits alone. A group with only
     * one of the two is a model this code does not understand, and is refused.
     *
     * @throws std::runtime_error if the group is not in the robot model, or has
     *         exactly one of the two base joints, or (bounds already set) its base
     *         joint limits cannot hold the bounds.
     */
    void setGroupName(const std::string& group) {
        const moveit::core::JointModelGroup* jmg = robot_model_->getJointModelGroup(group);
        if (!jmg) {
            throw std::runtime_error("Sampler: group '" + group + "' is not in the robot model");
        }
        group_name_ = group;

        base_x_index_ = -1;
        base_y_index_ = -1;
        const std::vector<std::string>& names = jmg->getVariableNames();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == kBaseXJoint) base_x_index_ = static_cast<int>(i);
            if (names[i] == kBaseYJoint) base_y_index_ = static_cast<int>(i);
        }
        if ((base_x_index_ < 0) != (base_y_index_ < 0)) {
            throw std::runtime_error("Sampler: group '" + group + "' has only one of " +
                                     kBaseXJoint + " / " + kBaseYJoint +
                                     "; a planar base needs both");
        }
        checkBaseFitsJointLimits();
    }

    /// True when the planning group has a mobile base (both base x/y variables).
    bool hasMobileBase() const { return base_x_index_ >= 0; }

    void addObstacle(double min_x, double min_y, double min_z, double max_x, double max_y, double max_z) {
        Box3D b(Point3D(min_x, min_y, min_z), Point3D(max_x, max_y, max_z));
        obstacles_.push_back(b);
    }


    /**
     * @brief A uniform random configuration of the planning group.
     *
     * Every variable is drawn from its URDF joint limits EXCEPT the mobile base's
     * x/y, which are drawn uniformly from the workspace bounds' x/y. The URDF limits
     * of base_x_joint/base_y_joint ([-10, 10] since 2026-12-20) are only a container
     * for the bounds; the room the base may occupy is the one planner_config.yaml
     * defines, so moving to a different room needs only the YAML. Arm-only groups
     * are unaffected.
     *
     * @throws std::runtime_error if the group has a base and the bounds are unset.
     */
    std::vector<double> sampleUniform() {
        robot_state_->setToRandomPositions();
        std::vector<double> values;
        robot_state_->copyJointGroupPositions(group_name_, values); 

        if (hasMobileBase()) {
            requireWorkspaceBounds("Sampler::sampleUniform (mobile base x/y)");
            std::uniform_real_distribution<double> dist_x(workspace_bounds_.x_min, workspace_bounds_.x_max);
            std::uniform_real_distribution<double> dist_y(workspace_bounds_.y_min, workspace_bounds_.y_max);
            values[base_x_index_] = dist_x(rng_);
            values[base_y_index_] = dist_y(rng_);
        }
        return values;
    }

    /**
     * @brief True when a configuration's base x/y lie inside the workspace bounds'
     *        x/y (always true for an arm-only group). The acceptance test that
     *        matches sampleUniform()'s base draw, for samplers that place the base
     *        themselves (VisibilityPlannerBase::sampleLocalUniform).
     */
    bool baseInWorkspace(const std::vector<double>& q) const {
        if (!hasMobileBase()) return true;
        requireWorkspaceBounds("Sampler::baseInWorkspace");
        const double x = q[base_x_index_];
        const double y = q[base_y_index_];
        return x >= workspace_bounds_.x_min && x <= workspace_bounds_.x_max &&
               y >= workspace_bounds_.y_min && y <= workspace_bounds_.y_max;
    }


    // std::vector<double> sampleUniform() {
    //     std::vector<double> values;

    //     while (true) {
    //         // 1. Generate a random configuration
    //         robot_state_->setToRandomPositions();

    //         // 2. Check the specific joint's value
    //         double shoulder_val = robot_state_->getVariablePosition("shoulder_lift_joint");

    //         // 3. If it is within [-PI, PI], accept it and break the loop
    //         if (shoulder_val >= -M_PI && shoulder_val <= M_PI) {
    //             robot_state_->copyJointGroupPositions(group_name_, values); 
    //             break; 
    //         }
    //     }

    //     return values;
    // }


    /**
     * @brief Samples num_points valid 3D points from the workspace.
     * Populates the provided vector to avoid copying.
     * * @param num_points Number of random workspace samples to generate.
     * @param out_points Vector to append points to.
     * @param face_samples (Optional) If > 0, samples this many points from each face of every obstacle.
     * @return true if succeeded
     */
    bool sampleValidPoints(int num_points, std::vector<Eigen::Vector3d>& out_points, int face_samples = -1) {
        requireWorkspaceBounds("Sampler::sampleValidPoints");
        int valid_count = 0;
        out_points.reserve(num_points);

        // --- 1. Face Sampling (New Logic) ---
        if (face_samples > 0 && !obstacles_.empty()) {
            double epsilon = 0.005; // 5mm offset to push away from surface
            std::uniform_real_distribution<double> dist_01(0.0, 1.0);

            // Reserve approximate memory to prevent reallocations
            // (Current size + random points + max potential face points)
            out_points.reserve(out_points.size() + num_points + (obstacles_.size() * 6 * face_samples));

            for (const auto& obs : obstacles_) {
                // Access Box Coordinates using Boost Geometry
                double min_x = obs.min_corner().get<0>();
                double min_y = obs.min_corner().get<1>();
                double min_z = obs.min_corner().get<2>();
                double max_x = obs.max_corner().get<0>();
                double max_y = obs.max_corner().get<1>();
                double max_z = obs.max_corner().get<2>();
                
                // Lambda to validate and add a point
                auto try_add_point = [&](double x, double y, double z) {
                    if (validity_checker_->isPointInWorkspace(x, y, z) && 
                        !validity_checker_->isPointInObstacle(x, y, z)) {
                        out_points.emplace_back(x, y, z);
                        valid_count++;
                    }
                };

                double u;
                double v;
                for (int i = 0; i < face_samples; ++i) {
                    // Face -X (Left) -> push left (-epsilon)
                    u = dist_01(rng_);
                    v = dist_01(rng_);
                    try_add_point(min_x - epsilon, min_y + u*(max_y-min_y), min_z + v*(max_z-min_z));

                    // Face +X (Right) -> push right (+epsilon)
                    u = dist_01(rng_);
                    v = dist_01(rng_);
                    try_add_point(max_x + epsilon, min_y + u*(max_y-min_y), min_z + v*(max_z-min_z));

                    // Face -Y (Front) -> push back (-epsilon)
                    u = dist_01(rng_);
                    v = dist_01(rng_);
                    try_add_point(min_x + u*(max_x-min_x), min_y - epsilon, min_z + v*(max_z-min_z));
                    
                    // Face +Y (Back) -> push forward (+epsilon)
                    u = dist_01(rng_);
                    v = dist_01(rng_);
                    try_add_point(min_x + u*(max_x-min_x), max_y + epsilon, min_z + v*(max_z-min_z));

                    // Face -Z (Bottom) -> push down (-epsilon)
                    u = dist_01(rng_);
                    v = dist_01(rng_);
                    try_add_point(min_x + u*(max_x-min_x), min_y + v*(max_y-min_y), min_z - epsilon);

                    // Face +Z (Top) -> push up (+epsilon)
                    u = dist_01(rng_);
                    v = dist_01(rng_);
                    try_add_point(min_x + u*(max_x-min_x), min_y + v*(max_y-min_y), max_z + epsilon);
                }
            }
        }

        // --- 2. Uniform Workspace Sampling 
        std::uniform_real_distribution<double> dist_x(workspace_bounds_.x_min, workspace_bounds_.x_max);
        std::uniform_real_distribution<double> dist_y(workspace_bounds_.y_min, workspace_bounds_.y_max);
        std::uniform_real_distribution<double> dist_z(workspace_bounds_.z_min, workspace_bounds_.z_max);

        int attempts = 0;
        int max_attempts = num_points * 100; // Safety break

        while (valid_count < num_points && attempts < max_attempts) {
            double x = dist_x(rng_);
            double y = dist_y(rng_);
            double z = dist_z(rng_);

            if (!validity_checker_->isPointInObstacle(x, y, z)) {
                out_points.emplace_back(x, y, z);
                valid_count++;
            }
            attempts++;
        }

        return (valid_count == num_points);
    }


/**
     * @brief Samples points strictly inside box_include but OUTSIDE box_exclude.
     * Ensures all points are collision-free via the ValidityChecker.
     * @param box_include The bounding box to sample within (B).
     * @param box_exclude The bounding box to exclude (B').
     * @param num_points Number of valid samples to generate.
     * @param out_points Vector to append the results to.
     * @param range Optional parameter determining max distance of samples from the excluded box.
     * @return true if the requested number of points was successfully sampled.
     */
    bool sampleOutside(const BoundingBox& box_include, const BoundingBox& box_exclude, 
                       int num_points, std::vector<Eigen::Vector3d>& out_points, double range = -1.0) {
        
        int valid_count = 0;
        out_points.reserve(out_points.size() + num_points);

        // 1. OPTIMIZATION: Shrink the sampling bounds to prevent excessive rejections
        double sample_x_min = box_include.x_min;
        double sample_x_max = box_include.x_max;
        double sample_y_min = box_include.y_min;
        double sample_y_max = box_include.y_max;
        double sample_z_min = box_include.z_min;
        double sample_z_max = box_include.z_max;

        if (range >= 0.0) {
            sample_x_min = std::max(sample_x_min, box_exclude.x_min - range);
            sample_x_max = std::min(sample_x_max, box_exclude.x_max + range);
            sample_y_min = std::max(sample_y_min, box_exclude.y_min - range);
            sample_y_max = std::min(sample_y_max, box_exclude.y_max + range);
            sample_z_min = std::max(sample_z_min, box_exclude.z_min - range);
            sample_z_max = std::min(sample_z_max, box_exclude.z_max + range);
            
            // Validate that the new bounds actually intersect
            if (sample_x_min > sample_x_max || sample_y_min > sample_y_max || sample_z_min > sample_z_max) {
                ROS_WARN("[Sampler] box_include and the range around box_exclude do not intersect.");
                return false;
            }
        }

        // Setup distributions for the optimized inclusion box
        std::uniform_real_distribution<double> dist_x(sample_x_min, sample_x_max);
        std::uniform_real_distribution<double> dist_y(sample_y_min, sample_y_max);
        std::uniform_real_distribution<double> dist_z(sample_z_min, sample_z_max);

        int attempts = 0;
        const int max_attempts = num_points * 200; // Safety limit
        double range_sq = range * range;           // Precompute squared range

        while (valid_count < num_points && attempts < max_attempts) {
            attempts++;

            // 2. Sample candidate
            double x = dist_x(rng_);
            double y = dist_y(rng_);
            double z = dist_z(rng_);

            // 3. Geometric Exclusion Check: Is point inside B' (exclude)?
            bool inside_exclude = (x >= box_exclude.x_min && x <= box_exclude.x_max &&
                                   y >= box_exclude.y_min && y <= box_exclude.y_max &&
                                   z >= box_exclude.z_min && z <= box_exclude.z_max);

            if (inside_exclude) {
                continue; // Reject
            }

            // 4. Range Check (Distance to AABB)
            if (range >= 0.0) {
                // Calculate distance from point to the exclusion AABB surface
                double dx = std::max({0.0, box_exclude.x_min - x, x - box_exclude.x_max});
                double dy = std::max({0.0, box_exclude.y_min - y, y - box_exclude.y_max});
                double dz = std::max({0.0, box_exclude.z_min - z, z - box_exclude.z_max});
                
                double dist_sq = dx*dx + dy*dy + dz*dz;
                
                // Reject if point is further than the requested range
                if (dist_sq > range_sq) {
                    continue; 
                }
            }

            // 5. Collision Validity Check
            if (validity_checker_ && !validity_checker_->isPointInObstacle(x, y, z)) {
                out_points.emplace_back(x, y, z);
                valid_count++;
            }
        }

        if (valid_count < num_points) {
            ROS_WARN("[Sampler] Could not find enough valid points in sampleOutside. Found %d/%d", valid_count, num_points);
            return false;
        }

        return true;
    }


    /**
     * @brief Samples valid, collision-free points strictly within the given bounding box.
     * @param box The bounding box to sample within.
     * @param num_points Number of valid samples to generate.
     * @param out_points Vector to append the results to.
     * @return true if successful.
     */
    bool sampleInBox(const BoundingBox& box, int num_points, std::vector<Eigen::Vector3d>& out_points) {
        int valid_count = 0;
        out_points.reserve(out_points.size() + num_points);

        std::uniform_real_distribution<double> dist_x(box.x_min, box.x_max);
        std::uniform_real_distribution<double> dist_y(box.y_min, box.y_max);
        std::uniform_real_distribution<double> dist_z(box.z_min, box.z_max);

        int attempts = 0;
        const int max_attempts = num_points * 100;

        while (valid_count < num_points && attempts < max_attempts) {
            attempts++;
            double x = dist_x(rng_);
            double y = dist_y(rng_);
            double z = dist_z(rng_);

            // Check Obstacles via ValidityChecker
            if (validity_checker_ && !validity_checker_->isPointInObstacle(x, y, z)) {
                out_points.emplace_back(x, y, z);
                valid_count++;
            }
        }
        return (valid_count == num_points);
    }


    // --- Helpers ---

    /**
     * @brief Throws unless the workspace bounds have been set.
     * @param where The caller, for the message.
     */
    void requireWorkspaceBounds(const char* where) const {
        if (!workspace_bounds_.isSet()) {
            throw std::runtime_error(std::string(where) + ": workspace bounds are not set "
                                     "(planner/workspace_bounds in planner_config.yaml)");
        }
    }

    /**
     * @brief Refuses workspace x/y bounds the base's URDF joint limits cannot hold.
     *
     * sampleUniform() writes base x/y values from the bounds into configurations;
     * outside the joint limits they would be configurations MoveIt considers
     * invalid, and VisibilityPlannerBase::sampleLocalUniform() (which also checks
     * the joint limits) would reject them. Runs once both the group and the bounds
     * are known, from whichever setter comes second; a no-op before that and for
     * arm-only groups. The fix is to widen the limits in mobile_ur.xacro.
     *
     * @throws std::runtime_error naming the joint and both ranges.
     */
    void checkBaseFitsJointLimits() const {
        if (!hasMobileBase() || !workspace_bounds_.isSet()) return;
        auto check = [this](const char* joint, double lo, double hi) {
            const moveit::core::VariableBounds& b = robot_model_->getVariableBounds(joint);
            if (b.position_bounded_ && (lo < b.min_position_ || hi > b.max_position_)) {
                throw std::runtime_error(
                    std::string("Workspace bounds [") + std::to_string(lo) + ", " +
                    std::to_string(hi) + "] exceed " + joint + "'s URDF limits [" +
                    std::to_string(b.min_position_) + ", " + std::to_string(b.max_position_) +
                    "]; widen them in mobile_ur.xacro");
            }
        };
        check(kBaseXJoint, workspace_bounds_.x_min, workspace_bounds_.x_max);
        check(kBaseYJoint, workspace_bounds_.y_min, workspace_bounds_.y_max);
    }

    Eigen::Matrix3d computeLookAtRotation(const Eigen::Vector3d& position, const Eigen::Vector3d& target) {
        Eigen::Vector3d z_axis = (target - position).normalized();
        Eigen::Vector3d world_up = Eigen::Vector3d::UnitZ();
        if (std::abs(z_axis.dot(world_up)) > 0.99) world_up = Eigen::Vector3d::UnitX();
        Eigen::Vector3d x_axis = world_up.cross(z_axis).normalized();
        Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();

        Eigen::Matrix3d rotation;
        rotation.col(0) = x_axis; rotation.col(1) = y_axis; rotation.col(2) = z_axis;
        return rotation;
    }

    // --- Advanced Sampling 1: Ball Target ---

    bool sampleVisibilityAwareState(double starting_radius, const Ball& target_ball, std::vector<double>& q_out, int max_iterations = 1000) {
        if (!vis_ik_ || !vis_oracle_) return false;

        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        double current_radius = starting_radius;
        int max_levels = 10;

        for (int level = 0; level < max_levels; ++level) {
            for (int k = 0; k < max_iterations; ++k) {
                // Sample Point
                Eigen::Vector3d offset;
                do {
                    offset = Eigen::Vector3d(dist(rng_), dist(rng_), dist(rng_));
                } while (offset.squaredNorm() > 1.0);
                Eigen::Vector3d p_sample = target_ball.center + offset * current_radius;

                // Check Visibility
                // Using Source Variant of checkBallBeamVisibility
                double vis_score = vis_oracle_->checkBallBeamVisibility(p_sample, target_ball.center, target_ball.radius);

                if (vis_score > visibility_threshold_) {
                    // Visual IK (Ordinary IK logic)
                    // 1. Compute Orientation
                    Eigen::Matrix3d rot = computeLookAtRotation(p_sample, target_ball.center);
                    
                    // 2. Construct Full Pose
                    Eigen::Isometry3d target_pose = Eigen::Isometry3d::Identity();
                    target_pose.translation() = p_sample;
                    target_pose.linear() = rot;
                    
                    // 3. Solve Ordinary IK (No local search)
                    std::vector<double> seed = sampleUniform();
                    if (vis_ik_->solveIK(target_pose, seed, q_out)) {
                        return true;
                    }
                }
            }
            current_radius *= 2.0;
        }
        return false;
    }

    // --- Advanced Sampling 2: Point Set Target ---

    bool sampleVisibilityAwareState(double starting_radius, const std::vector<Eigen::Vector3d>& targets, std::vector<double>& q_out, int max_iterations = 1000) {
        if (!vis_ik_ || !vis_oracle_ || targets.empty()) return false;

        // 1. Compute Centroid for sampling center
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        for (const auto& t : targets) centroid += t;
        centroid /= targets.size();

        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        double current_radius = starting_radius;
        int max_levels = 10;

        for (int level = 0; level < max_levels; ++level) {
            for (int k = 0; k < max_iterations; ++k) {
                // Sample Point around centroid
                Eigen::Vector3d offset;
                do {
                    offset = Eigen::Vector3d(dist(rng_), dist(rng_), dist(rng_));
                } while (offset.squaredNorm() > 1.0);
                Eigen::Vector3d p_sample = centroid + offset * current_radius;

                // Construct LookAt Pose
                Eigen::Matrix3d rot = computeLookAtRotation(p_sample, centroid);
                Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
                pose.translation() = p_sample;
                pose.linear() = rot;

                // Check Visibility of the Point Set using new Oracle method
                double vis_score = vis_oracle_->checkVisibleFraction(pose, targets);

                if (vis_score > visibility_threshold_) {
                    // Ordinary IK
                    std::vector<double> seed = sampleUniform();
                    if (vis_ik_->solveIK(pose, seed, q_out)) {
                        return true;
                    }
                }
            }
            current_radius *= 2.0;
        }
        return false;
    }
};

} // namespace visual_planner