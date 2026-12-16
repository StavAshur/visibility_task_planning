/**
 * @file husky_vistamp_node.cpp
 * @brief Orchestrates ONE single-target illumination task on the real Husky + UR5:
 *        choose where the base should stand, drive there, then plan and run the arm.
 *
 * THE SEQUENCE
 * ------------
 *   0. Tuck   - the real arm goes to the named state ~tuck_state ("stow") through
 *               the real move_group, so the base drives with the arm folded.
 *   1. Choose - a WHOLE-BODY VisRRT query on the simulated mobile UR5 model
 *               (plan_visibility_path, fix_base = false) from the robot's current,
 *               localized base pose and its tucked arm. Only the path's LAST
 *               configuration is used: its base (x, y, yaw) is where the base
 *               should stand. The path itself is discarded -- it was planned with
 *               the arm moving during the drive, which is not how it is executed.
 *   2. Drive  - that base pose goes to move_base as a goal in the map frame.
 *               move_base plans its own route on its costmaps; it accepts goals,
 *               not paths, and it is the component that knows the real room.
 *   3. Measure- after arrival, the base pose is read from TF (the localization
 *               estimate), NOT assumed to equal the goal: AMCL + move_base stop
 *               centimetres and degrees away, which is enough for a flashlight
 *               beam metres long to miss.
 *   4. Plan   - a FIXED-BASE VisRRT query (fix_base = true) from the MEASURED base
 *               and the tucked arm, so only the arm moves and the final
 *               configuration sees the target from where the robot really is.
 *   5. Run    - the arm part of that path is executed on the real UR5 through
 *               PathExecuter.
 * With ~execute false, steps 0 and 2-5 are skipped: the node plans step 1, prints
 * and draws the chosen base pose, and moves nothing. Use that first.
 *
 * TWO ROBOT MODELS, ONE OF THEM PER ROLE
 * --------------------------------------
 * The planner plans on the simulated mobile UR5 (mobile_ur_moveit_config), the
 * only model with base joints (base_x, base_y, base_yaw). It runs in its own ROS
 * namespace (~planner_robot_description, ~planner_service; see
 * launch/husky_vistamp.launch), with its tf remapped, so its links -- one of them
 * named "base_link" -- never reach the real robot's TF tree. Execution goes to the
 * real robot's move_group (tau01_moveit_config), whose arm joints carry the
 * prefix ~arm_joint_prefix ("ur_arm_"). The arm joints are matched BY NAME,
 * prefix added; a joint that does not match is an error, never a guess.
 *
 * WHICH REAL FRAME IS "THE BASE"
 * ------------------------------
 * In the simulated model the UR5's base_link sits straight above the point the
 * base joints place, with the same yaw. On the real Husky the UR5 is mounted at
 * some offset from the Husky's base_link. The base joints are therefore read from
 * the pose of the real ARM BASE frame (~frames/arm_base, "ur_arm_base_link")
 * projected onto the floor -- not from the Husky's base_link -- so the arm stands
 * where the planner put it whatever the mount offset. move_base, which drives the
 * Husky's base_link (~frames/base), gets the goal converted through the static
 * base_link -> arm base transform read from TF.
 * Two assumptions remain and are CHECKED at start-up rather than trusted: the
 * real arm base is upright (roll and pitch near zero), and its height above the
 * map plane matches the planner model's (~arm_base_height_tolerance). The third,
 * that both models define the UR5 base frame's yaw the same way (both built from
 * ur_description's macro), is not checked: a 180-degree disagreement would show
 * up as the arm illuminating the opposite side.
 *
 * THE PLANNER'S WORLD AND THE NAVIGATION MAP
 * ------------------------------------------
 * The planner's frame is the simulated model's "world"; navigation's is "map".
 * ~world_in_map {x, y, yaw} is the pose of the planner's world frame in the map,
 * measured once for the room. It is REQUIRED: an unset registration would put the
 * modelled room somewhere other than the real one without any error.
 * ~target_points are in the planner's world frame, like every scene_builder
 * obstacle.
 *
 * Only the two robots of this project are supported (simulated mobile UR5 for
 * planning, real Husky + UR5 for execution); the base variables are taken to be
 * the planning group's first three, in the order x, y, yaw, and that is verified
 * against the planner's model at start-up.
 */

#include <ros/ros.h>
#include <actionlib/client/simple_action_client.h>
#include <move_base_msgs/MoveBaseAction.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/TransformStamped.h>
#include <visualization_msgs/MarkerArray.h>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "visual_based_planning/PlanVisibilityPath.h"
#include "visual_based_planning/components/PathExecuter.h"

namespace {

/// Wraps an angle to (-pi, pi].
double wrapAngle(double a) {
    return std::atan2(std::sin(a), std::cos(a));
}

/**
 * @brief A pose in the plane: the floor-projected pose of a frame.
 *
 * Everything this node exchanges with the planner (base_x, base_y, base_yaw)
 * and with move_base (a goal on the floor) is planar, so SE(2) is the whole
 * algebra needed. compose(a, b) is "b expressed in a's parent frame", as for
 * homogeneous transforms: T_map_world.compose(T_world_base) = T_map_base.
 */
struct Pose2D {
    double x = 0.0, y = 0.0, yaw = 0.0;

    Pose2D compose(const Pose2D& b) const {
        const double c = std::cos(yaw), s = std::sin(yaw);
        return {x + c * b.x - s * b.y, y + s * b.x + c * b.y, wrapAngle(yaw + b.yaw)};
    }

    Pose2D inverse() const {
        const double c = std::cos(yaw), s = std::sin(yaw);
        return {-(c * x + s * y), -(-s * x + c * y), wrapAngle(-yaw)};
    }
};

/// Yaw, roll and pitch of a quaternion (ZYX convention).
void quaternionToRPY(const geometry_msgs::Quaternion& q, double& roll, double& pitch, double& yaw) {
    roll  = std::atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y));
    const double sinp = 2.0 * (q.w * q.y - q.z * q.x);
    pitch = std::abs(sinp) >= 1.0 ? std::copysign(M_PI / 2.0, sinp) : std::asin(sinp);
    yaw   = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

/// Reads a required private parameter, throwing with its full name when absent.
template <typename T>
T requireParam(const ros::NodeHandle& pnh, const std::string& key) {
    T value;
    if (!pnh.getParam(key, value)) {
        throw std::runtime_error("required parameter " + pnh.resolveName(key) + " is not set");
    }
    return value;
}

} // namespace

class HuskyVisTampNode {
public:
    HuskyVisTampNode() : pnh_("~"), tf_listener_(tf_buffer_) {
        loadConfig();
    }

    /**
     * @brief Runs the whole sequence once.
     * @return true when the target was illuminated (or, with ~execute false, when
     *         the base pose was chosen).
     */
    bool run() {
        connect();

        // --- 0. Tuck ---------------------------------------------------------
        if (execute_) {
            ROS_WARN("[0/5] Tucking the arm into '%s'.", tuck_state_.c_str());
            if (!tuckArm()) return false;
        } else {
            ROS_WARN("[0/5] execute is false: planning only, NOTHING will move.");
        }

        // --- 1. Choose the base pose -----------------------------------------
        Pose2D world_arm_base;
        if (!measureArmBase(world_arm_base)) return false;
        std::vector<double> start = plannerStart(world_arm_base);

        ROS_WARN("[1/5] Whole-body query from base (%.3f, %.3f, %.1f deg) to choose "
                 "where the base should stand.",
                 world_arm_base.x, world_arm_base.y, world_arm_base.yaw * 180.0 / M_PI);
        trajectory_msgs::JointTrajectory whole_body;
        if (!planVisibility(start, /*fix_base=*/false, whole_body)) return false;

        const std::vector<double>& q_goal = whole_body.points.back().positions;
        const Pose2D world_goal{q_goal[0], q_goal[1], wrapAngle(q_goal[2])};
        const Pose2D map_arm_base_goal = map_from_world_.compose(world_goal);
        const Pose2D map_base_goal = map_arm_base_goal.compose(arm_base_from_base_);

        ROS_WARN("[1/5] Chosen: arm base at world (%.3f, %.3f, %.1f deg) = map (%.3f, %.3f, "
                 "%.1f deg); Husky %s goal in map (%.3f, %.3f, %.1f deg).",
                 world_goal.x, world_goal.y, world_goal.yaw * 180.0 / M_PI,
                 map_arm_base_goal.x, map_arm_base_goal.y, map_arm_base_goal.yaw * 180.0 / M_PI,
                 base_frame_.c_str(), map_base_goal.x, map_base_goal.y,
                 map_base_goal.yaw * 180.0 / M_PI);
        publishMarkers(map_base_goal);

        if (!execute_) {
            ROS_WARN("execute is false: stopping after choosing the base pose.");
            return true;
        }

        // --- 2. Drive --------------------------------------------------------
        ROS_WARN("[2/5] Driving the base with move_base.");
        if (!driveTo(map_base_goal)) return false;

        // --- 3. Measure where the base actually stopped ----------------------
        ros::Duration(settle_seconds_).sleep();
        Pose2D world_reached;
        if (!measureArmBase(world_reached)) return false;
        ROS_WARN("[3/5] Arm base reached world (%.3f, %.3f, %.1f deg): %.3f m and %.1f deg "
                 "from the chosen pose.",
                 world_reached.x, world_reached.y, world_reached.yaw * 180.0 / M_PI,
                 std::hypot(world_reached.x - world_goal.x, world_reached.y - world_goal.y),
                 wrapAngle(world_reached.yaw - world_goal.yaw) * 180.0 / M_PI);

        // --- 4. Plan the arm from the measured base --------------------------
        ROS_WARN("[4/5] Fixed-base query: planning the arm from where the base stands.");
        trajectory_msgs::JointTrajectory arm_only;
        if (!planVisibility(plannerStart(world_reached), /*fix_base=*/true, arm_only)) return false;

        // --- 5. Run the arm --------------------------------------------------
        ROS_WARN("[5/5] Executing the arm path (%lu waypoints).", arm_only.points.size());
        return executeArm(arm_only);
    }

private:
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    // --- configuration ---
    bool execute_ = false;
    std::string planner_service_;
    std::string planner_type_;
    std::string planner_robot_description_;
    std::string planner_group_;
    std::string planner_arm_group_;
    std::string planner_arm_base_link_;
    std::vector<geometry_msgs::Point> target_points_;
    std::string arm_group_;
    std::string arm_joint_prefix_;
    std::string tuck_state_;
    std::string map_frame_, base_frame_, arm_base_frame_;
    Pose2D map_from_world_;           ///< ~world_in_map: the planner's world in the map.
    double arm_base_height_tolerance_ = 0.03;
    double max_arm_base_tilt_ = 0.05;
    std::string move_base_action_;
    double navigation_timeout_ = 120.0;
    double settle_seconds_ = 1.0;
    double velocity_scaling_ = 0.1;
    double acceleration_scaling_ = 0.1;

    // --- resolved at connect() ---
    ros::ServiceClient planner_client_;
    robot_model_loader::RobotModelLoaderPtr planner_model_loader_;
    moveit::core::RobotModelConstPtr planner_model_;
    std::vector<std::string> planner_variables_;   ///< planner_group_'s variable order.
    std::vector<std::string> real_arm_variables_;  ///< the real arm group's variable order.
    /// real_arm_variables_[i] is planner variable planner_index_of_real_[i].
    std::vector<size_t> planner_index_of_real_;
    Pose2D arm_base_from_base_;       ///< The Husky base frame seen from the arm base.
    std::unique_ptr<moveit::planning_interface::MoveGroupInterface> arm_;
    std::unique_ptr<actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction>> move_base_;
    ros::Publisher marker_pub_;

    /**
     * @brief Reads every parameter. Anything the run cannot do without is required;
     *        the defaults below are tuning values only.
     */
    void loadConfig() {
        pnh_.param("execute", execute_, false);
        planner_service_            = requireParam<std::string>(pnh_, "planner_service");
        planner_robot_description_  = requireParam<std::string>(pnh_, "planner_robot_description");
        pnh_.param<std::string>("planner_type", planner_type_, "VisRRT");
        pnh_.param<std::string>("planner_group", planner_group_, "whole_robot");
        pnh_.param<std::string>("planner_arm_group", planner_arm_group_, "manipulator");
        pnh_.param<std::string>("planner_arm_base_link", planner_arm_base_link_, "base_link");
        if (planner_type_ != "VisRRT") {
            throw std::runtime_error("~planner_type is '" + planner_type_ + "'; only VisRRT "
                                     "answers fixed-base queries, which step 4 needs");
        }

        XmlRpc::XmlRpcValue points;
        if (!pnh_.getParam("target_points", points) ||
            points.getType() != XmlRpc::XmlRpcValue::TypeArray || points.size() == 0) {
            throw std::runtime_error("~target_points must be a non-empty list of [x, y, z] "
                                     "points in the planner's world frame");
        }
        for (int i = 0; i < points.size(); ++i) {
            if (points[i].getType() != XmlRpc::XmlRpcValue::TypeArray || points[i].size() != 3) {
                throw std::runtime_error("~target_points[" + std::to_string(i) +
                                         "] is not an [x, y, z] list");
            }
            geometry_msgs::Point p;
            p.x = static_cast<double>(points[i][0]);
            p.y = static_cast<double>(points[i][1]);
            p.z = static_cast<double>(points[i][2]);
            target_points_.push_back(p);
        }

        arm_group_        = requireParam<std::string>(pnh_, "arm_group");
        arm_joint_prefix_ = requireParam<std::string>(pnh_, "arm_joint_prefix");
        tuck_state_       = requireParam<std::string>(pnh_, "tuck_state");
        map_frame_        = requireParam<std::string>(pnh_, "frames/map");
        base_frame_       = requireParam<std::string>(pnh_, "frames/base");
        arm_base_frame_   = requireParam<std::string>(pnh_, "frames/arm_base");
        map_from_world_.x   = requireParam<double>(pnh_, "world_in_map/x");
        map_from_world_.y   = requireParam<double>(pnh_, "world_in_map/y");
        map_from_world_.yaw = requireParam<double>(pnh_, "world_in_map/yaw");

        pnh_.param("arm_base_height_tolerance", arm_base_height_tolerance_, 0.03);
        pnh_.param("max_arm_base_tilt", max_arm_base_tilt_, 0.05);
        pnh_.param<std::string>("navigation/action", move_base_action_, "move_base");
        pnh_.param("navigation/timeout", navigation_timeout_, 120.0);
        pnh_.param("navigation/settle_seconds", settle_seconds_, 1.0);
        pnh_.param("velocity_scaling", velocity_scaling_, 0.1);
        pnh_.param("acceleration_scaling", acceleration_scaling_, 0.1);
    }

    /**
     * @brief Connects to everything the run needs and verifies the two models agree.
     *
     * Done before anything moves, so a missing service, an unmatched joint or a
     * frame registration that cannot be right stops the run while the robot is
     * still standing where it started.
     */
    void connect() {
        planner_client_ = nh_.serviceClient<visual_based_planning::PlanVisibilityPath>(planner_service_);
        ROS_INFO("Waiting for the planner at %s ...", planner_service_.c_str());
        planner_client_.waitForExistence();

        // The planner's model, to learn its variable order and its arm base height.
        planner_model_loader_ = std::make_shared<robot_model_loader::RobotModelLoader>(
            planner_robot_description_, /*load_kinematics_solvers=*/false);
        planner_model_ = planner_model_loader_->getModel();
        if (!planner_model_) {
            throw std::runtime_error("cannot load the planner's robot model from " +
                                     planner_robot_description_);
        }
        const moveit::core::JointModelGroup* group = planner_model_->getJointModelGroup(planner_group_);
        const moveit::core::JointModelGroup* arm   = planner_model_->getJointModelGroup(planner_arm_group_);
        if (!group || !arm) {
            throw std::runtime_error("planner model has no group '" + planner_group_ +
                                     "' or '" + planner_arm_group_ + "'");
        }
        planner_variables_ = group->getVariableNames();
        // The base is the group's first three variables, x, y, yaw, and nothing else.
        if (planner_variables_.size() != arm->getVariableCount() + 3) {
            throw std::runtime_error("planner group '" + planner_group_ + "' should be three "
                                     "base variables plus arm group '" + planner_arm_group_ + "'");
        }
        for (size_t i = 0; i < planner_variables_.size(); ++i) {
            const bool in_arm = arm->hasJointModel(
                planner_model_->getJointOfVariable(planner_variables_[i])->getName());
            if (in_arm != (i >= 3)) {
                throw std::runtime_error("planner variable '" + planner_variables_[i] +
                                         "' breaks the expected order: base x, y, yaw first, "
                                         "then the arm");
            }
        }
        ROS_INFO("Planner base variables: %s, %s, %s (x, y, yaw).", planner_variables_[0].c_str(),
                 planner_variables_[1].c_str(), planner_variables_[2].c_str());

        // The real arm, and the name match between the two arms.
        arm_.reset(new moveit::planning_interface::MoveGroupInterface(arm_group_));
        real_arm_variables_ = arm_->getRobotModel()->getJointModelGroup(arm_group_)->getVariableNames();
        planner_index_of_real_.clear();
        for (const std::string& real : real_arm_variables_) {
            if (real.compare(0, arm_joint_prefix_.size(), arm_joint_prefix_) != 0) {
                throw std::runtime_error("real arm joint '" + real + "' lacks the prefix '" +
                                         arm_joint_prefix_ + "'");
            }
            const std::string bare = real.substr(arm_joint_prefix_.size());
            size_t idx = 3;
            while (idx < planner_variables_.size() && planner_variables_[idx] != bare) ++idx;
            if (idx == planner_variables_.size()) {
                throw std::runtime_error("real arm joint '" + real + "' has no planner joint '" +
                                         bare + "'");
            }
            planner_index_of_real_.push_back(idx);
        }
        if (planner_index_of_real_.size() != planner_variables_.size() - 3) {
            throw std::runtime_error("the real arm group and the planner's arm differ in size");
        }

        // The static Husky base -> arm base offset, and the frame checks.
        geometry_msgs::TransformStamped base_to_arm;
        try {
            base_to_arm = tf_buffer_.lookupTransform(base_frame_, arm_base_frame_, ros::Time(0),
                                                     ros::Duration(10.0));
        } catch (const tf2::TransformException& e) {
            throw std::runtime_error(std::string("no TF from ") + base_frame_ + " to " +
                                     arm_base_frame_ + ": " + e.what());
        }
        double roll, pitch, yaw;
        quaternionToRPY(base_to_arm.transform.rotation, roll, pitch, yaw);
        const Pose2D base_from_arm_base{base_to_arm.transform.translation.x,
                                        base_to_arm.transform.translation.y, yaw};
        arm_base_from_base_ = base_from_arm_base.inverse();
        ROS_INFO("Arm base %s sits at (%.3f, %.3f, %.1f deg) in %s.", arm_base_frame_.c_str(),
                 base_from_arm_base.x, base_from_arm_base.y, yaw * 180.0 / M_PI, base_frame_.c_str());

        checkArmBaseHeight();

        move_base_.reset(new actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction>(
            move_base_action_, true));
        if (execute_) {
            ROS_INFO("Waiting for move_base at %s ...", move_base_action_.c_str());
            if (!move_base_->waitForServer(ros::Duration(30.0))) {
                throw std::runtime_error("move_base action '" + move_base_action_ +
                                         "' is not available");
            }
        }

        marker_pub_ = pnh_.advertise<visualization_msgs::MarkerArray>("markers", 1, /*latch=*/true);
    }

    /**
     * @brief Refuses to run when the real arm base is not where the planner's is
     *        in height, or is tilted.
     *
     * The planner places the arm base at a fixed height above its world floor;
     * the real arm base's height above the map plane must agree, or every
     * configuration the planner thinks sees the target is aimed from the wrong
     * height. Likewise the planar model needs the real arm base upright.
     */
    void checkArmBaseHeight() {
        moveit::core::RobotState state(planner_model_);
        state.setToDefaultValues();
        state.update();
        const double planner_height =
            state.getGlobalLinkTransform(planner_arm_base_link_).translation().z();

        geometry_msgs::TransformStamped map_to_arm;
        try {
            map_to_arm = tf_buffer_.lookupTransform(map_frame_, arm_base_frame_, ros::Time(0),
                                                    ros::Duration(10.0));
        } catch (const tf2::TransformException& e) {
            throw std::runtime_error(std::string("no TF from ") + map_frame_ + " to " +
                                     arm_base_frame_ + " (is localization running?): " + e.what());
        }
        const double real_height = map_to_arm.transform.translation.z;
        double roll, pitch, yaw;
        quaternionToRPY(map_to_arm.transform.rotation, roll, pitch, yaw);

        ROS_INFO("Arm base height: planner %.3f m, real %.3f m. Real tilt: roll %.1f, pitch %.1f deg.",
                 planner_height, real_height, roll * 180.0 / M_PI, pitch * 180.0 / M_PI);
        if (std::abs(planner_height - real_height) > arm_base_height_tolerance_) {
            throw std::runtime_error("the planner model's arm base is at " +
                                     std::to_string(planner_height) + " m but the real one is at " +
                                     std::to_string(real_height) + " m; fix the model or the TF");
        }
        if (std::abs(roll) > max_arm_base_tilt_ || std::abs(pitch) > max_arm_base_tilt_) {
            throw std::runtime_error("the real arm base is tilted beyond ~max_arm_base_tilt; "
                                     "the planar base model does not apply");
        }
    }

    /// Moves the real arm to the named tuck state through the real move_group.
    bool tuckArm() {
        if (!arm_->setNamedTarget(tuck_state_)) {
            ROS_ERROR("The real move_group has no named state '%s'.", tuck_state_.c_str());
            return false;
        }
        arm_->setMaxVelocityScalingFactor(velocity_scaling_);
        arm_->setMaxAccelerationScalingFactor(acceleration_scaling_);
        if (arm_->move() != moveit::planning_interface::MoveItErrorCode::SUCCESS) {
            ROS_ERROR("Tucking the arm into '%s' failed.", tuck_state_.c_str());
            return false;
        }
        return true;
    }

    /**
     * @brief The arm base's floor pose in the planner's world, from localization.
     *
     * T_world_armbase = T_world_map * T_map_armbase, the second read from TF.
     */
    bool measureArmBase(Pose2D& world_arm_base) {
        geometry_msgs::TransformStamped map_to_arm;
        try {
            map_to_arm = tf_buffer_.lookupTransform(map_frame_, arm_base_frame_, ros::Time(0),
                                                    ros::Duration(5.0));
        } catch (const tf2::TransformException& e) {
            ROS_ERROR("No TF from %s to %s: %s", map_frame_.c_str(), arm_base_frame_.c_str(), e.what());
            return false;
        }
        double roll, pitch, yaw;
        quaternionToRPY(map_to_arm.transform.rotation, roll, pitch, yaw);
        const Pose2D map_arm{map_to_arm.transform.translation.x,
                             map_to_arm.transform.translation.y, yaw};
        world_arm_base = map_from_world_.inverse().compose(map_arm);
        return true;
    }

    /**
     * @brief A planner start configuration: the given base, the real arm's
     *        current joint values, in the planner group's variable order.
     */
    std::vector<double> plannerStart(const Pose2D& world_arm_base) {
        std::vector<double> q(planner_variables_.size(), 0.0);
        q[0] = world_arm_base.x;
        q[1] = world_arm_base.y;
        q[2] = world_arm_base.yaw;
        // In the real group's variable order, which planner_index_of_real_ maps.
        const std::vector<double> real = arm_->getCurrentJointValues();
        if (real.size() != planner_index_of_real_.size()) {
            throw std::runtime_error("the real move_group reported " + std::to_string(real.size()) +
                                     " arm joint values, expected " +
                                     std::to_string(planner_index_of_real_.size()) +
                                     " (are joint states arriving?)");
        }
        for (size_t i = 0; i < real.size(); ++i) q[planner_index_of_real_[i]] = real[i];
        return q;
    }

    /**
     * @brief One plan_visibility_path request.
     * @return false, with the reason logged, unless the planner returned a path.
     */
    bool planVisibility(const std::vector<double>& start, bool fix_base,
                        trajectory_msgs::JointTrajectory& out) {
        visual_based_planning::PlanVisibilityPath srv;
        srv.request.task.target_points = target_points_;
        srv.request.task.start_joints = start;
        srv.request.planner_type = planner_type_;
        srv.request.fix_base = fix_base;

        if (!planner_client_.call(srv)) {
            ROS_ERROR("The call to %s failed.", planner_service_.c_str());
            return false;
        }
        if (!srv.response.success || srv.response.trajectory.points.empty()) {
            ROS_ERROR("The planner found no path%s.", fix_base ? " for the arm" : "");
            return false;
        }
        if (srv.response.trajectory.joint_names != planner_variables_) {
            ROS_ERROR("The planner answered in a joint order other than group '%s' of %s; "
                      "is it planning for a different group?",
                      planner_group_.c_str(), planner_robot_description_.c_str());
            return false;
        }
        out = srv.response.trajectory;
        return true;
    }

    /// Sends the Husky base to `goal` (map frame) and waits for move_base.
    bool driveTo(const Pose2D& goal) {
        move_base_msgs::MoveBaseGoal mb;
        mb.target_pose.header.frame_id = map_frame_;
        mb.target_pose.header.stamp = ros::Time::now();
        mb.target_pose.pose.position.x = goal.x;
        mb.target_pose.pose.position.y = goal.y;
        mb.target_pose.pose.orientation.z = std::sin(goal.yaw / 2.0);
        mb.target_pose.pose.orientation.w = std::cos(goal.yaw / 2.0);

        move_base_->sendGoal(mb);
        if (!move_base_->waitForResult(ros::Duration(navigation_timeout_))) {
            move_base_->cancelGoal();
            ROS_ERROR("move_base did not arrive within %.0f s; goal cancelled.", navigation_timeout_);
            return false;
        }
        if (move_base_->getState() != actionlib::SimpleClientGoalState::SUCCEEDED) {
            ROS_ERROR("move_base ended in state %s.", move_base_->getState().toString().c_str());
            return false;
        }
        return true;
    }

    /// Executes the arm columns of a fixed-base path on the real arm.
    bool executeArm(const trajectory_msgs::JointTrajectory& path) {
        std::vector<std::vector<double>> real_path;
        real_path.reserve(path.points.size());
        for (const auto& point : path.points) {
            std::vector<double> q(planner_index_of_real_.size());
            for (size_t i = 0; i < q.size(); ++i) q[i] = point.positions[planner_index_of_real_[i]];
            real_path.push_back(q);
        }
        PathExecuter executer(arm_group_);
        executer.setVelocityScaling(velocity_scaling_);
        executer.setAccelerationScaling(acceleration_scaling_);
        return executer.executePath(real_path);
    }

    /// Draws the targets and the chosen Husky base goal in the map frame.
    void publishMarkers(const Pose2D& map_base_goal) {
        visualization_msgs::MarkerArray array;
        int id = 0;
        for (const auto& p : target_points_) {
            const Pose2D in_map = map_from_world_.compose(Pose2D{p.x, p.y, 0.0});
            visualization_msgs::Marker m;
            m.header.frame_id = map_frame_;
            m.header.stamp = ros::Time::now();
            m.ns = "targets";
            m.id = id++;
            m.type = visualization_msgs::Marker::SPHERE;
            m.action = visualization_msgs::Marker::ADD;
            m.pose.position.x = in_map.x;
            m.pose.position.y = in_map.y;
            m.pose.position.z = p.z;
            m.pose.orientation.w = 1.0;
            m.scale.x = m.scale.y = m.scale.z = 0.1;
            m.color.r = 1.0; m.color.g = 0.5; m.color.a = 1.0;
            array.markers.push_back(m);
        }
        visualization_msgs::Marker goal;
        goal.header.frame_id = map_frame_;
        goal.header.stamp = ros::Time::now();
        goal.ns = "base_goal";
        goal.id = 0;
        goal.type = visualization_msgs::Marker::ARROW;
        goal.action = visualization_msgs::Marker::ADD;
        goal.pose.position.x = map_base_goal.x;
        goal.pose.position.y = map_base_goal.y;
        goal.pose.orientation.z = std::sin(map_base_goal.yaw / 2.0);
        goal.pose.orientation.w = std::cos(map_base_goal.yaw / 2.0);
        goal.scale.x = 0.6; goal.scale.y = 0.1; goal.scale.z = 0.1;
        goal.color.g = 1.0; goal.color.a = 1.0;
        array.markers.push_back(goal);
        marker_pub_.publish(array);
    }
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "husky_vistamp_node");
    // MoveGroupInterface (here and inside PathExecuter) needs callbacks serviced
    // while this thread blocks in the run.
    ros::AsyncSpinner spinner(2);
    spinner.start();

    try {
        HuskyVisTampNode node;
        const bool ok = node.run();
        if (ok) ROS_WARN("husky_vistamp: done.");
        else    ROS_ERROR("husky_vistamp: the task FAILED; see the messages above.");
        ros::shutdown();
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        ROS_FATAL("husky_vistamp: %s", e.what());
        ros::shutdown();
        return 1;
    }
}
