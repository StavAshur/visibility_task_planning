#pragma once

/**
 * @file JointMetric.h
 * @brief THE definition of how much each joint counts toward the distance
 *        between two configurations.
 *
 * WHY THIS FILE EXISTS. The weighting used to live in exactly one place --
 * RobotStateDistance in data_structures/NearestNeighbor.h -- where it governed
 * which vertices nanoflann offered as neighbours. It did NOT reach
 * ValidityChecker::distance(), which is what every roadmap EDGE WEIGHT is, and
 * therefore what the metric closure, the GTSP cost matrix, d(C_h, T) and every
 * tour cost are built from. The roadmap was consequently GROWN under a metric
 * that treats base motion as expensive and COSTED under one that treats every
 * joint alike (found 2026-09-22).
 *
 * Extracting the rule here is what makes the two agree. Both consumers call
 * jointDistanceWeight() and neither owns a second copy:
 *   - components/ValidityChecker.h    distance(), hence every edge weight;
 *   - data_structures/NearestNeighbor.h  RobotStateDistance, hence every kNN.
 * If a third notion of configuration distance ever appears, it belongs here too
 * rather than beside whatever needed it.
 *
 * DEPENDENCIES. MoveIt's robot model only, because the weight is a function of
 * the joint's TYPE. Deliberately NOT placed in common/Types.h, which is the
 * project's shared vocabulary and is kept free of MoveIt so that a client
 * reading a YAML file can include it cheaply.
 */

#include <cstddef>

#include <moveit/robot_model/robot_model.h>

namespace visual_planner {

/**
 * @brief The multiplier applied to a joint's SQUARED displacement.
 *
 * THE SCHEME (Stav's, predating 2026-09-22; preserved here exactly as it was
 * written in RobotStateDistance so that moving it changes no number while the
 * flag is on). Joints early in the group's ordering count for more than late
 * ones, so that on the mobile manipulator a metre of base travel outweighs a
 * radian of wrist:
 *
 *   PRISMATIC : n            -- a flat maximum, INDEPENDENT of i. On the mobile
 *                               UR5 the prismatic joints are base_x and base_y
 *                               at indices 0 and 1, where n and n - i agree, so
 *                               this reads as "the base always counts most"
 *                               rather than as a position-based rule.
 *   REVOLUTE  : n - i        -- the descending ramp: index 0 counts n, the last
 *                               joint counts 1. Continuous joints report
 *                               REVOLUTE in MoveIt, so base_yaw lands here.
 *   anything else : 1        -- unweighted, so a joint type the scheme has no
 *                               opinion about cannot be silently distorted.
 *
 * For `whole_robot` (n = 9: base_x, base_y, base_yaw, then six arm joints) that
 * gives 9, 9, 7, 6, 5, 4, 3, 2, 1. Note base_yaw takes 7, not 8: indices 0 and
 * 1 went through the PRISMATIC branch, so the ramp is already two steps down by
 * the time it is reached.
 *
 * @param joint    The joint, for its type. A null joint weighs 1.
 * @param i        Its index within the group's active joints.
 * @param n        The number of active joints in the group.
 * @param weighted False makes this the identity -- every joint weighs 1, i.e.
 *                 plain joint-space Euclidean distance. This is the OFF state
 *                 of planner/weighted_distance and it is what every result
 *                 recorded before 2026-09-22 was COSTED with (though not what
 *                 its roadmaps were GROWN with; see the file header).
 * @return The factor to multiply d * d by. Never negative.
 */
inline double jointDistanceWeight(const moveit::core::JointModel* joint,
                                  std::size_t i, std::size_t n,
                                  bool weighted) {
    if (!weighted || !joint) return 1.0;

    if (joint->getType() == moveit::core::JointModel::PRISMATIC) {
        return static_cast<double>(n);
    }
    if (joint->getType() == moveit::core::JointModel::REVOLUTE) {
        // Guarded rather than assumed: a caller that passed an i past the end
        // would otherwise wrap to a huge weight through size_t arithmetic.
        return (i < n) ? static_cast<double>(n - i) : 1.0;
    }
    return 1.0;
}

} // namespace visual_planner
