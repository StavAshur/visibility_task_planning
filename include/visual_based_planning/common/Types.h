#pragma once

#include <string>
#include <vector>
#include <cmath>
#include <limits>

#include <Eigen/Core>

namespace visual_planner {

    // Defined here so it is accessible to VisualIK, Sampler, and Planner
    struct Ball {
        Eigen::Vector3d center;
        double radius;
    };

    /**
     * @brief A ball containing every given point: the centroid, plus the
     *        distance from it to the farthest point.
     *
     * NOT the true minimum enclosing sphere -- it is centred on the CENTROID,
     * so it can be larger than the optimum. That is deliberate: this is exactly
     * the arithmetic VisibilityPlannerBase::computeTargetMES() has always used,
     * and every visibility number in the repo was produced with this
     * definition. Replacing it with a real MES would silently move those
     * results.
     *
     * Extracted as a free function (2026-09-09) so that turning a point cloud
     * into a target ball is available wherever an input is read -- a client
     * parsing a YAML file, say -- without duplicating the arithmetic. THIS IS
     * THE ONLY PLACE THE CONVERSION LIVES; see the note on target
     * representations in claude_context/project_map.txt.
     */
    inline Ball enclosingBall(const std::vector<Eigen::Vector3d>& points) {
        Ball ball;
        ball.center = Eigen::Vector3d::Zero();
        ball.radius = 0.0;
        if (points.empty()) return ball;

        Eigen::Vector3d centroid(0.0, 0.0, 0.0);
        for (size_t i = 0; i < points.size(); ++i) {
            centroid += points[i];
        }
        centroid /= static_cast<double>(points.size());

        double max_dist_sq = 0.0;
        for (size_t i = 0; i < points.size(); ++i) {
            const double d_sq = (points[i] - centroid).squaredNorm();
            if (d_sq > max_dist_sq) max_dist_sq = d_sq;
        }

        ball.center = centroid;
        ball.radius = std::sqrt(max_dist_sq);
        return ball;
    }

    enum class EdgeCheckMode {
        LINEAR,
        BINARY_SEARCH
    };

    /**
     * Names of the mobile base's planar joints in the planner's robot model
     * (mobile_ur_description/urdf/mobile_ur.xacro). Both are prismatic joints whose
     * value IS the base's world x / y (base_x_joint hangs off "world" with no
     * offset), which is what lets the base be sampled from, and checked against,
     * the workspace bounds' x/y (Sampler::sampleUniform, ValidityChecker::
     * isBaseInWorkspace). One definition, shared by both.
     */
    constexpr const char* kBaseXJoint = "base_x_joint";
    constexpr const char* kBaseYJoint = "base_y_joint";

    /**
     * @brief An axis-aligned box in the world frame (metres).
     *
     * Every member starts as NaN, meaning "not set". The workspace bounds have
     * exactly ONE definition, planner/workspace_bounds in planner_config.yaml,
     * so the components that hold a copy (Sampler, ValidityChecker,
     * VisibilityIntegrity, VisibilityRoadmap, PlanningContext) carry no default
     * of their own: until the node loads the YAML their copy is unset, and every
     * place that reads the workspace bounds checks isSet() and refuses (throws)
     * otherwise. A literal default here would let a component quietly plan in a
     * box nobody configured, which is how the old {-2, 2, ...} defaults hid.
     *
     * Brace initialisation with six values still works (C++14 aggregates may
     * have default member initialisers), and `BoundingBox b{};` is unset.
     */
    struct BoundingBox {
        double x_min = std::numeric_limits<double>::quiet_NaN();
        double x_max = std::numeric_limits<double>::quiet_NaN();
        double y_min = std::numeric_limits<double>::quiet_NaN();
        double y_max = std::numeric_limits<double>::quiet_NaN();
        double z_min = std::numeric_limits<double>::quiet_NaN();
        double z_max = std::numeric_limits<double>::quiet_NaN();

        /// True once all six values are numbers (none left at the NaN default).
        bool isSet() const {
            return !std::isnan(x_min) && !std::isnan(x_max) &&
                   !std::isnan(y_min) && !std::isnan(y_max) &&
                   !std::isnan(z_min) && !std::isnan(z_max);
        }

        /// True when set and every extent is positive (min < max on each axis).
        bool isProper() const {
            return isSet() && x_min < x_max && y_min < y_max && z_min < z_max;
        }
    };

    struct RRTParams {
        double goal_bias = std::pow(0.5, 7);         
        double max_extension = 0.1;      
        int max_iterations = 5000;       
    };

    struct PRMParams {
        int num_neighbors = 10;          
        int num_samples = 50;  
        int max_goals = 10;
        EdgeCheckMode edge_validation_method = EdgeCheckMode::BINARY_SEARCH;
        int max_size = 10000;
        /// Vertex count the roadmap is grown to, by batch PRM, BEFORE a VisPRM
        /// query looks at any target (VisPRMPlanner::buildInitialRoadmap()).
        /// A TARGET SIZE, not a sample count: a roadmap that persisted from an
        /// earlier query and already holds this many vertices is left alone.
        /// 0 disables the phase, which is the behaviour before 2026-11-18.
        /// Must lie in [0, max_size]; visual_planning_node refuses to start
        /// otherwise.
        int initial_roadmap_size = 0;
        /// Initial-roadmap persistence (data_structures/RoadmapFile.h). Save
        /// writes the roadmap right after a build from empty; load replaces the
        /// build. Only the initial roadmap -- never goals or later vertices.
        /// "" = off. Both require initial_roadmap_size > 0; the node checks.
        std::string initial_roadmap_save_file;
        std::string initial_roadmap_load_file;
    };

    struct VisibilityIntegrityParams {
        int num_samples = 1000;
        int num_roadmap_samples = 12000;
        double vi_threshold = 0.7;
        int k_neighbors = 15;
        int face_samples = -1;
        double limit_diameter_factor = 1000.0;
    };
    

    struct VisibilityToolParams {
        double beam_angle = M_PI / 12.0;  // Half-angle in radians
        double beam_length = 3.0;
    };

    /**
     * @brief Optional cap on how far the mobile base may travel during one query.
     *
     * A disk of radius `delta` around `center`, which is the base position of the
     * query's root configuration. Used by the multi-target coverage queries so the
     * same planner can serve as the LOCAL planner of the VisTSP pipeline, where the
     * base has to stay near one location while the arm does the looking.
     *
     * A disk rather than a box because the constraint it expresses is a distance, and
     * because convexity is what makes it cheap to enforce: the base joints are
     * prismatic, so the straight line between two in-disk configurations keeps the
     * base in the disk. Checking the endpoints of an edge is therefore enough -- no
     * constraint checking is needed inside edge validation.
     *
     * Where the base is for a given configuration is asked through
     * PlanningContext::basePosition().
     */
    struct BaseLocality {
        bool enabled = false;
        double delta = 0.0;                     ///< Radius in metres.
        Eigen::Vector2d center =
            Eigen::Vector2d::Zero();            ///< Base (x,y) of the root configuration.

        /// The joint group VisualIK is restricted to while the constraint is active:
        /// the arm alone, so a solution cannot move the base out of the disk. See
        /// VisualIK::setIKGroupName().
        std::string ik_group = "manipulator";
    };
} // namespace visual_planner



