=================================================================
========================= VisTSP README ==========================
=================================================================

This file covers ONLY the TSP part of the project (VisTSP: tour over many targets).
Robot bring-up, SSH, ZED camera, OMPL history etc. are in old_readme.txt.

Everything here runs on the SIMULATED MOBILE UR5 (mobile_ur_moveit_config,
group "whole_robot"). Every block below is meant to be pasted as-is.

Where the code lives:
  include/visual_based_planning/algorithms/GTSP.h      the tour heuristics (insertion rules, 2-opt)
  include/visual_based_planning/planners/LocalVisTSP.h coverage query -> GTSP instance -> tour, + trace
  src/vistsp_experiment_runner.cpp                     the benchmark (which methods are compared)
  src/visual_planning_tour_client.cpp                  the single run (sample, plan, draw, execute)
  2d_tsp_testing/                                      2D point-robot harness, no ROS


=================================================================
============================ Setup ==============================
=================================================================

1. Every terminal: enter the container and source
  "distrobox enter ubuntu1804-husky"
  "cd ~/catkin_ws && source devel/setup.bash"

2. Rebuild after any C++ / .srv change (config and launch changes need no rebuild)
  "cd ~/catkin_ws && catkin_make && source devel/setup.bash"


=================================================================
======================= Running VisTSP ==========================
=================================================================

1. Single run: draws targets, plans ONE tour, draws it in RViz, executes it.
  "roslaunch visual_based_planning vistsp_single_run.launch planner_type:=VisPRM"

  Useful args (all optional, name:=value). Planner args left out take their value
  from config/planner_config.yaml; passing one overrides the YAML for that run only.
    planner_type:=VisRRT|VisPRM   ""   = planner/mode from planner_config.yaml
    num_targets:=10  rng_seed:=112178   same seed+count = trial 0 of a benchmark
    coverage:=5                   configurations required per target (k)
    base_locality:=0.0            base disk radius in m; <= 0 = global run (baseline)
    nearest:= farthest:= cheapest:= two_opt:=   true/false per tour algorithm
    initial_roadmap:=5000         VisPRM batch roadmap size (0 = off)
    trace:=true                   print the GTSP construction trace (YAML: false)
    distance_matrix_file:=...     CSV of the tour's distance matrix
                                  (YAML: ~/.ros/vistsp_distance_matrix.csv; turn off in the YAML)
    vi_tree_save:=vi.bin  vi_tree_load:=vi.bin   save / reuse the VI-tree (~/.ros/vi.bin)
                                  FILE NAMES, not true/false (true/false is refused)
    roadmap_save:=prm.bin  roadmap_load:=prm.bin save / reuse ONLY the initial roadmap
                                  (~/.ros/prm.bin); goals are still searched for.
                                  Refused if the scene, num_neighbors, resolution or
                                  initial_roadmap_size differ from when it was saved
    execute:=false                plan and draw only, don't move the robot
    targets_yaml:=<path>          fixed targets instead of a random draw
                                  (format: config/vistsp_targets.yaml)

  Fast debugging loop (VI-tree and initial roadmap built once, then reused):
    "roslaunch visual_based_planning vistsp_single_run.launch planner_type:=VisPRM vi_tree_save:=vi.bin roadmap_save:=prm.bin execute:=false"
    "roslaunch visual_based_planning vistsp_single_run.launch planner_type:=VisPRM vi_tree_load:=vi.bin roadmap_load:=prm.bin execute:=false"

2. Benchmark: many trials, every method on the same targets, everything in one command.
  "roslaunch visual_based_planning vistsp_experiments_full.launch"
  Start small:
  "roslaunch visual_based_planning vistsp_experiments_full.launch num_trials:=1 targets_per_trial:=3"

  Args: num_trials:=20  targets_per_trial:=5  rng_seed:=875476578
        results_prefix:=<path without extension>  start_state:=vertical
  Results: vistsp_experiments.txt (report) and vistsp_experiments.csv in the package dir.

  Keep the planner warm between benchmark runs: start the full launch once, then
  re-run only the runner:
  "roslaunch visual_based_planning vistsp_experiments.launch launch_planner:=false num_trials:=1"


=================================================================
===================== Where to change things ====================
=================================================================

1. Environment (obstacles): scene_builder/config/<env>.yaml (separate local repo, no remote).
  Available: pillar_grid (default), double_room_1/2, rooms, walls, window, pole, obstacles.
  Targets are sampled from a MATCHING sampling-regions file, so change both together:
  "roslaunch visual_based_planning vistsp_single_run.launch scene_config:=$(rospack find scene_builder)/config/double_room_1.yaml sampling_regions_file:=$(rospack find visual_based_planning)/config/sampling_regions_double_room.yaml"
  (same two args on vistsp_experiments_full.launch)
  Also check planner/workspace_bounds in planner_config.yaml covers the new environment.

2. Parameters: config/planner_config.yaml (loaded by both launches).
  The single run uses the YAML unless an arg is passed (see above). The benchmark takes
  the YAML as-is, except coverage and base_locality, which each method sets itself.
  2.1 planner/mode                       default planner (VisRRT / VisPRM)
  2.2 planner/use_visibility_integrity   build the VI-tree (minutes; see vi_tree_save/load)
  2.3 planner/weighted_distance          base travel costs more than arm travel. Changing it
                                         makes tour costs incomparable with older ones
  2.4 planner/fix_base_on_ik             pin the base during VisualIK snaps (default false)
  2.5 planner/prm/initial_roadmap_size   VisPRM batch roadmap before any target (0 = off)
      planner/prm/initial_roadmap_{save,load}_file   persist that roadmap (benchmark too)
  2.6 planner/vistsp/*                   insertion rules, 2-opt, coverage k, base locality,
                                         distance_matrix_file. Re-read on every request.
  2.7 planner/visibility_tool_params     flashlight cone: beam_length, beam_angle
  2.8 planner/time_cap                   seconds per query

3. Which methods the benchmark compares: the MethodConfig list in
  src/vistsp_experiment_runner.cpp (now: global VisRRT k=1, VisPRM k=1, VisRRT k=3).
  Insertion rules and 2-opt are NOT rows there: every call reports all of them.
  Needs a rebuild.

4. Start pose: SRDF group_state in mobile_ur5.srdf, chosen by start_state:= (default "vertical",
  base at (0, -3, 0)).

5. A new tour heuristic: GTSP.h (index-only by design: no target names inside it).
  Try it in 2d_tsp_testing first (next section).


=================================================================
================= 2D TSP testing (no ROS needed) ================
=================================================================

Point robot in a 2D rectangle world, running the SAME GTSP.h. Full guide:
2d_tsp_testing/USAGE.txt.

1. Build (once, and after any header change):
  "cd ~/catkin_ws/src/visual_based_planning/2d_tsp_testing && mkdir -p build && cd build && cmake .. && make"

2. Run (one argument: a config file):
  "cd ~/catkin_ws/src/visual_based_planning/2d_tsp_testing/build && ./tsp2d ../configs/example.txt"

3. Results:
  "cd ~/catkin_ws/src/visual_based_planning/2d_tsp_testing && python3 scripts/summarize.py out/example/results.csv"
  Plot (from a HOST terminal, the container has no GUI backend):
  "cd ~/catkin_ws/src/visual_based_planning/2d_tsp_testing && python3 scripts/plot_tour.py out/example/seed_1 --radius"

4. Changes:
  4.1 Experiment: copy configs/example.txt, edit the copy, run it. All 10 keys required:
      env, seeds, view_radius, targets, viewpoints, depot, max_sample_attempts,
      algorithms, output_dir, trace. Give each experiment its own output_dir.
  4.2 Environment: envs/*.txt ("bounds W H" + one "rect xmin ymin xmax ymax" per obstacle).
      Shipped: empty, pillar_grid, pillar_grid_4x4, two_rooms.
  4.3 New algorithm: header in include/tsp2d/solvers/ + one add(...) line in Registry.h,
      then name it in the config's algorithms line.
  4.4 Rerun one seed exactly:
  "cd ~/catkin_ws/src/visual_based_planning/2d_tsp_testing/build && ./tsp2d ../out/example/seed_3/config_used.txt"
