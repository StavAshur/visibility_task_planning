# 2D TSP testing harness

Tests the VisTSP tour algorithms on cheap 2D instances that are built the same
way as the 3D LocalVisTSP instances. It includes the production heuristics from
`../include/visual_based_planning/algorithms/GTSP.h` directly, so it tests the
code that runs on the robot, not a copy of it. Design and rationale:
`../claude_context/2d_tsp_testing_plan.txt`.

## The model

- **Workspace:** `[0,W]x[0,H]` with axis-aligned rectangular obstacles (`envs/`).
- **Targets:** uniform in free space, or loaded from a file.
- **Viewpoints:** for each target `p`, `k` points drawn uniformly from the disk
  of radius `R` around `p`, kept only if they see `p` (omnidirectional, line of
  sight, range `R`). Or loaded from a file.
- **Crediting:** every viewpoint, and the depot, counts as seeing **every**
  target it sees, as `recordVisibleTargets()` does in 3D.
- **Travel cost:** exact shortest obstacle-avoiding paths for a point robot
  (visibility graph + Dijkstra).
- **Tour:** a closed cycle from the depot. Node splitting (D3) is done as in
  `planners/CoverageTour.h`.

## Build and run

No ROS needed, only a C++14 compiler and CMake. For copy-paste commands, every
config parameter and recipes, see `USAGE.txt`.

    mkdir -p build && cd build && cmake .. && make
    ./tsp2d ../configs/example.txt
    python3 ../scripts/summarize.py ../out/example/results.csv
    python3 ../scripts/plot_tour.py ../out/example/seed_1 --radius

The config format is in `include/tsp2d/Config.h`. Every key is required, and an
unknown key is an error. Each seed writes a `config_used.txt` that reproduces its
instance exactly.

## Adding an algorithm

1. Write `Solution mySolver(const Problem2D&)` in a new header under
   `include/tsp2d/solvers/`. The contract is in `include/tsp2d/Problem.h`:
   physical stops, depot first, read cyclically, and an honest `reported_cost`.
2. Include it in `include/tsp2d/solvers/Registry.h` and add one `add(...)` line.
3. Name it in a config's `algorithms` line.

Every solver's output is re-checked by `include/tsp2d/Evaluate.h`, which derives
coverage from the geometry and cost from the travel metric. A solver never
certifies its own result.

## Registered algorithms

`nearest`, `farthest`, `cheapest`, each also as `+2opt` (the generalized RP1
pass, as LocalVisTSP runs it) and as `+2opt-fixed` (the fixed-node 2-opt pass).

## Files

| Path | Role |
|---|---|
| `include/tsp2d/Geometry.h` | Point, Rect, segment-vs-rectangle-interior test |
| `include/tsp2d/Environment.h` | environment file loader; `isFree`, `segmentFree`, `sees` |
| `include/tsp2d/Config.h` | strict run configuration |
| `include/tsp2d/PointSets.h` | target/viewpoint sampling, point file I/O |
| `include/tsp2d/TravelMetric.h` | visibility graph, all-pairs closure, path recovery |
| `include/tsp2d/TourInstance.h` | crediting + D3 splitting into a `GTSPInstance` |
| `include/tsp2d/Problem.h` | `Problem2D`, `Solution`, `Solver`: the algorithm interface |
| `include/tsp2d/Evaluate.h` | independent coverage and cost check |
| `include/tsp2d/Output.h` | tour files, `config_used.txt`, `results.csv` |
| `include/tsp2d/solvers/GTSPHeuristics.h` | wrappers over `GTSP.h` |
| `include/tsp2d/solvers/Registry.h` | name -> solver table |
| `src/tsp2d.cpp` | the executable |
| `USAGE.txt` | user guide: commands, parameters, recipes |
| `scripts/plot_tour.py` | draw one seed's tours |
| `scripts/summarize.py` | per-algorithm table from `results.csv` |
